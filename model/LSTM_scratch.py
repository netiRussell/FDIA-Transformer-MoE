import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTM_cell(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.linear_h = nn.Linear(in_features=hidden_channels, out_features=4*hidden_channels, bias=True)
        self.linear_x = nn.Linear(in_features=in_channels, out_features=4*hidden_channels, bias=True)

    
    def forward(self, h_prev, c_prev, x_t):
        """
        h_prev - latest hidden states
        c_prev - latest cell states
        x_t - latest timestamp
        """
        # Group linear projection for GPU parallelization
        input_concat = self.linear_h(h_prev) + self.linear_x(x_t)
        f_t, i_t, C_t, o_t = input_concat.chunk(4, dim=-1)

        # Apply activation functions
        f_t = torch.sigmoid(f_t)
        i_t = torch.sigmoid(i_t)
        C_t = torch.tanh(C_t) 
        o_t = torch.sigmoid(o_t)

        # Forget gate: scaling importance of the values
        c_t = c_prev*f_t

        # Adding the new info C_t and scaling it with i_t
        c_t = c_t + (i_t*C_t)

        # Generate the new hidden state
        h_t = o_t*torch.tanh(c_t)

        return h_t, c_t 

class LSTM_layer(nn.Module):
    def __init__(self, in_channels, hidden_channels, seq_length):
        super().__init__()
        self.lstm_cell = LSTM_cell(in_channels, hidden_channels)
        self.seq_length = seq_length

    def forward(self, h, c, x_t):
        # Initially, x_t has dimensions [B*N, S, U]
        # Initialize holder for the hidden states
        h_x = torch.zeros(self.seq_length, h.shape[-2], h.shape[-1], device=h.device, dtype=h.dtype,) # [S, B*N, U]

        # Go over each timestamp
        for t in range(self.seq_length):
            h, c =  self.lstm_cell(h, c, x_t[:, t, :])
            h_x[t] = h
        
        # Regroup as a time sequence
        h_x = h_x.transpose(0, 1) # [B*N, S, U]

        return h_x

class LSTM_scratch(nn.Module):
    """
    LSTM developed from scratch using PyTorch components
    """

    def __init__(self, in_channels=2, num_LSTM_layers=2, hidden_channels=256,
                d_model=128, dropout=0.5, num_nodes=300, seq_length=2):
        super().__init__()
        self.num_LSTM_layers = num_LSTM_layers
        self.N = num_nodes
        self.U = hidden_channels
        self.seq_length = seq_length

        # Temporal operator flag
        self.is_temporal_expert = True 
        
        # LSTM layers
        self.lstm_layers = nn.ModuleList(
                            [LSTM_layer(in_channels, hidden_channels, seq_length)] +
                            [LSTM_layer(hidden_channels, hidden_channels, seq_length) for _ in range(num_LSTM_layers - 1)]
                        )
         
        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Linear projector to d_model
        self.projector = nn.Linear(hidden_channels, d_model, True)

    def forward(self, x, *args, **kwargs):
        # Input dimensions [B*N, S, U] where B = batch size, N = num of nodes, S = sequence length, U = hidden_channels / hidden size 
        B = x.shape[0] // self.N

        # Initialization of h_0 and c_0
        h_0 = x.new_zeros(B*self.N, self.U)
        c_0 = x.new_zeros(B*self.N, self.U)

        # LSTM main logic
        h_x = self.lstm_layers[0](h_0, c_0, x) # output shape: [B*N, S, U]
        for l in range(1, self.num_LSTM_layers):
            h_x = self.dropout(h_x)
            h_x = self.lstm_layers[l](h_0, c_0, h_x) # output shape: [B*N, S, U]

        # Get the last timestamp
        h_x = h_x[:, -1, :] 

        # Linearly project to the last timestamp to d_model
        return self.projector(h_x)