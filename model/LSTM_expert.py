import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTM_cell(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.eps = 1e-6 

        # Linear projections
        self.linear_h = nn.Linear(in_features=hidden_channels, out_features=4*hidden_channels, bias=True)
        self.linear_x = nn.Linear(in_features=in_channels, out_features=4*hidden_channels, bias=True)

        # Linear normalization for stable recurrent data flow
    """
        self.ln_gates = nn.LayerNorm(4 * hidden_channels)
        self.ln_out = nn.LayerNorm(hidden_channels)
    
    def forward(self, h_prev, c_prev, n_prev, m_prev, x_t, moe_score):
        # Group linear projection for GPU parallelization
        gates = self.linear_h(h_prev) + self.linear_x(x_t)
        gates = self.ln_gates(gates)

        f_raw, i_raw, z_raw, o_raw = gates.chunk(4, dim=-1) 

        # Apply activation functions
        scale = moe_score - 0.5  # high score => preserve more, write less
        f_log = F.logsigmoid(f_raw + scale)
        i_log = i_raw - scale

        with torch.no_grad():
            # Stabilizer state from xLSTM/sLSTM
            m_t = torch.maximum(f_log + m_prev, i_log)
        
        f_t = torch.exp(f_log + m_prev - m_t)
        i_t = torch.exp(i_log - m_t)
        
        z_t = torch.tanh(z_raw)
        o_t = torch.sigmoid(o_raw)

        # sLSTM-style normalized memory
        c_t = f_t * c_prev + i_t * z_t
        n_t = f_t * n_prev + i_t

        # Generate the new hidden state
        h_hat = c_t / (n_t + self.eps)
        h_t = o_t * torch.tanh(self.ln_out(h_hat))

        return h_t, c_t, n_t, m_t
    """
    def forward(self, h_prev, c_prev, x_t, moe_score):
        """
        h_prev - latest hidden states
        c_prev - latest cell states
        x_t - latest timestamp
        """
        # Group linear projection for GPU parallelization
        input_concat = self.linear_h(h_prev) + self.linear_x(x_t)
        f_t, i_t, C_t, o_t = input_concat.chunk(4, dim=-1)

        # Get the memory controller
        scale = moe_score - 0.5  # [-0.5, 0.5]

        # Apply activation functions
        f_t = torch.sigmoid(f_t+scale)
        i_t = torch.sigmoid(i_t-scale)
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

    def forward(self, h, c, x_t, moe_score, start_t=0):
        # Initially, x_t has dimensions [B*N, S, U]
        # Initialize holder for the hidden states
        h_x = torch.zeros(self.seq_length, h.shape[-2], h.shape[-1], device=h.device, dtype=h.dtype,) # [S, B*N, U]


        """
        # Stabilizer state
        m = torch.zeros_like(c)
        """

        # In the first layer where the older timestamp is skipped
        if(start_t == 1):
            """
            # Define the normalizer state with ones 
            n = torch.ones_like(c)
            """
            # Append h0 as the output for the first timestamp
            h_x[0] = h
        elif(start_t != 0):
            raise RuntimeError("start_t>1 is not implemented in the MoE LSTM expert")
        """
        else:
            # Define the normalizer state with zeros 
            n = torch.zeros_like(c)
        """

        # Go over each timestamp
        for t in range(start_t, self.seq_length):
            """
            h, c, n, m = self.lstm_cell(h, c, n, m, x_t[:, t, :], moe_score)
            """
            h, c = self.lstm_cell(h, c, x_t[:, t, :], moe_score)
            h_x[t] = h
        
        # Regroup as a time sequence
        h_x = h_x.transpose(0, 1) # [B*N, S, U]

        return h_x

class LSTM_expert(nn.Module):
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

        # h_0 linear projector
        self.linear_h0 = nn.Linear(in_features=in_channels, out_features=hidden_channels, bias=True)

        # c_0 linear projector
        self.linear_c0 = nn.Linear(in_features=in_channels, out_features=hidden_channels, bias=True)
        
        # LSTM layers
        self.lstm_layers = nn.ModuleList(
                            [LSTM_layer(in_channels, hidden_channels, self.seq_length)] +
                            [LSTM_layer(hidden_channels, hidden_channels, self.seq_length) for _ in range(num_LSTM_layers - 1)]
                        )
         
        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Temporal attention pooling logic
        att_hidden = max(hidden_channels // 4, 32)
        self.temporal_att = nn.Sequential(
            nn.Linear(hidden_channels, att_hidden),
            nn.Tanh(),
            nn.Linear(att_hidden, 1),
        )
        #self.att_mix = nn.Parameter(torch.tensor(-2.2)) # Starts off with ~10% attention contribution

        # Linear projector to d_model
        self.projector = nn.Linear(hidden_channels, d_model, True)

    def forward(self, x, *args, **kwargs):
        # Input dimensions [B*N, S, U] where B = batch size, N = num of nodes, S = sequence length, U = hidden_channels / hidden size 
        B = x.shape[0] // self.N

        # Initialization of learnable h_0 and c_0 from the oldest timestamp
        # Logic: h_0 and c_0 retain info from the oldest timestamp for the first layer, and the oldest timestamp 
        #       is skipped. The rest of the LSTM layers use zero-defined h_0 and c_0 and go over the entire sequence
        #h_0 = torch.tanh(self.linear_h0(x[:, 0, :]))
        #c_0 = torch.tanh(self.linear_c0(x[:, 0, :]))
        h_0 = x.new_zeros(B*self.N, self.U)
        c_0 = x.new_zeros(B*self.N, self.U)

        # LSTM main logic
        # First layer
        h_x = self.lstm_layers[0](h_0, c_0, x, kwargs["moe_score"], start_t=1) # output shape: [B*N, S, U]
        #h_0 = torch.zeros(h_x.size(0), self.U, device=h_x.device, dtype=h_x.dtype)
        #c_0 = torch.zeros_like(h_0)
        # Other layers
        for l in range(1, self.num_LSTM_layers):
            h_x = self.dropout(h_x)
            h_x = self.lstm_layers[l](h_0, c_0, h_x, kwargs["moe_score"], start_t=0) # output shape: [B*N, S, U]

        # Get the new representation of the most recent timestamp
        h_last = h_x[:, -1, :]

        # Temporal pooling attention block
        att_logits = self.temporal_att(h_x) # [B*N, S, 1]
        att_weights = torch.softmax(att_logits, dim=1)
        h_att = (att_weights * h_x).sum(dim=1) # [B*N, H]

        # Merging the pure LSTM and pooled attention-driven representations together adaptively
        #alpha = torch.sigmoid(self.att_mix)
        #h_out = (1.0 - alpha) * h_last + alpha * h_att
        h_out = h_last + h_att

        # Linearly project the final representation to d_model
        return self.projector(h_out)