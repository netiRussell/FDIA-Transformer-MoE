import torch
import torch.nn as nn
import torch.nn.functional as F

class BiLSTM_expert(nn.Module):
    """
    LSTM developed from scratch using PyTorch components
    """

    def __init__(self, in_channels=2, num_LSTM_layers=2, hidden_channels=256,
                d_model=128, dropout=0.5, num_nodes=300, seq_length=2):
        super().__init__()
        # Temporal operator flag
        self.is_temporal_expert = True 
        
        # LSTM layers
        self.lstm = nn.LSTM(in_channels, hidden_channels, num_layers=num_LSTM_layers, 
                            bias=True, batch_first=True, dropout=dropout, 
                            bidirectional=True)
         
        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Linear projector to d_model
        self.projector = nn.Linear(2*hidden_channels, d_model, True)

    def forward(self, x, *args, **kwargs):
        # LSTM main logic
        h_x, _ = self.lstm(x) # output shape: [B*N, S, U]

        # Get the last timestamp
        h_x = h_x[:, -1, :]

        # Linearly project to the last timestamp to d_model
        return self.projector(h_x)