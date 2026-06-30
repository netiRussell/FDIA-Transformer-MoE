import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTM(nn.Module):
    """
    LSTM
    """

    def __init__(self, in_channels=2, num_LSTM_layers=2, units=64, 
                 dropout=0.5, num_nodes=300, seq_length=2):
        super(LSTM, self).__init__()
        self.units = units
        self.num_nodes = num_nodes
        self.seq_length = seq_length 
        
        # LSTM layers
        self.lstm = nn.LSTM(in_channels, units, num_layers=num_LSTM_layers, 
                            bias=True, batch_first=True, dropout=dropout)
            
        # Normalization layer
        self.layerNorm = nn.LayerNorm(units)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Classifier
        self.classifier = nn.Linear(units, 1)
        

    def forward(self, x, **kwargs):
        # LSTM main logic
        x, _ = self.lstm(x) # output shape: [batch_size*num_nodes, seq_length, units]
        x = x[:, -1, :] # keep only the prediction for the last timestamp
        x = self.layerNorm(x)
        x = self.dropout(x)

        # from [total_nodes, u] -> [batch_size, num_nodes, u]
        B = x.shape[0] // self.num_nodes
        x = x.view(B, self.num_nodes, x.size(-1))

        # Classification logits per node (Localizing an attack)
        logits_nodes = self.classifier(x).squeeze(-1) # output shape: [batch_size, num_nodes]
        #if not torch.isfinite(logits_nodes).all():
            #raise ValueError("Classifier output NaNs/Infs")
        
        # Classification logits per graph (Identifying an attack): max over valid nodes only (mask padded nodes)
        logits_graph = logits_nodes.max(dim=1).values
        
        return logits_nodes, logits_graph
    
    
    
    
