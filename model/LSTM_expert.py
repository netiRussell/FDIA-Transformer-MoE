import torch
import torch.nn as nn
from torch_geometric.nn import ARMAConv
from .encoder_only_transformer_components import ProjectionWithLapPE

class LSTM_expert(nn.Module):
    """
    LSTM
    """
    def __init__(self, G, in_channels, num_nodes, num_LSTM_layers, 
                 d_model, hidden_channels, dropout=0.3):
        super(LSTM_expert, self).__init__()
        
        # Local variables
        self.num_nodes = num_nodes
        
        # Embeddings inside the model
        self.LapPE = ProjectionWithLapPE( in_channels, d_model, 
                                         dropout=dropout, num_nodes=num_nodes, G=G )
        
        # LSTM layers
        self.lstm = nn.LSTM(d_model, hidden_channels, proj_size=d_model, 
                            num_layers=num_LSTM_layers, bias=True, batch_first=True, dropout=dropout )
            
        # Normalization layer
        self.layerNorm = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Classifier
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x, edge_index, weights, batch):
        # To be used for debugging only
        #if torch.isnan(x).any() or torch.isnan(weights).any():
        #    raise RuntimeError("Found NaN in inputs")

        # Get the batch size
        current_batchSize = int(batch.max().item()) + 1
        
        # Ensure flat node tensor matches B*N
        assert x.size(0) == current_batchSize * self.num_nodes, \
            f"x has {x.size(0)} nodes, expected {current_batchSize*self.num_nodes}"
        
        # Reshape to (B, N, F)
        x = x.view(current_batchSize, self.num_nodes, -1).contiguous()
        
        # Get topology-aware positional encoding
        x = self.LapPE(x)
        
        # LSTM main logic
        x, _ = self.lstm(x)
        x = self.layerNorm(x)
        x = self.dropout(x)

        # Classification logits per node (Localizing an attack)
        logits_nodes = self.classifier(x)
    
        # Squeeze => [B, N]
        logits_nodes = logits_nodes.squeeze(-1)
    
        # Classification logits per graph (Identifying an attack)
        logits_graph = logits_nodes.max(dim=1).values
    
        return logits_nodes, logits_graph
