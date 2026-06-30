import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

class GATv2(nn.Module):
    """
    GATv2
    """

    def __init__(self, in_channels=2, num_GAT_layers=3, hidden_channels=32, 
                 num_heads=1, dropout=0.5, num_nodes=300):
        super().__init__()
        
        concat_hidden_channels = hidden_channels*num_heads

        # Model properties
        self.num_nodes = num_nodes
        
        # GATv2 (Dynamic definition)
        self.GATs = nn.ModuleList()
        for index in range(num_GAT_layers):
            in_channels = in_channels if index == 0 else concat_hidden_channels
            self.GATs.append( GATv2Conv(in_channels, hidden_channels, heads=num_heads, edge_dim=1, dropout=dropout) )
        
        # Layer Normalizations
        self.layerNorms = nn.ModuleList()
        for index in range(num_GAT_layers // 2):
            self.layerNorms.append( nn.LayerNorm(concat_hidden_channels) )
        
        # Dropouts
        self.dropouts = nn.ModuleList()
        for index in range(num_GAT_layers+1): # +1 for the one before the classification
            self.dropouts.append( nn.Dropout(dropout) )
            
        # Classifier
        self.classifier = nn.Linear(concat_hidden_channels, 1)
        

    def forward(self, x, edge_index, weights, **kwargs):

        # Dynamically go over each GATv2 with layerNorm added after every 2nd GATv2
        for idx, GATv2Layer in enumerate(self.GATs):
            x = GATv2Layer(x, edge_index, weights)
            
            if (idx+1) % 2 == 0:
                x = self.layerNorms[idx//2](x) # every 2nd iteration has this layer
            
            x = F.relu(x)
            x = self.dropouts[idx](x)
            
            # To be used for debugging only
            #if not torch.isfinite(x).all():
            #    raise ValueError(f"Layer#{idx} output NaNs/Infs")
        
        # from [total_nodes, u] -> [batch_size, num_nodes, u]
        B = x.size(0) // self.num_nodes
        x = x.view(B, self.num_nodes, x.size(-1))

        # Apply dropout before the classification
        x = self.dropouts[-1](x)
        
        # Classification logits per node (Localizing an attack)
        logits_nodes = self.classifier(x).squeeze(-1)              # [batch_size, num_nodes]
        # To be used for debugging only
        #if not torch.isfinite(logits_nodes).all():
        #    raise ValueError("Classifier output NaNs/Infs")
        
        # Classification logits per graph (Identifying an attack): max over valid nodes only (mask padded nodes)
        logits_graph = logits_nodes.max(dim=1).values
        
        return logits_nodes, logits_graph