import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class GCN(nn.Module):
    """
    GCN
    """

    def __init__(self, in_channels=2, num_GCN_layers=3, hidden_channels=32, 
                 dropout=0.5, num_nodes=300):
        super().__init__()

        # Model properties
        self.num_nodes = num_nodes
        
        # GCN (Dynamic definition)
        self.GCNs = nn.ModuleList()
        for index in range(num_GCN_layers):
            in_channels = in_channels if index == 0 else hidden_channels
            self.GCNs.append( GCNConv(in_channels, hidden_channels, normalize=True) )
        
        # Dropouts
        self.dropouts = nn.ModuleList()
        for index in range(num_GCN_layers+1): # +1 for the one before the classification
            self.dropouts.append( nn.Dropout(dropout) )
            
        # Classifier
        self.classifier = nn.Linear(hidden_channels, 1)
        

    def forward(self, x, edge_index, weights, **kwargs):

        # Dynamically go over each GCN with layerNorm added after every 2nd GCN
        for idx, GCNLayer in enumerate(self.GCNs):
            x = GCNLayer(x, edge_index, weights)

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