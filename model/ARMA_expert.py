import torch
import torch.nn as nn
from torch_geometric.nn import ARMAConv
from .encoder_only_transformer_components import ProjectionWithLapPE

class GNNArma_expert(nn.Module):
    """
    GNN encoder using ARMA filters.
    """
    def __init__(self, G, in_channels, num_nodes,
                 num_ARMA_layers, hidden_channels, d_model, 
                 num_stacks=3, num_layers=2, dropout=0.3, leakyRelu_rate=0.1):
        super(GNNArma_expert, self).__init__()
        
        # Local variables
        self.num_nodes = num_nodes
        
        # Embeddings inside the model
        self.LapPE = ProjectionWithLapPE( in_channels, d_model, dropout=dropout, 
                                         num_nodes=num_nodes, G=G, batch_size=4 )
        
        # ARMA convolutional graph layers (Dynamic definition)
        self.ARMAconvs = nn.ModuleList()
        for index in range(num_ARMA_layers):
            in_channels = d_model if index == 0 else hidden_channels
            out_channels = d_model if index == num_ARMA_layers-1 else hidden_channels
            self.ARMAconvs.append( ARMAConv(in_channels, out_channels,
                                  num_stacks=num_stacks, num_layers=num_layers) )
        
        # Layer Normalizations
        self.layerNorms = nn.ModuleList()
        for index in range(num_ARMA_layers // 2):
            u = d_model if (index+1)*2 == num_ARMA_layers else hidden_channels
            self.layerNorms.append( nn.LayerNorm(u) )
        
        # Dropouts
        self.dropouts = nn.ModuleList()
        for index in range(num_ARMA_layers):
            self.dropouts.append( nn.Dropout(dropout) )
        
        # Activation functions
        self.leakyRelu = nn.LeakyReLU(leakyRelu_rate)
        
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
        
        # Reshape for PyG conv: (B*N, d_model)
        x = x.view(current_batchSize * self.num_nodes, -1).contiguous()
        
        
        # Dynamically go over each ArmaConv with layerNorm added after every 2nd ArmaConv
        for idx, ARMALayer in enumerate(self.ARMAconvs):
            x = ARMALayer(x, edge_index, weights)
            if (idx+1) % 2 == 0:
                x = self.layerNorms[idx//2](x) # every 2nd iteration has this layer
            
            x = self.leakyRelu(x)
            x = self.dropouts[idx](x)
            
            # To be used for debugging only
            #if not torch.isfinite(x).all():
            #    raise ValueError(f"Layer#{idx} output NaNs/Infs")
            
        # Reshape back to (B, N, d_model) for classifier
        x = x.view(current_batchSize, self.num_nodes, -1).contiguous()        

        # Classification logits per node (Localizing an attack)
        logits_nodes = self.classifier(x)
    
        # Squeeze => [B, N]
        logits_nodes = logits_nodes.squeeze(-1)
    
        # Classification logits per graph (Identifying an attack)
        logits_graph = logits_nodes.max(dim=1).values
    
        return logits_nodes, logits_graph
