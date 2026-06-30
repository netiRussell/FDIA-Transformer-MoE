import torch
import torch.nn as nn
from torch_geometric.nn import ChebConv
from .encoder_only_transformer_components import ProjectionWithLapPE

    

class CGCN_expert(nn.Module):
    """
      Chebushev GCN model from "Cyberattack_Detection_in_Large-Scale_Smart_Grids_using_Chebyshev_Graph_Convolutional_Networks"
    """
    def __init__(self, G, in_channels, num_nodes,
                 num_CGCN_layers, d_model, hidden_channels, 
                 Ks, dropout=0.1, leakyRelu_rate=0.1 ):
        super(CGCN_expert, self).__init__()
        
        # Local variables
        self.num_nodes = num_nodes
        
        # Embeddings inside the model
        self.LapPE = ProjectionWithLapPE( in_channels, d_model, dropout=dropout, 
                                         num_nodes=num_nodes, G=G )
        
        # Chebuchev Conv layers (Dynamic definition)
        self.chebConvs = nn.ModuleList()
        for index in range(num_CGCN_layers):
            in_channels = d_model if index == 0 else hidden_channels
            out_channels = d_model if index == num_CGCN_layers-1 else hidden_channels
            self.chebConvs.append( ChebConv(in_channels, out_channels, Ks) )
    
        
        # Layer Normalizations
        self.layerNorms = nn.ModuleList()
        for index in range(num_CGCN_layers // 2):
            u = d_model if (index+1)*2 == num_CGCN_layers else hidden_channels
            self.layerNorms.append( nn.LayerNorm(u) )
        
        # Dropouts
        self.dropouts = nn.ModuleList()
        for index in range(num_CGCN_layers):
            self.dropouts.append( nn.Dropout(dropout) )
        
        # Activation functions
        self.leakyRelu = nn.LeakyReLU(leakyRelu_rate)
        
        # Classifier
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x, edge_index, weights, *args, **kwargs): 
        # To be used for debugging only
        #if torch.isnan(x).any() or torch.isnan(weights).any():
        #    raise RuntimeError("Found NaN in inputs")

        # Get the batch size
        current_batchSize = x.shape[0] // self.num_nodes
        
        # Ensure flat node tensor matches B*N
        #assert x.size(0) == current_batchSize * self.num_nodes, \
          #  f"x has {x.size(0)} nodes, expected {current_batchSize*self.num_nodes}"
        
        # Reshape to (B, N, F)
        x = x.view(current_batchSize, self.num_nodes, -1).contiguous()
        
        # Get topology-aware positional encoding
        x = self.LapPE(x)
        
        # Reshape for PyG conv: (B*N, d_model)
        x = x.view(current_batchSize * self.num_nodes, -1).contiguous()
        
        # Dynamically go over each ChebConv with layerNorm added after every 2nd chebConv
        for idx, chebConv in enumerate(self.chebConvs):
            x = chebConv(x, edge_index, weights)
            
            if (idx+1) % 2 == 0:
                x = self.layerNorms[idx//2](x) # every 2nd iteration has this layer
            
            x = self.leakyRelu(x)
            x = self.dropouts[idx](x)
            
            #if not torch.isfinite(x).all():
             #   raise ValueError(f"Layer#{idx} output NaNs/Infs")

        # Reshape back to (B, N, d_model) for classifier
        x = x.view(current_batchSize, self.num_nodes, -1).contiguous()        

        # Classification logits per node (Localizing an attack)
        logits_nodes = self.classifier(x)
    
        # Squeeze => [B, N]
        logits_nodes = logits_nodes.squeeze(-1)
    
        # Classification logits per graph (Identifying an attack)
        logits_graph = logits_nodes.max(dim=1).values
    
        return logits_nodes, logits_graph
