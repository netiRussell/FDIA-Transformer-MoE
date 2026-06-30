"""
[NOTE] - the following code is a modified version of: https://github.com/raulgadea/T-GAT/blob/main/models/tgat.py 

Modifications include:
    - The arguments were adapted to the rest of the codebase
    - Redundant  (for our purposes) code was deleted
    - Implemented multi-layer application
    - Added dropout, activation fucntions, and the final classifier logic
    - Depth is added following LSTM-like approach with the hidden states reused as an input to the next layer
    - Substituted the reshapes, associated with the r,u computations, with the chunk function
"""

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv


class TGATCell(nn.Module):
    """
    Implementation of the TGAT Cell for spatio-temporal forecasting

    Args:
        in_channels: Model input length
        out_channels: Model output length
        num_heads: Number of multi-head-attentions.
        concat: If set to :obj:`False`, the multi-head
            attentions are averaged instead of concatenated.
        dropout: Dropout probability of the normalized
            attention coefficients which exposes each node to a stochastically
            sampled neighborhood during training.
        share_weights: If set to :obj:`True`, the same matrix
            will be applied to the source and the target node of every edge.
        **kwargs (optional): Additional arguments of GATv2.
    """

    def __init__(
            self,
            batch_size: int,
            in_channels: int,
            out_channels: int,
            num_heads: int = 1,
            concat: bool = True,
            dropout: float = 0.,
            share_weights: bool = False,
            use_edge_weights = False,
            **kwargs

    ):
        super().__init__()
        if concat:
            assert out_channels % num_heads == 0, 'incorrect number num_heads'
            hidden_channels = out_channels // num_heads
        else:
            hidden_channels = out_channels
        self._batch_size = batch_size
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._num_heads = num_heads
        self._concat = concat
        self._dropout = dropout
        self._share_weights = share_weights
        self._use_edge_weights = use_edge_weights

        edge_dim = None
        if self._use_edge_weights:
            edge_dim = 1

        self.conv1 = GATv2Conv(in_channels + out_channels, hidden_channels * 2, heads=num_heads, concat=concat,
                               dropout=dropout, edge_dim=edge_dim, share_weights=share_weights, **kwargs)

        self.conv2 = GATv2Conv(in_channels + out_channels, hidden_channels, heads=num_heads, concat=concat, 
                               dropout=dropout, edge_dim=edge_dim, share_weights=share_weights, **kwargs)

    def forward(self, x, edge_index, edge_weight, h):
        """
        Forward propagation

        Args:
            x: input matrix
            edge_index: Sparse adjacency matrix
            edge_weight: Sparse weight adjacency matrix
            h: Hidden state of previous cell

        Returns: Forward output

        """
        # Concatenation 1
        cat1 = torch.cat((x, h), dim=1)

        # Convolution 1
        if self._use_edge_weights:
            ru = torch.sigmoid(self.conv1(cat1, edge_index, edge_weight))
        else:
            ru = torch.sigmoid(self.conv1(cat1, edge_index))

        # r, u
        r, u = torch.chunk(ru, chunks=2, dim=-1)

        # Concatenation 2
        cat2 = torch.cat((x, r * h), dim=1)

        # c, Convolution 2
        if self._use_edge_weights:
            c = torch.tanh(self.conv2(cat2, edge_index, edge_weight))
        else:
            c = torch.tanh(self.conv2(cat2, edge_index))

        # h
        h = u * h + (1.0 - u) * c
        return h


class TGAT_layer(torch.nn.Module):
    """
    Implementation of the TGAT for spatio-temporal forecasting

    Args:
        in_channels: Model input length
        out_channels: Model output length
        num_heads: Number of multi-head-attentions.
        concat: If set to :obj:`False`, the multi-head
            attentions are averaged instead of concatenated.
        dropout: Dropout probability of the normalized
            attention coefficients which exposes each node to a stochastically
            sampled neighborhood during training.
        share_weights: If set to :obj:`True`, the same matrix
            will be applied to the source and the target node of every edge.
        **kwargs (optional): Additional arguments of GATv2.
    """

    def __init__(self,
                in_channels,
                batch_size: int,
                hidden_channels: int,
                num_heads: int = 1,
                concat: bool = True,
                dropout: float = 0.,
                share_weights: bool = False,
                use_edge_weights=False,
                **kwargs
                ):
        super().__init__()

        self._batch_size = batch_size
        self._hidden_channels = hidden_channels
        self._num_heads = num_heads
        self._concat = concat
        self._dropout = dropout
        self._share_weights = share_weights
        self.gatcell = TGATCell(batch_size, in_channels, hidden_channels, num_heads=num_heads, concat=concat, dropout=dropout,
                                share_weights=share_weights, use_edge_weights=use_edge_weights, **kwargs)

    def forward(self, x, edge_index, weights, **kwargs):
        """
        Forward propagation

        Args:
            x: input matrix
            edge_index: Sparse adjacency matrix
            edge_weight: Sparse weight adjacency matrix

        Returns: Forward output

        """
 
        # Pre-define layer-specific data
        batch_nodes = x.size(0)
        pre_len = x.size(1)
        h_holder = torch.zeros(pre_len, batch_nodes, self._hidden_channels, device=x.device, dtype=x.dtype)
        h = torch.zeros(batch_nodes, self._hidden_channels, device=x.device, dtype=x.dtype)

        # Main TGAT loop
        for step in range(pre_len):
            xt = x[:, step, :]
            h = self.gatcell(xt, edge_index, weights, h) # [NOTE] the original TGAT doesn't use edge weights, so neither do we
            h_holder[step] = h

        # Regroup as a time sequence
        h_holder = h_holder.transpose(0, 1) # [B*N, S, U]

        return h_holder        


class TGAT(torch.nn.Module):

    def __init__(self,
                in_channels,
                num_TGAT_layers,
                batch_size: int,
                hidden_channels: int,
                num_heads: int = 1,
                concat: bool = True,
                dropout: float = 0.,
                share_weights: bool = False,
                num_nodes=300,
                **kwargs
                ):
        super().__init__()

        # Model-specific attributes
        self.num_nodes = num_nodes

        # Set of TGATs 
        self.TGATs = nn.ModuleList([TGAT_layer(in_channels, batch_size, hidden_channels, 
                                    num_heads, concat, dropout, share_weights)] +
                                    [TGAT_layer(hidden_channels, batch_size, hidden_channels, 
                                    num_heads, concat, dropout, share_weights) for _ in range(num_TGAT_layers-1)] )
        
        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Classifier
        self.classifier = nn.Linear(hidden_channels, 1)
    
    def forward(self, x, edge_index, weights, **kwargs):
        # TGAT
        for TGATlayer in self.TGATs:
            x = TGATlayer(x, edge_index, weights) 
            x = self.dropout(x)
        
        # Select the last timestamp
        x = x[:, -1, :]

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