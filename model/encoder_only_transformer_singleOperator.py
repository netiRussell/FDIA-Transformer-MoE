import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder_only_transformer_components import TransformerAttention, FFN

class TransformerEncoderSingleOperator(nn.Module):
    """
    Encoder layer of the Transformer with MoE after FFN
    Sublayers: TransformerAttention
               Residual LayerNorm
               FNN
               Residual LayerNorm
    Args:
            d_model: 512 model hidden dimension
            d_router: hidden dimension of the feed forward network
            num_head: 8 Number of attention heads.
            dropout:  0.1 dropout rate
            list_of_experts: list with PyTorch experts present in MoE
            
            bias: Whether to include bias in linear projections.
              
    """

    def __init__( self, d_model, d_router, num_head, dropout, 
        expert, diffusion_bias, router_entropy_weight,
        router_z_loss_weight, router_temperature ):
        super().__init__()
        
        # Properties
        self.d_model = d_model
        self.d_router = d_router
        self.expert = expert

        
        # Attention sublayer
        self.att = TransformerAttention(
            d_model = d_model,
            num_head = num_head,
            dropout = dropout,
            bias = True,
            diffusion_bias = diffusion_bias
        )
        
        # Dropout layer
        self.dropout = nn.Dropout(p=dropout)

        # layer-normalization layer
        self.LayerNorm_att = nn.LayerNorm(self.d_model)
        self.LayerNorm_moe = nn.LayerNorm(self.d_model)
        
    def forward(self, embed_input, embed_temporal, edge_index, weights, padding_mask=None, return_moe_aux=False):       
        eps = 1e-9
        batch_size, num_nodes, _ = embed_input.size()
        
        ## Self-attention 
        att_sublayer = self.att(sequence = embed_input, key_value_states = None, 
                                att_mask = padding_mask)  # [batch_size, sequence_length, d_model]
        
        # Apply dropout before layer normalization for each sublayer
        att_sublayer = self.dropout(att_sublayer)
        # Layer normalization with scaled Residual connection from the original input
        att_normalized = self.LayerNorm_att(embed_input + att_sublayer)           # [batch_size, sequence_length, d_model]

        # Flatten (B,N,d_model) -> (B*N,d_model)
        x_flat = att_normalized.reshape(batch_size * num_nodes, self.d_model)

        # Optional temporal application
        # Prepare temporal representation for LSTM experts
        if embed_temporal is not None:
            # shape: (B, N, S, d_model)
            # Replace the last timestamp with the current layer representation
            x_flat = torch.cat([
                    embed_temporal[:, :, :-1, :], # previous timestamps
                    att_normalized.unsqueeze(2) # current timestamp
                ], dim=2)
            x_flat = x_flat.reshape(batch_size*num_nodes, embed_temporal.shape[2], self.d_model)

        # Single operator  
        out_flat = self.expert(x_flat, edge_index, weights, None, moe_score=0.5)
        out_e = out_flat.unflatten(0, (batch_size, num_nodes)) 
            
        # Dropout + scaled residual + LN
        out_e = self.dropout(out_e)
        final_out = self.LayerNorm_moe(att_normalized + out_e)
        
        return final_out