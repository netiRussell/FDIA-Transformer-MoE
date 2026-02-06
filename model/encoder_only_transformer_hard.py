import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder_only_transformer_components import TransformerAttention, FFN


class TransformerEncoderGMoEHard(nn.Module):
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
        list_of_experts, diffusion_bias, router_entropy_weight,
        router_z_loss_weight, router_temperature ):
        super().__init__()
        
        # Properties
        self.d_model = d_model
        self.d_router = d_router
        self.list_of_experts = list_of_experts
        self.router_entropy_weight = router_entropy_weight
        self.router_z_loss_weight = router_z_loss_weight
        self.router_temperature = router_temperature

        
        # Attention sublayer
        self.att = TransformerAttention(
            d_model = d_model,
            num_head = num_head,
            dropout = dropout,
            bias = True,
            diffusion_bias = diffusion_bias
        )
        
        # FFN sublayer
        self.ffn = FFN(
            d_model = d_model,
            d_router = d_router,
            num_experts = len(list_of_experts.experts)
        )

        # Dropout layer
        self.dropout = nn.Dropout(p=dropout)

        # layer-normalization layer
        self.LayerNorm_att = nn.LayerNorm(self.d_model)
        self.LayerNorm_moe = nn.LayerNorm(self.d_model)
        
        # Residual scaling (helps localization stability)
        self.att_res_scale = nn.Parameter(torch.tensor(0.1))  # learns the importance of attention
        self.moe_res_scale = nn.Parameter(torch.tensor(1.0))  # keeps experts strong

        
    def forward(self, embed_input, edge_index, weights, padding_mask=None, return_moe_aux=False):       
        eps = 1e-9
        batch_size, seq_len, _ = embed_input.size()
        
        ## Self-attention 
        att_sublayer = self.att(sequence = embed_input, key_value_states = None, 
                                att_mask = padding_mask)  # [batch_size, sequence_length, d_model]
        
        # Apply dropout before layer normalization for each sublayer
        att_sublayer = self.dropout(att_sublayer)
        # Layer normalization with scaled Residual connection from the original input
        att_normalized = self.LayerNorm_att(embed_input + self.att_res_scale * att_sublayer)           # [batch_size, sequence_length, d_model]
        
        ## FFN as a router
        ffn_sublayer = self.ffn(att_normalized)                                   # [batch_size, sequence_length, d_model]
   
        ## MoE trainable router (straight-through) + small aux losses
        # Router logits from FFN output (float32 for stability) per graph
        router_logits = ffn_sublayer.mean(dim=1).float()

        # Temperature
        """
            Low temperature (T < 1) → sharp, confident decisions
            High temperature (T > 1) → soft, uncertain decisions
        """
        T = max(float(self.router_temperature), 1e-6)
        router_logits = router_logits / T
        
        # Add Gumbel noise only during trainin (prevents early “winner-takes-all”)
        if self.training:
            g = -torch.log(-torch.log(torch.rand_like(router_logits) + eps) + eps)
            router_logits = router_logits + 0.5 * g 

        # Probabilities
        router_probs = F.softmax(router_logits, dim=-1)  # (B,E)

        # Expert probs for logging
        expert_id = torch.argmax(router_probs, dim=-1) # (B,)

        # Compute a meaningful router scaler per graph
        p_sel = router_probs.gather(1, expert_id[:, None]).squeeze(1)  # (B,)

        # Flatten (B,N,d_model) -> (B*N,d_model)
        x_flat = att_normalized.reshape(batch_size * seq_len, self.d_model)
        
        # Allocate output
        moe_flat = torch.empty_like(x_flat)
        
        # Apply MoE per graph 
        N = seq_len
        for b in range(batch_size):
            eid = int(expert_id[b].item())
            start, end = b * N, (b + 1) * N
        
            # Nodes for graph b
            x_b = x_flat[start:end]
        
            # Edges for graph b (offset slicing)
            mask = (
                (edge_index[0] >= start) & (edge_index[0] < end) &
                (edge_index[1] >= start) & (edge_index[1] < end)
            )
            ei_b = edge_index[:, mask] - start
            w_b  = weights[mask]
        
            out_b = self.list_of_experts(x_b, ei_b, w_b, expert_idx=eid)
        
            # Switch-style prob weighting (router gets useful signal)
            out_b = out_b * p_sel[b]
        
            moe_flat[start:end] = out_b
        
        moe_out = moe_flat.view(batch_size, seq_len, self.d_model)

        # Dropout + scaled residual + LN
        moe_out = self.dropout(moe_out)
        final_out = self.LayerNorm_moe(att_normalized + self.moe_res_scale * moe_out)

        ## Aux losses
        E = router_probs.size(-1)

        # fraction of graphs routed to each expert (from hard assignments)
        f = F.one_hot(expert_id, num_classes=E).float().mean(dim=0)     # (E,)
        
        # mean probability mass per expert
        p = router_probs.mean(dim=0)                                   # (E,)
        
        # Switch load balancing loss
        lb_loss = (E * (p * f).sum())                                  # (scalar)
        
        # Final loss computation
        z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean()
        moe_aux_loss = lb_loss * self.router_entropy_weight + z_loss * self.router_z_loss_weight


        if return_moe_aux:
            return final_out, moe_aux_loss, expert_id
        
        return final_out