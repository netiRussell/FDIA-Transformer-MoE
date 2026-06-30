import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder_only_transformer_components import TransformerAttention, FFN

class TransformerEncoderGMoESoft(nn.Module):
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

        # Layer-normalization layer
        self.LayerNorm_att = nn.LayerNorm(self.d_model)
        #self.LayerNorm_exp = nn.ModuleList([nn.LayerNorm(self.d_model) for _ in range(len(list_of_experts.experts))])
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
        
        ## FFN as a router
        ffn_sublayer = self.ffn(att_normalized)                                   # [batch_size, sequence_length, d_model]
   
        ## MoE trainable router (straight-through) + small aux losses
        # Router logits from FFN output (float32 for stability) per graph
        router_logits = ffn_sublayer.mean(dim=1).float()
        
        num_experts = len(self.list_of_experts.experts)
        #assert router_logits.shape[-1] == num_experts, \
            #f"Router logits last dim must be num_experts={num_experts}, got {router_logits.shape}"

        # Temperature
        """
            Low temperature (T < 1) → sharp, confident decisions
            High temperature (T > 1) → soft, uncertain decisions
        """
        T = max(float(self.router_temperature), 1e-6)
        router_logits = router_logits / T
        
        # Save clean logits for the aux. loss
        router_logits_clean = router_logits
        
        # Add Gumbel noise only during trainin (prevents early “winner-takes-all”)
        if self.training:
            g = -torch.log(-torch.log(torch.rand_like(router_logits) + eps) + eps)
            router_logits = router_logits + 0.5 * g 

        # Probabilities
        router_probs = F.softmax(router_logits, dim=-1)  # (B,E)

        # Flatten (B,N,d_model) -> (B*N,d_model)
        x_flat = att_normalized.reshape(batch_size * num_nodes, self.d_model)

        # Optional temporal application
        # Prepare temporal representation for LSTM experts
        if embed_temporal is not None:
            # shape: (B, N, S, d_model)
            # Replace the last timestamp with the current layer representation
            x_temp_flat = torch.cat([
                    embed_temporal[:, :, :-1, :], # previous timestamps
                    att_normalized.unsqueeze(2) # current timestamp
                ], dim=2)
            x_temp_flat = x_temp_flat.reshape(batch_size*num_nodes, embed_temporal.shape[2], self.d_model)
        else:
            x_temp_flat = None

        # Expert application
        expert_out_sum = 0.0
        for e in range(num_experts):                                  # run both experts (E=2)
            moe_score = router_probs[:, e]
            w_e = moe_score.reshape(batch_size, 1, 1) # (B,1,1)
            if self.list_of_experts.experts[e].is_temporal_expert:
                # LSTM requires flattened sequences: (B*N, S, D). 
                # Therefore moe_score must also be expanded to B*N.
                moe_score = moe_score.reshape(batch_size, 1)
                moe_score = moe_score.repeat_interleave(num_nodes, dim=0)
            else:
                moe_score = w_e
            out_flat = self.list_of_experts(x_flat, x_temp_flat, edge_index, weights, expert_idx=e, moe_score=moe_score)
            out_e = out_flat.unflatten(0, (batch_size, num_nodes)) 
            expert_out_sum = expert_out_sum + out_e * w_e 
        moe_out = expert_out_sum
        
        # Expert probs for logging
        expert_id = torch.argmax(router_probs, dim=-1) 

        # Dropout + scaled residual + LN
        moe_out = self.dropout(moe_out)
        final_out = self.LayerNorm_moe(att_normalized + moe_out)

        ## Aux losses
        avg_probs = router_probs.mean(dim=0)       # (E,) average over batch
        
        # Encourage balanced expert usage (maximize entropy)
        entropy = -(avg_probs * (avg_probs + eps).log()).sum()   # scalar
        
        # Compute z-loss on the logits that do not have the Gumbel noise added to them
        z_loss = torch.logsumexp(router_logits_clean, dim=-1).pow(2).mean()
        
        # Final aux loss
        moe_aux_loss = (-entropy) * self.router_entropy_weight + z_loss * self.router_z_loss_weight


        if return_moe_aux:
            return final_out, moe_aux_loss, expert_id
        
        return final_out