import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder_only_transformer_components import TransformerAttention, FFN

class TransformerEncoderGMoEHard(nn.Module):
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
        self.LayerNorm_moe = nn.LayerNorm(self.d_model)
    
    def unflatten_expert_output(self, out, num_graphs, num_nodes):
        """
        Converts expert outputs to (num_graphs, num_nodes, d_model).
        """

        # Case 1: graph experts usually return (G*N, D)
        if out.dim() == 2:
            out = out.unflatten(0, (num_graphs, num_nodes))
            # (G, N, D)

        # Case 2: LSTM may return (G*N, S, D) or already (G, N, D)
        elif out.dim() == 3:
            if out.size(0) == num_graphs * num_nodes:
                out = out.unflatten(0, (num_graphs, num_nodes))
                # (G, N, S, D)
            elif out.size(0) == num_graphs and out.size(1) == num_nodes:
                # Already (G, N, D)
                pass
            else:
                raise RuntimeError(
                    f"Unexpected 3D expert output shape: {out.shape}. "
                    f"Expected (G*N, S, D) or (G, N, D)."
                )

        # Case 3: LSTM may already return (G, N, S, D)
        elif out.dim() == 4:
            if out.size(0) != num_graphs or out.size(1) != num_nodes:
                raise RuntimeError(
                    f"Unexpected 4D expert output shape: {out.shape}. "
                    f"Expected (G, N, S, D)."
                )

        else:
            raise RuntimeError(f"Unexpected expert output shape: {out.shape}")

        # If expert returned a sequence, keep only last timestamp
        if out.dim() == 4:
            out = out[:, :, -1, :]
            # (G, N, D)

        if out.shape != (num_graphs, num_nodes, self.d_model):
            raise RuntimeError(
                f"Expert output must become ({num_graphs}, {num_nodes}, {self.d_model}), "
                f"but got {out.shape}."
            )

        return out

        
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

        # Expert probs for logging
        expert_id = router_probs.argmax(dim=-1) # (B,)

        # Group graphs by expert and then run each expert once
        moe_out = torch.empty_like(att_normalized) # (B, N, D)
        total_edges = edge_index.size(1)
        edges_per_graph = total_edges // batch_size

        # First graph's edge_index
        base_ei = edge_index[:, :edges_per_graph].contiguous()

        # Per-graph edge weights
        if weights.dim() == 1:
            w_graph = weights.contiguous().view(batch_size, edges_per_graph)
        else:
            w_graph = weights.contiguous().view(
                batch_size, edges_per_graph, *weights.shape[1:]
            )

        # Optional temporal application
        # Prepare temporal representation for LSTM experts
        if embed_temporal is not None:
            # embed_temporal: (B, N, S, D)
            # att_normalized: (B, N, D)
            x_temporal_current = torch.cat(
                [
                    embed_temporal[:, :, :-1, :],   # (B, N, S-1, D)
                    att_normalized.unsqueeze(2)     # (B, N, 1, D)
                ],
                dim=2
            )
            # x_temporal_current: (B, N, S, D)
        else:
            x_temporal_current = None

        # Loop over experts
        num_experts = len(self.list_of_experts.experts)
        for e in range(num_experts):
            g = (expert_id == e).nonzero(as_tuple=False).flatten()  # selected graph IDs

            if g.numel() == 0:
                continue

            num_selected = g.numel()

            # Current timestamp input for non-temporal experts
            x_e = att_normalized.index_select(0, g).reshape(-1, self.d_model)
            # x_e: (num_selected*N, D)

            # Temporal input for temporal experts
            if x_temporal_current is not None:
                x_temporal_e = x_temporal_current.index_select(0, g) # (num_selected, N, S, D)

                x_temporal_e = x_temporal_e.reshape(
                    num_selected * num_nodes,
                    x_temporal_e.size(2),
                    self.d_model
                ).contiguous() # (num_selected*N, S, D) 
            else:
                x_temporal_e = None

            # Build edge_index for this packed sub-batch
            input_offsets = (
                torch.arange(num_selected, device=edge_index.device, dtype=base_ei.dtype)
                * num_nodes
            ).view(1, -1, 1)

            ei_e = (base_ei.unsqueeze(1) + input_offsets).reshape(2, -1)

            # Gather matching edge weights
            if weights.dim() == 1:
                w_e = w_graph.index_select(0, g).reshape(-1)
            else:
                w_e = w_graph.index_select(0, g).reshape(
                    num_selected * edges_per_graph,
                    *weights.shape[1:]
                )

            # Pass actual router score for this expert
            moe_score_e = router_probs.index_select(0, g)[:, e].reshape(num_selected, 1, 1)

            # Run selected samples through this expert
            out_e = self.list_of_experts(
                x_e,
                x_temporal_e,
                ei_e,
                w_e,
                expert_idx=e,
                moe_score=moe_score_e
            )

            # Normalize expert output to (num_selected, N, D)
            out_e = self.unflatten_expert_output(out_e, num_selected, num_nodes)

            # Write results back
            moe_out.index_copy_(0, g, out_e)

        # Dropout + scaled residual + LN
        moe_out = self.dropout(moe_out)
        final_out = self.LayerNorm_moe(att_normalized + moe_out)

        ## Aux losses
        E = router_probs.size(-1)

        # fraction of graphs routed to each expert (from hard assignments)
        f = F.one_hot(expert_id, num_classes=router_probs.size(-1)).float().mean(dim=0)  # (E,)
        
        # mean probability mass per expert
        p = router_probs.mean(dim=0)                                   # (E,)
        
        # Switch load balancing loss
        lb_loss = router_probs.size(-1) * (p * f).sum()
        
        # Compute z-loss on the logits that do not have the Gumbel noise added to them
        z_loss = torch.logsumexp(router_logits_clean, dim=-1).pow(2).mean()

        # Final loss computation
        moe_aux_loss = lb_loss * self.router_entropy_weight + z_loss * self.router_z_loss_weight


        if return_moe_aux:
            return final_out, moe_aux_loss, expert_id
        
        return final_out