"""
The following code is the modified version of: https://huggingface.co/datasets/bird-of-paradise/transformer-from-scratch-tutorial/blob/main/Transformer_Implementation_Tutorial.ipynb
Modifications:
    - Cos/Sine PE is substituted with Graph-aware positional encoding(LapPE)
    - Embeddings are omitted
    - Full-Transformer structure is modified to convert the model into Encoder-only
    - Feed Forward Network is modified for MoE to be applied instead
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx

# # # # # #
# Helpers #
# # # # # #
def compute_lap_pe_from_nx(G: nx.Graph, num_nodes: int, d_model: int):
    """
    Compute Laplacian positional encodings (LapPE) from a NetworkX graph.
    The whole idea is to 
    1) Find normalized Laplacian
    2) Get its eigenvectors
    3) Skip the first eigenvector because it’s basically constant 
        (all nodes get ~same value amd therefore there is no positional info)
    4) Use eigenvectors to represent each node's position and role in the network

    Returns:
        pos_enc: Tensor of shape (num_nodes, d_model)
    """
    # Normalized Laplacian L = I - D^{-1/2} A D^{-1/2}
    L = nx.normalized_laplacian_matrix(G).astype(np.float32)  # scipy sparse
    L_dense = L.toarray()

    # Eigen-decomposition
    eigvals, eigvecs = np.linalg.eigh(L_dense)  # eigvecs: (num_nodes, num_nodes)

    # Sort by ascending eigenvalue (just to be explicit)
    idx = np.argsort(eigvals)
    eigvecs = eigvecs[:, idx]

    # Skip the first eigenvector (constant) and take the next d_model
    k = min(d_model, eigvecs.shape[1] - 1)
    pos_enc = eigvecs[:, 1:1 + k]  # (num_nodes, k)

    # Pad with zeros if k < d_model
    if k < d_model:
        pad = np.zeros((num_nodes, d_model - k), dtype=np.float32)
        pos_enc = np.concatenate([pos_enc, pad], axis=1)  # (num_nodes, d_model)

    return torch.from_numpy(pos_enc).float()


# Diffusion bias helper (random-walk diffusion)
def compute_rw_diffusion_bias_from_nx(G: nx.Graph, num_nodes: int, steps: int = 4, eps: float = 1e-6):
    """
    1) Uses k-step random walk diffusion: D = P^steps, where P = D^{-1}A.
    2) Converts to log-space and normalizes for stable logits addition.
    Returns diffusion bias matrix D of shape (N, N).
    """
    A = nx.to_numpy_array(G, nodelist=range(num_nodes), dtype=np.float32)  # (N, N)
    deg = A.sum(axis=1, keepdims=True) + eps
    P = A / deg  # row-normalized transition matrix

    D = np.linalg.matrix_power(P, steps)  # (N, N), offline cost only

    # Convert to "logit-like" bias and normalize (prevents scale issues)
    D = np.log(D + eps).astype(np.float32)
    D = (D - D.mean()) / (D.std() + eps)

    return torch.from_numpy(D).float()  # (N, N)



# # # # # #
# Classes #
# # # # # #
class ProjectionWithLapPETemporal(nn.Module):
    # [IMPORTANT] - assumed, seq_length == num_nodes
    # [NOTE] - Embeddings are omitted since for FDIA detection, inputs are typically measurements.
    #       These are continuous numbers (floats), not discrete IDs.
    def __init__(self, in_channels, d_model, dropout=0.1, num_nodes=300, G=None, seq_length=1):
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.seq_length = seq_length
        self.projection = nn.Linear(self.in_channels, self.d_model)
        self.scaling = float(math.sqrt(self.d_model))

        self.layernorm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.lap_pe_scale = nn.Parameter(torch.tensor(0.5))
        
        # Ensure graph has been passed to the init method
        assert G is not None, "Networkx graph G is None in EmbeddingWithProjection's initialization method"
        
        # Compute Laplacian positional encoding
        lap_pe = compute_lap_pe_from_nx(G, num_nodes, d_model) # shape (N, d_model)
        
        # Expand LapPE to fit the embeddings
        # Save LapPE but ensure it is deosn't get updated via backpropagation
        self.register_buffer("lap_pe", lap_pe)
    
    def forward(self, x):
        B, N, S, F = x.shape

        # Project the input to the d_model space
        x = self.projection(x) * self.scaling # (B, N, S, d_model)
        lap_pe = self.lap_pe[:N].to(device=x.device, dtype=x.dtype) # (N, d_model)
        lap_pe = lap_pe.unsqueeze(0).unsqueeze(2) # lap_pe: (1, N, 1, d_model)
        
        # In addition, we apply dropout to the sums of the embeddings 
        # in both the encoder and decoder stacks. For the base model, we use a rate of Pdrop = 0.1.
        normalized_sum = self.layernorm(x + self.lap_pe_scale * lap_pe)
        final_output = self.dropout(normalized_sum)
        return final_output

class ProjectionWithLapPE(nn.Module):
    # [IMPORTANT] - assumed, seq_length == num_nodes
    # [NOTE] - Embeddings are omitted since for FDIA detection, inputs are typically measurements.
    #       These are continuous numbers (floats), not discrete IDs.
    def __init__(self, in_channels, d_model, dropout=0.1, num_nodes=300, G=None):
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.projection = nn.Linear(self.in_channels, self.d_model)
        self.scaling = float(math.sqrt(self.d_model))

        self.layernorm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.lap_pe_scale = nn.Parameter(torch.tensor(0.5))
        
        # Ensure graph has been passed to the init method
        assert G is not None, "Networkx graph G is None in EmbeddingWithProjection's initialization method"
        
        # Compute Laplacian positional encoding
        lap_pe = compute_lap_pe_from_nx(G, num_nodes, d_model) # shape (N, d_model)
        
        # Expand LapPE to fit the embeddings
        # Save LapPE but ensure it is deosn't get updated via backpropagation
        self.register_buffer("lap_pe", lap_pe)
    
    def forward(self, x):
        B, N, F = x.shape

        # Project the input to the d_model space
        x = self.projection(x) * self.scaling               # (B, N, d_model)
        lap_pe = self.lap_pe[:N].to(device=x.device, dtype=x.dtype)   # (N, d_model)
        lap_pe = lap_pe.unsqueeze(0).expand(B, -1, -1)                # (B, N, d_model)
        
        # In addition, we apply dropout to the sums of the embeddings 
        # in both the encoder and decoder stacks. For the base model, we use a rate of Pdrop = 0.1.
        normalized_sum = self.layernorm(x + self.lap_pe_scale * lap_pe)
        final_output = self.dropout(normalized_sum)
        return final_output


class TransformerAttention(nn.Module):
    """
    Transformer Scaled Dot Product Attention Module
    [IMPORTANT] - this class assumes to be used only for self-attention since there is no cross-attention in an Encoder-only Transformer
    [IMPORTANT] - assumed, seq_length == num_nodes
    
    Args:
        d_model: Total dimension of the model.
        num_head: Number of attention heads.
        dropout: Dropout rate for attention scores.
        bias: Whether to include bias in linear projections.

    Inputs:
        sequence: input sequence for self-attention and the query for cross-attention
        key_value_state: input for the key, values for cross-attention
    """
    def __init__(self, d_model, num_head, dropout=0.1, bias=True, diffusion_bias=None): # infer d_k, d_v, d_q from d_model
        super().__init__()  # Missing in the original implementation
        assert d_model % num_head == 0, "d_model must be divisible by num_head"
        self.d_model = d_model
        self.num_head = num_head
        self.d_head=d_model//num_head
        self.dropout_rate = dropout  # Store dropout rate separately

        # linear transformations
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.output_proj = nn.Linear(d_model, d_model, bias=bias)

        # Dropout layer
        self.dropout = nn.Dropout(p=dropout)

        # Initiialize scaler
        self.scaler = float(1.0 / math.sqrt(self.d_head)) # Store as float in initialization
        
        # Diffusion bias
        if diffusion_bias is not None:
            self.register_buffer("diffusion_bias", diffusion_bias.unsqueeze(0).unsqueeze(0))
        else:
            self.diffusion_bias = None

        # Learnable scale (gate)
        # Useful to avoid imbalance introduction to the model by including the topological information
        # The model will learn on its own how much it needs to refer to the layout of the bus system
        self.diffusion_scale = nn.Parameter(torch.tensor(0.0))
        

    def forward(self, sequence, key_value_states = None, att_mask=None):
        """Input shape: [batch_size, seq_len, d_model=num_head * d_head]"""
        batch_size, seq_len, model_dim = sequence.size()

        # Check only critical input dimensions
        #assert model_dim == self.d_model, f"Input dimension {model_dim} doesn't match model dimension {self.d_model}"
        #if key_value_states is not None:
            #assert key_value_states.size(-1) == self.d_model, \
            #f"Cross attention key/value dimension {key_value_states.size(-1)} doesn't match model dimension {self.d_model}"
        
        # Linear projections and reshape for multi-head
        Q_state = self.q_proj(sequence)
        kv_seq_len = seq_len
        K_state = self.k_proj(sequence)
        V_state = self.v_proj(sequence)

        #[batch_size, self.num_head, seq_len, self.d_head]
        Q_state = Q_state.view(batch_size, seq_len, self.num_head, self.d_head).transpose(1,2) 
            
        # in cross-attention, key/value sequence length might be different from query sequence length
        K_state = K_state.view(batch_size, kv_seq_len, self.num_head, self.d_head).transpose(1,2)
        V_state = V_state.view(batch_size, kv_seq_len, self.num_head, self.d_head).transpose(1,2)

        # Scale Q by 1/sqrt(d_k)
        Q_state = Q_state * self.scaler
    
    
        # Compute attention matrix: QK^T
        self.att_matrix = torch.matmul(Q_state, K_state.transpose(-1,-2)) 

    
        # apply attention mask to attention matrix
        if att_mask is not None and not isinstance(att_mask, torch.Tensor):
            raise TypeError("att_mask must be a torch.Tensor")

        if att_mask is not None:
            self.att_matrix = self.att_matrix + att_mask
            
        # add diffusion bias to logits
        if (self.diffusion_bias is not None):
            # diffusion_bias is (1, 1, N, N) --> broadcast to (B, H, seq, seq)
            D = self.diffusion_bias[..., :seq_len, :seq_len]
            self.att_matrix = self.att_matrix + self.diffusion_scale * D
        
        # apply softmax to the last dimension to get the attention score: softmax(QK^T)
        att_score = F.softmax(self.att_matrix, dim = -1)
    
        # apply drop out to attention score
        att_score = self.dropout(att_score)
    
        # get final output: softmax(QK^T)V
        att_output = torch.matmul(att_score, V_state)
    
        # concatinate all attention heads
        att_output = att_output.transpose(1, 2)
        att_output = att_output.contiguous().view(batch_size, seq_len, self.num_head*self.d_head) 
    
        # final linear transformation to the concatenated output
        att_output = self.output_proj(att_output)

        #assert att_output.size() == (batch_size, seq_len, self.d_model), \
        #f"Final output shape {att_output.size()} incorrect"

        return att_output


class FFN(nn.Module):
    """
    Position-wise Feed-Forward Networks
    This consists of two linear transformations with a ReLU activation in between.
    
    FFN(x) = max(0, xW1 + b1 )W2 + b2
    d_model: embedding dimension (e.g., 512)
    d_router: feed-forward dimension (e.g., 2048)
    num_experts: number of experts present in MoE 
    
    """
    def __init__(self, d_model, d_router, num_experts):
        super().__init__()
        self.d_model=d_model
        self.d_router= d_router
        
        # Linear transformation y = xW+b
        self.fc1 = nn.Linear(self.d_model, self.d_router, bias = True)
        self.fc2 = nn.Linear(self.d_router, num_experts, bias = True)
        
        # for potential speed up
        # Pre-normalize the weights (can help with training stability)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)


    def forward(self, input):
        # check input and first FF layer dimension matching
        batch_size, seq_length, d_input = input.size()
        #assert self.d_model == d_input, "d_model must be the same dimension as the input"

        # First linear transformation followed by LeakyReLU
        f1 = F.leaky_relu(self.fc1(input))

        # leakyReLU(xW_1 + b_1)W_2 + b_2 
        f2 =  self.fc2(f1)

        return f2


class TransformerEncoderGMoE(nn.Module):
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

        
    def forward(self, embed_input, edge_index, weights, padding_mask=None, return_moe_aux=False, **kwargs):       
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

        # Top-1 expert (still hard in forward)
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
        f = F.one_hot(expert_id, num_classes=E).float().mean(dim=0)
        
        # mean probability mass per expert
        p = router_probs.mean(dim=0)
        
        # Switch load balancing loss
        lb_loss = (E * (p * f).sum())
        
        # Final loss computation
        z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean()
        moe_aux_loss = lb_loss * self.router_entropy_weight + z_loss * self.router_z_loss_weight


        if return_moe_aux:
            return final_out, moe_aux_loss, expert_id
        
        return final_out