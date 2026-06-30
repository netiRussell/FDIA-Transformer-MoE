import torch
import torch.nn as nn
import torch.nn.functional as F
import pandapower as pp
from torch_geometric.nn import GATv2Conv
from .TGAT import TGAT_layer


class CrossModalTransformer(torch.nn.Module):
    def __init__(self, in_channels, residual_channels, out_channels, cross_trans_num_heads, dropout):
        super().__init__()

        # Linear projections for Q, K, and V 
        self.q_proj = nn.Linear(residual_channels, out_channels)
        self.k_proj = nn.Linear(in_channels, out_channels) 
        self.v_proj = nn.Linear(in_channels, out_channels)

        # Layer normalization
        self.layerNorm = nn.LayerNorm(in_channels)
        self.layerNormResidual = nn.LayerNorm(residual_channels)

        # Local values 
        self.cross_trans_num_heads = cross_trans_num_heads
        self.dropout = dropout
        if (out_channels % cross_trans_num_heads == 0):
            self.head_dim = out_channels // cross_trans_num_heads
        else :
            raise RuntimeError("T-PITGAT requires hidden_channels to be divisible by cross_trans_num_heads without remainder")

    def forward(self, target, source):
        """
            residual_features - target 
            x_tilde - source
        """
        # Layer normalization
        target = self.layerNormResidual(target)
        source = self.layerNorm(source)

        # Get Q, K, V
        q_alpha = self.q_proj(target)
        k_beta = self.k_proj(source)
        v_beta = self.v_proj(source)

        # Split Q, K, and V into heads
        # [B, num_nodes, hidden] -> [B, cross_trans_num_heads, num_nodes, head_dim]
        B, num_nodes, hidden_channels = source.shape
        q_alpha_prime = q_alpha.clone()
        q_alpha = q_alpha.view(B, num_nodes, self.cross_trans_num_heads, self.head_dim).transpose(1, 2)
        k_beta = k_beta.view(B, num_nodes, self.cross_trans_num_heads, self.head_dim).transpose(1, 2)
        v_beta = v_beta.view(B, num_nodes, self.cross_trans_num_heads, self.head_dim).transpose(1, 2)

        # Multi-head attention
        out = F.scaled_dot_product_attention(
            q_alpha,
            k_beta,
            v_beta,
            dropout_p = self.dropout,
            is_causal = False,
        )

        # Merge heads to get the original shape: [B, num_nodes, hidden]
        out = out.transpose(1, 2).contiguous().view( B, num_nodes, hidden_channels )

        # Residual connection
        out = out + q_alpha_prime 

        # Final layer normalization
        out = self.layerNorm(out)

        return out

class T_PITGAT(torch.nn.Module):

    def __init__(self,
                in_channels,
                num_TGAT_layers,
                batch_size: int,
                hidden_channels: int,
                tgat_num_heads: int = 1,
                cross_trans_num_heads: int = 1,
                concat: bool = True,
                dropout: float = 0.,
                share_weights: bool = False,
                num_nodes=300,
                **kwargs
                ):
        super().__init__()

        # Model-specific attributes
        self.physics_based = True # to be utilized by the training to form the physical loss
        self.num_nodes = num_nodes # to be modified when the model is transfered to a different testcase
        self.register_buffer("Ybus_G", torch.empty(0), persistent=False)
        self.register_buffer("Ybus_B", torch.empty(0), persistent=False)
        self.register_buffer("slack_distances", torch.empty(0), persistent=False)
        self.register_buffer("slack_bus_id", torch.tensor(-1, dtype=torch.long), persistent=False)
        self.register_buffer("sn_mva", torch.tensor(0.0, dtype=torch.float32), persistent=False)

        # Statistics attributes for the residual representations computation
        self.eps = 1e-6
        self.measurement_sigma_n = 0.01
        self.measurement_sigma_floor = 1e-3
        self.huber_c = 1.5

        # Construct a positional encoder,
        # that is, the positional information about each bus
        # in our implementation, it is the distance to the reference bus
        # AND compute fixed data like Y-bus to be utilized later to compute P,Q
        # [NOTE] -  this model can be transferred to different testcases 
        #           after the training as long as the net-specific data 
        #           is recomputed before the application.
        self.compute_net_specific_data(num_nodes)

        # Set of TGATs (in_channels + 1 to account for the distance concatenated to the initial data)
        self.TGATs = nn.ModuleList([TGAT_layer(in_channels+1, batch_size, hidden_channels, 
                                    tgat_num_heads, concat, dropout, share_weights, use_edge_weights=True)] +
                                    [TGAT_layer(hidden_channels, batch_size, hidden_channels, 
                                    tgat_num_heads, concat, dropout, share_weights, use_edge_weights=True) for _ in range(num_TGAT_layers-1)] )
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # FFN processor
        self.FFN_processor = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels*2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels*2, hidden_channels) # further processes the topology-aware embeddings 
        )

        # FFN State estimator
        self.FFN_se = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, 2) # estimates V and Theta per bus
        )

        # Multi-head Cross-modal Transformer
        residual_channels = 4
        self.crossmodal_trans = CrossModalTransformer(hidden_channels, residual_channels, hidden_channels, cross_trans_num_heads, dropout)

        # Final classifier 
        self.FFN_classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, 1)
        )

    def forward(self, x, edge_index, weights, **kwargs):
        # PE
            # Reshape into (batch_size, num_nodes, number of timestamps, in_channels)
        x = x.reshape(-1, self.num_nodes, *x.shape[1:])
        B, N, T, _ = x.shape

            # Save the latest timestamp of the observed P and Q
        pq_observed = x[:, :, -1, :].clone()
            # Expand the tensor with the distances to match the data 
        slack_distances = self.slack_distances.to(device=x.device, dtype=x.dtype)
        slack_distances = slack_distances.expand(B, N, T, 1)

            # Assign each bus the corresponding distance to the reference node across timestamps
        x = torch.cat([x, slack_distances], dim=-1)

            # Reshape back to (batch_size*num_nodes, number of timestamps, in_channels)
        x = x.reshape(B*N, T, -1)

        # TGAT
        for TGATlayer in self.TGATs:
            x = TGATlayer(x, edge_index, weights) 
            x = self.dropout(x)
        x = x[:, -1, :]
        x_tgat = x.reshape(B, N, x.size(-1))

        # Deeper processing FFN
        x_tilde = self.FFN_processor(x_tgat)
        
        # State Estimation FFN
        x_hat = self.FFN_se(x_tgat) # [batch_size, num_nodes, hidden_channels]
        # Extract P and Q from the estimated V and Theta using the phasor-based apparent power formula
        pq_hat = self.compute_pq(x_hat)
        # Compute multiple representations of the residuals to be analyzed by a non-linear ML classifier
        residual_features = self.build_residual_features_adjusted(pq_hat, pq_observed) # [batch_size, num_nodes, 4]

        # Crossmodal attention
        classification_features = self.crossmodal_trans(residual_features, x_tilde)

        # Get the bus-level attack status using FFN
        logits_nodes = self.FFN_classifier(classification_features).squeeze(-1)

        # Get the network attack status
        logits_graph = logits_nodes.max(dim=1).values
        
        # Training return (Include P and Q in MW and MVAr)
        if self.training:
            pq_hat = pq_hat*self.sn_mva
            return logits_nodes, logits_graph, pq_hat.squeeze(-1)

        # Inference return
        return logits_nodes, logits_graph
    
    def compute_net_specific_data(self, num_nodes):
        # Save the current num_nodes (transferability)
        self.num_nodes = num_nodes

        # Determine the current test case
        if( num_nodes == 14 ):
            net = pp.networks.case14()
        elif( num_nodes == 118 ):
            net = pp.networks.case118()
        elif( num_nodes == 300 ):
            net = pp.networks.case300()
        else:
            raise RuntimeError("The provided number of nodes doesn't correspond to any pre-built test case. Source: ?/model/T_PITGAT.py")
        
        # Compute the admittance(Y) bus
        pp.runpp(
            net,
            algorithm="nr",
            calculate_voltage_angles=True,
            init="auto",
            tolerance_mva=1e-8
        )
        Ybus = net["_ppc"]["internal"]["Ybus"].toarray()

        # Save the net-specific data into the pre-defined buffers
        device = self.Ybus_G.device
        self.Ybus_G = torch.tensor(Ybus.real, dtype=torch.float32, device=device)
        self.Ybus_B = torch.tensor(Ybus.imag, dtype=torch.float32, device=device)
        self.slack_bus_id = torch.tensor(net.ext_grid.loc[0, "bus"], dtype=torch.long, device=device)
        self.sn_mva = torch.tensor(net.sn_mva, dtype=torch.float32, device=device)

        # Compute and reshape the distances to the slack bus from every node as a tensor
        slack_distances = pp.topology.calc_distance_to_bus(net, self.slack_bus_id.item()).sort_index().values
        self.slack_distances = torch.tensor(slack_distances, dtype=torch.float32, device=device).view(1, num_nodes, 1, 1)
    
    def compute_pq(self, state):
        # Get V and Theta
        vm = state[:, :, 0]
        theta = state[:, :, 1]

        # Align angles to the reference
        # Slack bus angle becomes 0
        slack_bus_id = int(self.slack_bus_id.item())
        theta = theta - theta[:, slack_bus_id:slack_bus_id + 1]

        # Convert from polar to rectangular form 
        Vr = vm * torch.cos(theta)
        Vi = vm * torch.sin(theta)

        # Get the real and imaginary current from I = Ybus V
        # torch.einsum is the batched version of A @ B
        G = self.Ybus_G
        B = self.Ybus_B
        Ir = torch.einsum("ij,bj->bi", G, Vr) - torch.einsum("ij,bj->bi", B, Vi)
        Ii = torch.einsum("ij,bj->bi", B, Vr) + torch.einsum("ij,bj->bi", G, Vi)

        # Get P in Q from the apparent power S_inj = V * conj(I)
        P_inj = Vr * Ir + Vi * Ii
        Q_inj = Vi * Ir - Vr * Ii

        # Negative sign converts injection convention to pandapower consumer convention.
        p = -P_inj
        q = -Q_inj

        return torch.stack([p, q], dim=-1)

    def build_residual_features_old(self, pq_hat, pq_observed):
        # Same sigma_n used when creating pandapower measurements
        sigma_n = self.measurement_sigma_n
        sigma_floor = self.measurement_sigma_floor

        # Huber clipping threshold
        huber_c = self.huber_c

        # Raw residual in p.u.
        r = pq_hat - pq_observed

        # Approximate the relative-noise
        sigma = sigma_n * torch.abs(pq_observed)
        sigma = torch.clamp(sigma, min=sigma_floor)

        # Normalized residuals - classical normalized residuals in SE bad-data analysis
        z = r / (sigma + self.eps)

        # Huberized / winsorized normalized residuals 
        # Use: limit extreme influence of large residuals
        z_huber = torch.clamp(z, min=-huber_c, max=huber_c)

        # Huber residual energy per bus
        huber_energy = torch.sqrt(
            torch.sum(z_huber ** 2, dim=-1, keepdim=True) + self.eps
        )  # [B, N, 1]

        # Robust contrast across buses.
        bus_center = huber_energy.median(dim=1, keepdim=True).values

        bus_mad = torch.abs(huber_energy - bus_center).median(
            dim=1,
            keepdim=True
        ).values

        bus_contrast = (
            huber_energy - bus_center
        ) / (1.4826 * bus_mad + sigma_floor)

        bus_contrast = torch.clamp(bus_contrast, min=-5.0, max=10.0)

        features = torch.cat(
            [
                pq_hat,        # 2: The predicted P and Q
                pq_observed,   # 2: The p and q from the input
                z_huber,       # 2: Signed normalized Huber residuals
                huber_energy,  # 1: Bounded residual energy
                bus_contrast,  # 1: Robust network-relative abnormality
            ],
            dim=-1
        )

        return features
    
    def build_residual_features_adjusted(self, pq_hat, pq_observed):
        # Same sigma_n used when creating pandapower measurements
        sigma_n = self.measurement_sigma_n
        sigma_floor = self.measurement_sigma_floor

        # Huber clipping threshold
        huber_c = self.huber_c

        # Raw residual in p.u.
        r = pq_hat - pq_observed

        # Approximate the relative-noise
        sigma = sigma_n * torch.abs(pq_observed)
        sigma = torch.clamp(sigma, min=sigma_floor)

        # Normalized residuals - classical normalized residuals in SE bad-data analysis
        z = r / (sigma + self.eps)

        # Huberized / winsorized normalized residuals 
        # Use: limit extreme influence of large residuals
        z_huber = torch.clamp(z, min=-huber_c, max=huber_c)

        # Huber residual energy per bus
        huber_energy = torch.sqrt(
            torch.sum(z_huber ** 2, dim=-1, keepdim=True) + self.eps
        )  # [B, N, 1]

        # Robust contrast across buses.
        bus_center = huber_energy.median(dim=1, keepdim=True).values

        bus_mad = torch.abs(huber_energy - bus_center).median(
            dim=1,
            keepdim=True
        ).values

        bus_contrast = (
            huber_energy - bus_center
        ) / (1.4826 * bus_mad + sigma_floor)

        bus_contrast = torch.clamp(bus_contrast, min=-5.0, max=10.0)

        features = torch.cat(
            [
                z_huber,       # 2: Signed normalized Huber residuals
                huber_energy,  # 1: Bounded residual energy
                bus_contrast,  # 1: Robust network-relative abnormality
            ],
            dim=-1
        )

        return features 