import torch
import torch.nn as nn
from torch_geometric.nn import ARMAConv, ChebConv
from .encoder_only_transformer_components import compute_rw_diffusion_bias_from_nx, ProjectionWithLapPE, ProjectionWithLapPETemporal
from .encoder_only_transformer_hard import TransformerEncoderGMoEHard
from .encoder_only_transformer_soft import TransformerEncoderGMoESoft
from .encoder_only_transformer_singleOperator import TransformerEncoderSingleOperator
from .LSTM_scratch import LSTM_scratch
from .LSTM_expert import LSTM_expert
from .BiLSTM_expert import BiLSTM_expert

class CGCN(nn.Module):
    """
      Chebushev GCN model from "Cyberattack_Detection_in_Large-Scale_Smart_Grids_using_Chebyshev_Graph_Convolutional_Networks"
    """
    def __init__(self, num_CGCN_layers, d_model, hidden_channels, 
                 Ks, dropout=0.1, leakyRelu_rate=0.1 ):
        super(CGCN, self).__init__()
        # Temporal operator flag
        self.is_temporal_expert = False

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

    def forward(self, x, edge_index, weights, batch, moe_score): 
        # Dynamically go over each ChebConv with layerNorm added after every 2nd chebConv
        for idx, chebConv in enumerate(self.chebConvs):
            x = chebConv(x, edge_index, weights)
            
            if (idx+1) % 2 == 0:
                x = self.layerNorms[idx//2](x) # every 2nd iteration has this layer
            
            x = self.leakyRelu(x)
            x = self.dropouts[idx](x)
            
            # To be used for debugging only
            #if not torch.isfinite(x).all():
            #    raise ValueError(f"Layer#{idx} output NaNs/Infs")

        return x

class GNNArma(nn.Module):
    """
    GNN encoder using ARMA filters.
    """
    def __init__(self, num_ARMA_layers, hidden_channels, d_model_channels, 
                 num_stacks=3, num_layers=2, dropout=0.3, leakyRelu_rate=0.1):
        super(GNNArma, self).__init__()
        # Temporal operator flag
        self.is_temporal_expert = False
        
        # ARMA convolutional graph layers (Dynamic definition)
        self.ARMAconvs = nn.ModuleList()
        for index in range(num_ARMA_layers):
            in_channels = d_model_channels if index == 0 else hidden_channels
            out_channels = d_model_channels if index == num_ARMA_layers-1 else hidden_channels
            self.ARMAconvs.append( ARMAConv(in_channels, out_channels,
                                  num_stacks=num_stacks, num_layers=num_layers) )
        
        # Layer Normalizations
        self.layerNorms = nn.ModuleList()
        for index in range(num_ARMA_layers // 2):
            u = d_model_channels if (index+1)*2 == num_ARMA_layers else hidden_channels
            self.layerNorms.append( nn.LayerNorm(u) )
        
        # Dropouts
        self.dropouts = nn.ModuleList()
        for index in range(num_ARMA_layers):
            self.dropouts.append( nn.Dropout(dropout) )
        
        # Activation functions
        self.leakyRelu = nn.LeakyReLU(leakyRelu_rate)

    def forward(self, x, edge_index, weights, batch, moe_score):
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
            
        return x


# Experts class that holds candidate models
class Experts(nn.Module):
    def __init__(self, experts: list[nn.Module]):
        super().__init__()
        self.experts = nn.ModuleList(experts)

    def forward(self, x, x_temporal, edge_index, weights, expert_idx: int, moe_score):
        # expert_idx can be int or a 0-dim tensor
        if torch.is_tensor(expert_idx):
            expert_idx = int(expert_idx.item())
        
        # Check if this expert has a temporal operator
        if self.experts[expert_idx].is_temporal_expert:
            return self.experts[expert_idx](x_temporal, edge_index, weights, None, moe_score=moe_score)
        else:
            return self.experts[expert_idx](x, edge_index, weights, None, moe_score=moe_score)


# Final model: Ecnoder-only Transformer that utilizes Graph&sparse Mixture of Experts
class EOTGMoE(nn.Module):
    def __init__(self, MoE_type, model_type, G, in_channels, d_model, d_router, hidden_channels, num_head, dropout=0.1, 
                 bias=True, num_nodes=118, numEOTGMoE_layers=1, leakyRelu_rate=0.1, 
                 CGCN_config=None, ARMAConv_config=None, LSTM_config=None, pretrained_MoE_config={"apply": False}, 
                 seq_length=3, router_entropy_weight=0.0, router_z_loss_weight=0.0, router_temperature=1.0):
        super().__init__()
        
        ## Properties
        self.numEOTGMoE_layers = numEOTGMoE_layers
        self.num_nodes = num_nodes
        self.has_temporal_expert = False
        self.seq_length = seq_length

        ## Precompute diffusion bias once
        diffusion_bias = compute_rw_diffusion_bias_from_nx( G, num_nodes=num_nodes )
        
        if sum([
            pretrained_MoE_config["pretrainARMA"],
            pretrained_MoE_config["pretrainCGCN"],
            pretrained_MoE_config["pretrainLSTM"],
            pretrained_MoE_config["applyARMA_CGCN"],
            pretrained_MoE_config["applyARMA_LSTM"],
        ]) > 1:
            raise RuntimeError("Only one pretraining/apply mode can be active at a time.")

        ## Define experts
        self.pretraining_flag = False
        if(pretrained_MoE_config["pretrainARMA"] == True):
            self.pretraining_flag = True
            print("Pre-training ARMA")

            # Model
            expert = GNNArma(ARMAConv_config["num_ARMA_layers"], hidden_channels, 
                            d_model, ARMAConv_config["num_stacks"], ARMAConv_config["num_layers"], 
                            dropout, leakyRelu_rate)

        elif(pretrained_MoE_config["pretrainCGCN"] == True):
            self.pretraining_flag = True
            print("Pre-training CGCN")

            # Model
            expert = CGCN(CGCN_config["num_CGCN_layers"], d_model, hidden_channels, 
                           CGCN_config["Ks"], dropout, leakyRelu_rate)

        elif(pretrained_MoE_config["pretrainLSTM"] == True):
            self.pretraining_flag = True
            self.has_temporal_expert = True 
            print("Pre-training LSTM")

            # Model
            expert = None
            raise RuntimeError("LSTM pre-training logic is to be implemented...")

        elif(pretrained_MoE_config["applyARMA_CGCN"] == True):
            # [WARNING] - The pre-trained models must have the same dimensions for every parameter as
            # the experts used in EOTGMoE
            print("Using pre-trained ARMA&CGCN experts")
            
            # CGCN
            expert1 = CGCN(CGCN_config["num_CGCN_layers"], d_model, hidden_channels, 
                           CGCN_config["Ks"], dropout, leakyRelu_rate)
            checkpoint = torch.load(f"./saved_grads/{pretrained_MoE_config['CGCN_checkpoint_name']}.tar", weights_only=False)
            missing_params, _ = expert1.load_state_dict(checkpoint["expert_state_dict"], strict=True)
            if( missing_params ):
                print("Missing parameters: ", missing_params)
                raise RuntimeError("Missing parameters in the provided CGCN pre-trained set of weights")
            
            # ARMAConv
            expert2 = GNNArma(ARMAConv_config["num_ARMA_layers"], hidden_channels, 
                              d_model, ARMAConv_config["num_stacks"], ARMAConv_config["num_layers"], 
                              dropout, leakyRelu_rate)
            checkpoint = torch.load(f"./saved_grads/{pretrained_MoE_config['ARMAConv_checkpoint_name']}.tar", weights_only=False)
            missing_params, _ = expert2.load_state_dict(checkpoint["expert_state_dict"], strict=True)
            if( missing_params ):
                print("Missing parameters: ", missing_params)
                raise RuntimeError("Missing parameters in the provided ARMAConv pre-trained set of weights")

        elif(pretrained_MoE_config["applyARMA_LSTM"] == True):
            # [WARNING] - The pre-trained models must have the same dimensions for every parameter as
            # the experts used in EOTGMoE
            print("Using pre-trained ARMA&LSTM experts")
            self.has_temporal_expert = True 
            
            # LSTM
            raise RuntimeError("LSTM is to be implemented...")

            # ARMAConv
            expert2 = GNNArma(ARMAConv_config["num_ARMA_layers"], hidden_channels, 
                              d_model, ARMAConv_config["num_stacks"], ARMAConv_config["num_layers"], 
                              dropout, leakyRelu_rate)
            checkpoint = torch.load(f"./saved_grads/{pretrained_MoE_config['ARMAConv_checkpoint_name']}.tar", weights_only=False)
            missing_params, _ = expert2.load_state_dict(checkpoint["expert_state_dict"], strict=True)
            if( missing_params ):
                print("Missing parameters: ", missing_params)
                raise RuntimeError("Missing parameters in the provided ARMAConv pre-trained set of weights")

        else:
            if( model_type == 0):
                print("ARMA and CGCN experts are chosen")

                # CGCN
                assert CGCN_config is not None, "Provide the CGCN config"
                expert1 = CGCN(CGCN_config["num_CGCN_layers"], d_model, hidden_channels, 
                            CGCN_config["Ks"], dropout, leakyRelu_rate)
                # ARMAConv
                assert ARMAConv_config is not None, "Provide the ARMAConv config"
                expert2 = GNNArma(ARMAConv_config["num_ARMA_layers"], hidden_channels, 
                                d_model, ARMAConv_config["num_stacks"], ARMAConv_config["num_layers"], 
                                dropout, leakyRelu_rate)
            elif( model_type == 1 ):
                print("ARMA and regular LSTM experts are chosen")
                self.has_temporal_expert = True 

                # Regular LSTM
                assert LSTM_config is not None, "Provide the LSTM config"
                expert1 = LSTM_scratch(d_model, LSTM_config["num_LSTM_layers"], hidden_channels,
                                       d_model, dropout, num_nodes, seq_length) 

                # ARMAConv
                assert ARMAConv_config is not None, "Provide the ARMAConv config"
                expert2 = GNNArma(ARMAConv_config["num_ARMA_layers"], hidden_channels, 
                                d_model, ARMAConv_config["num_stacks"], ARMAConv_config["num_layers"], 
                                dropout, leakyRelu_rate)
            elif( model_type == 2 ):
                print("ARMA and the proposed LSTM experts are chosen")
                self.has_temporal_expert = True 

                # proposed LSTM(affected by the MoE)
                assert LSTM_config is not None, "Provide the LSTM config"
                expert1 = LSTM_expert(d_model, LSTM_config["num_LSTM_layers"], hidden_channels,
                                      d_model, dropout, num_nodes, seq_length) 

                # ARMAConv
                assert ARMAConv_config is not None, "Provide the ARMAConv config"
                expert2 = GNNArma(ARMAConv_config["num_ARMA_layers"], hidden_channels, 
                                d_model, ARMAConv_config["num_stacks"], ARMAConv_config["num_layers"], 
                                dropout, leakyRelu_rate)
            elif( model_type == 3 ):
                print("ARMA and BiLSTM experts are chosen")
                self.has_temporal_expert = True 

                # proposed LSTM(affected by the MoE)
                assert LSTM_config is not None, "Provide the LSTM config"
                expert1 = BiLSTM_expert(d_model, LSTM_config["num_LSTM_layers"], hidden_channels,
                                        d_model, dropout, num_nodes, seq_length) 

                # ARMAConv
                assert ARMAConv_config is not None, "Provide the ARMAConv config"
                expert2 = GNNArma(ARMAConv_config["num_ARMA_layers"], hidden_channels, 
                                d_model, ARMAConv_config["num_stacks"], ARMAConv_config["num_layers"], 
                                dropout, leakyRelu_rate)
            else:
                raise RuntimeError("Incorrect EOTGMoE type is provided")
        
        ## The main model (Dynamic definition) 
        if(self.pretraining_flag):
            # Single operator for pre-training
            self.layers = nn.ModuleList([TransformerEncoderSingleOperator(
                d_model=d_model,
                d_router=d_router,
                num_head=num_head,
                dropout=dropout,
                expert=expert,
                diffusion_bias=diffusion_bias,
                router_entropy_weight=router_entropy_weight,
                router_z_loss_weight=router_z_loss_weight,
                router_temperature=router_temperature
            )])
        else:
            # Hard of Soft MoE routing
            self.list_of_experts = Experts([expert1, expert2])

            self.layers = nn.ModuleList([
                TransformerEncoderGMoEHard(
                    d_model=d_model,
                    d_router=d_router,
                    num_head=num_head,
                    dropout=dropout,
                    list_of_experts=self.list_of_experts,
                    diffusion_bias=diffusion_bias,
                    router_entropy_weight=router_entropy_weight,
                    router_z_loss_weight=router_z_loss_weight,
                    router_temperature=router_temperature
                ) for _ in range(self.numEOTGMoE_layers)
            ]) if MoE_type == "hard" else nn.ModuleList([
                TransformerEncoderGMoESoft(
                    d_model=d_model,
                    d_router=d_router,
                    num_head=num_head,
                    dropout=dropout,
                    list_of_experts=self.list_of_experts,
                    diffusion_bias=diffusion_bias,
                    router_entropy_weight=router_entropy_weight,
                    router_z_loss_weight=router_z_loss_weight,
                    router_temperature=router_temperature
                ) for _ in range(self.numEOTGMoE_layers)
            ])

        ## Topological embeddings for the input
        if( self.has_temporal_expert ):
            self.LapPE = ProjectionWithLapPETemporal( in_channels, d_model, dropout=dropout, 
                                                    num_nodes=num_nodes, G=G, seq_length=self.seq_length)
        else:
            self.LapPE = ProjectionWithLapPE( in_channels, d_model, dropout=dropout, 
                                            num_nodes=num_nodes, G=G) 
     
        ## Classifier
        self.classifier = nn.Linear(d_model, 1)
        
        ## Final layer normalization
        self.final_ln = nn.LayerNorm(d_model)

    
    def forward(self, x, edge_index, weights, **kwargs):
        """
        output of attentions is passed to FFN to make a router decision and as a resid connection along with 
        weighted adjacency matrix to the chosen expert as the initial values
        """
        # To be used for debugging only
        #if torch.isnan(x).any() or torch.isnan(weights).any():
        #    raise RuntimeError("Found NaN in inputs")

        # Get the batch size
        current_batchSize = x.shape[0] // self.num_nodes
        
        # Ensure flat node tensor matches B*N
        #assert x.size(0) == current_batchSize * self.num_nodes, \
            #f"x has {x.size(0)} nodes, expected {current_batchSize*self.num_nodes}"
        
        # Reshape to (B, N, F) or (B, N, S, F) when a sequence is loaded in
        if(self.has_temporal_expert):
            x = x.view(current_batchSize, self.num_nodes, self.seq_length, -1).contiguous()
        else:
            x = x.view(current_batchSize, self.num_nodes, -1).contiguous()
        
        # Get topology-aware positional encoding
        x = self.LapPE(x)

        # Save temporal data, if it exists, for the future use by the temporal experts
        if(self.has_temporal_expert):
            x_temporal = x
            x = x[:, :, -1, :]
        else:
            x_temporal = None
        
        # Collect MoE stats only during training
        if self.training and not self.pretraining_flag:
            self.moe_aux_loss = torch.zeros((), device=x.device, dtype=torch.float32)
            self.moe_expert_counts = torch.zeros(
                len(self.list_of_experts.experts), device=x.device, dtype=torch.long
            )
        else:
            self.moe_aux_loss = None
            self.moe_expert_counts = None

        # Pass through EOTGMoE layers
        for idx, layer in enumerate(self.layers):
            # Collect MoE stats only during training
            if self.training and not self.pretraining_flag:
                x, aux, expert_id = layer(x, x_temporal, edge_index, weights, padding_mask=None, return_moe_aux=True)
                self.moe_aux_loss = self.moe_aux_loss + aux
                ones = torch.ones_like(expert_id, dtype=self.moe_expert_counts.dtype)
                self.moe_expert_counts.scatter_add_(0, expert_id, ones)
            else:
                x = layer(x, x_temporal, edge_index, weights, padding_mask=None, return_moe_aux=False)
    
        # Classification logits per node (Localizing an attack)
        logits_nodes = self.classifier(x)
    
        # Squeeze => [B, N]
        logits_nodes = logits_nodes.squeeze(-1)
    
        # Classification logits per graph (Identifying an attack)
        logits_graph = logits_nodes.max(dim=1).values
    
        return logits_nodes, logits_graph