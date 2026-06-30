import torch
import torch.nn as nn
import torch.optim as optim
import logging
import math
import traceback

import pandapower.topology as pptop
import pandapower.networks as pn

from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR

import optuna
from optuna.trial import TrialState
from optuna.samplers import TPESampler
from copy import deepcopy
import sys

from dataset_generators.functions import (
    selectDevice,
    get_dataset_loader,
    save_checkpoint,
    define_modelCGCN,
    define_modelARMA,
    define_modelACEOT,
    define_modelCNN,
    define_modelMLP,
    define_modelLSTM,
    define_modelEOTGMoE,
    define_modelGATv2,
    define_modelGCN,
    define_modelTGAT,
    define_modelT_PITGAT,
    train_epoch,
    validate,
    seed_everything,
)

from config import config
base_config = deepcopy(config)

if __name__ == '__main__':
    
    # - Exclude randomness -
    seed_everything(123)
    
    # - Prepare the dataset -
    train_loader, valid_loader = get_dataset_loader(base_config, test=False)
    
    # - Select device -
    device = selectDevice()
    
    # - Scaler and Autocast -
    use_amp = (device.type == 'cuda')
    
    n_lrWarmup_steps = 0
    weight_decay = 0
    if( base_config["model_selected"] == 0 ):
        print("CGCN selected for the training")
        n_lrWarmup_steps = base_config["cgcn_specific"]["n_lrWarmup_steps"]
        weight_decay = base_config["cgcn_specific"]["weight_decay"]
        base_config["study_name"] = "CGCN"
        base_config["init_params"] = {}
        
    elif( base_config["model_selected"] == 1 ):
        print("ARMA selected for the training")
        n_lrWarmup_steps = base_config["arma_specific"]["n_lrWarmup_steps"]
        weight_decay = base_config["arma_specific"]["weight_decay"]
        base_config["study_name"] = "ARMA"
        base_config["init_params"] = {}
        
    elif( base_config["model_selected"] == 2 ):
        print("ARMA-Transformer selected for the training")
        
        n_lrWarmup_steps = base_config["transformer_specific"]["n_lrWarmup_steps"]
        weight_decay = base_config["transformer_specific"]["weight_decay"]
        base_config["study_name"] = "ARMA-Transformer"
        base_config["init_params"] = {}
        
    elif( base_config["model_selected"] == 3 ):
        print("CNN selected for the training")
        n_lrWarmup_steps = base_config["cnn_specific"]["n_lrWarmup_steps"]
        weight_decay = base_config["cnn_specific"]["weight_decay"]
        base_config["study_name"] = "CNN"
        base_config["init_params"] = {}
    
    elif( base_config["model_selected"] == 4 ):
        print("MLP selected for the training")
        n_lrWarmup_steps = base_config["mlp_specific"]["n_lrWarmup_steps"]
        weight_decay = base_config["mlp_specific"]["weight_decay"]
        base_config["study_name"] = "MLP"
        base_config["init_params"] = {}
        
    elif( base_config["model_selected"] == 5 ):
        print("LSTM selected for the training")
        n_lrWarmup_steps = base_config["lstm_specific"]["n_lrWarmup_steps"]
        weight_decay = base_config["lstm_specific"]["weight_decay"]
        base_config["study_name"] = "LSTM"
        base_config["init_params"] = {}
    
    elif( base_config["model_selected"] == 6 ):
        print("EOTGMoE selected for the training")
        
        if base_config["num_nodes"] == 14:
            net = pn.case14()
        elif base_config["num_nodes"] == 118:
            net = pn.case118()
        elif base_config["num_nodes"] == 300:
            net = pn.case300()
        else:
            raise IndexError("Incorrect base_config['num_nodes'] provided")
    
        base_config["eotgmoe_specific"]["G"] = pptop.create_nxgraph(net, respect_switches=False, include_impedances=False)
        n_lrWarmup_steps = base_config["eotgmoe_specific"]["n_lrWarmup_steps"]

        if(base_config["eotgmoe_specific"]["MoE_type"] == "hard"):
            print("MoE type: hard")
        elif(base_config["eotgmoe_specific"]["MoE_type"] == "soft"): 
            print("MoE type: soft")
        else:
            raise RuntimeError("Incorrect type of MoE is provided")
                
        # Configuration specific information
        weight_decay = base_config["eotgmoe_specific"]["weight_decay"]
        base_config["study_name"] = "EOTGMoE"

        if(base_config["eotgmoe_specific"]["model_type"] == 0):
            base_config["study_name"] += "_ARMAandCGCN"
            base_config["init_params"] = {}
        elif(base_config["eotgmoe_specific"]["model_type"] == 1):
            base_config["study_name"] += "_ARMAandRegLSTM"
            base_config["init_params"] = {}
        elif(base_config["eotgmoe_specific"]["model_type"] == 2):
            base_config["study_name"] += "_ARMAandProposedLSTM"
            base_config["init_params"] = {}
        elif(base_config["eotgmoe_specific"]["model_type"] == 3):
            base_config["study_name"] += "_ARMAandBiLSTM"
            base_config["init_params"] = {}
        elif(base_config["eotgmoe_specific"]["model_type"] == 4):
            base_config["study_name"] += "_ARMAandProp2LSTM"
            base_config["init_params"] = {}
    
    elif( base_config["model_selected"] == 7 ):
        print("GATv2 selected for the training")
        n_lrWarmup_steps = base_config["gatv2_specific"]["n_lrWarmup_steps"]
        weight_decay = base_config["gatv2_specific"]["weight_decay"]
        base_config["study_name"] = "GATv2"
        base_config["init_params"] = {}

    elif( base_config["model_selected"] == 8 ):
        print("GCN selected for the training")
        n_lrWarmup_steps = base_config["gcn_specific"]["n_lrWarmup_steps"]
        weight_decay = base_config["gcn_specific"]["weight_decay"]
        base_config["study_name"] = "GCN"
        base_config["init_params"] = {}
    
    elif( base_config["model_selected"] == 9 ):
        print("TGAT selected for the training")
        n_lrWarmup_steps = base_config["tgat_specific"]["n_lrWarmup_steps"]
        weight_decay = base_config["tgat_specific"]["weight_decay"]
        base_config["study_name"] = "TGAT"
        base_config["init_params"] = {}

    elif( base_config["model_selected"] == 10 ):
        print("T-PITGAT selected for the training")
        n_lrWarmup_steps = base_config["t_pitgat_specific"]["n_lrWarmup_steps"]
        weight_decay = base_config["t_pitgat_specific"]["weight_decay"]
        base_config["study_name"] = "T-PITGAT"
        base_config["init_params"] = {}

    else:
        raise IndexError("Incorrect model ID selected")

    # - Optuna functions -
    def objective(trial):
        model = None
        optimizer = None
        scheduler = None
        criterion = None
        
        try:
            print(f"---- Current trial: {trial.number} ----")
            trial_config = deepcopy(base_config)
            
            # Initialization of variables for early pruning
            patience_counter = 0
            best_score = -float("inf")
            det_best_score = -float("inf")
            best_epoch = -1
            min_delta = 1e-4
            local_best_valid_loss = float("inf")
            saved_atleast_once = False
            patience = trial_config.get("patience_limit", 20)
            
            try:
                current_bestF1_optuna = trial.study.best_value
            except ValueError:
                current_bestF1_optuna = -float("inf")
            
            # -- Define the hyperparameters --

            # Physics loss scaler
            physics_loss_influence = 0
            
            # Generate dropout
            dropout = trial.suggest_float("dropout", 0.1, 0.5)
            
            # Generate the lr
            lr = trial.suggest_float("lr", 1e-4, 3e-2, log=True)

            # Number of warmup steps for LR holder
            n_lrWarmup_steps = 0
            
            # Positive weight for the criterion holder
            pos_weight = 0

            # Generate the model and model-specific hyperparameters
            model = None
            print(f"Optuna algorithm was started with the following dataset: {trial_config['dataset_root']}")
            if( trial_config["model_selected"] == 0 ):
                print("CGCN has been selected")

                # General
                trial_config["cgcn_specific"]["lr"] = lr
                trial_config["cgcn_specific"]["dropout"] = dropout
                
                # Generate positive weight
                trial_config["cgcn_specific"]["pos_weight"] = trial.suggest_float("pos_weight", 1, 4)
                pos_weight = trial_config["cgcn_specific"]["pos_weight"]

                # Generate number of warmup steps
                trial_config["cgcn_specific"]["n_lrWarmup_steps"] = trial.suggest_int("n_lrWarmup_steps", 100, 700, step=200)
                n_lrWarmup_steps = trial_config["cgcn_specific"]["n_lrWarmup_steps"]
                
                # Generate number of CGCN layers
                trial_config["cgcn_specific"]["num_CGCN_layers"] = trial.suggest_categorical("num_CGCN_layers", [3, 4])
                
                # Generate hidden channels
                trial_config["cgcn_specific"]["u"] = trial.suggest_categorical("u", [16, 32, 64, 96, 128])
                
                # Generate Ks
                trial_config["cgcn_specific"]["Ks"] = trial.suggest_categorical("Ks", [3, 4, 5, 7])
                
                # Model
                model = define_modelCGCN(trial_config).to(device)
                
            elif( trial_config["model_selected"] == 1 ):
                print("ARMA has been selected")

                # General
                trial_config["arma_specific"]["lr"] = lr
                trial_config["arma_specific"]["dropout"] = dropout
                
                # Generate positive weight
                trial_config["arma_specific"]["pos_weight"] = trial.suggest_float("pos_weight", 1, 4)
                pos_weight = trial_config["arma_specific"]["pos_weight"]

                # Generate number of warmup steps
                trial_config["arma_specific"]["n_lrWarmup_steps"] = trial.suggest_int("n_lrWarmup_steps", 100, 700, step=200)
                n_lrWarmup_steps = trial_config["arma_specific"]["n_lrWarmup_steps"]
                
                # Generate hidden features
                trial_config["arma_specific"]["hidden_channels"] = trial.suggest_categorical("hidden_channels", [64, 128, 256])
                
                # Generate number of stacks
                trial_config["arma_specific"]["num_stacks"] = trial.suggest_categorical("num_stacks", [3, 4, 5])
                
                # Generate number of layers
                trial_config["arma_specific"]["num_layers"] = trial.suggest_categorical("num_layers", [4, 5, 6])
                
                # Generate number of ARMA layers
                trial_config["arma_specific"]["num_ARMA_layers"] = trial.suggest_categorical("num_ARMA_layers", [3, 4])
                
                # Model
                model = define_modelARMA(trial_config).to(device)
                
            elif( trial_config["model_selected"] == 2 ):
                print("ACEOT has been selected")

                # General
                trial_config["transformer_specific"]["lr"] = lr
                trial_config["transformer_specific"]["dropout"] = dropout
                
                # Generate positive weight
                trial_config["transformer_specific"]["pos_weight"] = trial.suggest_float("pos_weight", 1, 12)
                pos_weight = trial_config["transformer_specific"]["pos_weight"]

                # Generate number of warmup steps
                trial_config["transformer_specific"]["n_lrWarmup_steps"] = trial.suggest_int("n_lrWarmup_steps", 100, 700, step=200)
                n_lrWarmup_steps = trial_config["transformer_specific"]["n_lrWarmup_steps"]
                
                # Generate channels for attention
                trial_config["transformer_specific"]["d_model_channels"] = trial.suggest_categorical("d_model_channels", [32, 64, 128, 256, 512])
                
                # Generate FFN dimensions
                trial_config["transformer_specific"]["dim_feedforward"] = trial.suggest_categorical("dim_feedforward", [64, 128, 256, 512, 1024])
                
                # Generate number of transformer heads
                trial_config["transformer_specific"]["transformer_heads"] = trial.suggest_categorical("transformer_heads", [2, 4, 6])
                
                # Generate number of transformer layers
                trial_config["transformer_specific"]["transformer_layers"] = trial.suggest_categorical("transformer_layers", [1, 2, 3, 4])
                
                # Generate hidden features
                trial_config["transformer_specific"]["hidden_channels"] = trial.suggest_categorical("hidden_channels", [32, 64, 96, 128])
                
                # Generate number of stacks
                trial_config["transformer_specific"]["num_stacks"] = trial.suggest_categorical("num_stacks", [2, 3, 4, 5])
                
                # Generate number of layers
                trial_config["transformer_specific"]["num_layers"] = trial.suggest_categorical("num_layers", [3, 4, 5, 6])
                
                # Generate number of ARMA layers
                trial_config["transformer_specific"]["num_ARMA_layers"] = trial.suggest_categorical("num_ARMA_layers", [3, 4])

                # Model
                model = define_modelACEOT(trial_config).to(device)
                
            elif( trial_config["model_selected"] == 3 ):
                print("CNN has been selected")

                # General
                trial_config["cnn_specific"]["lr"] = lr
                trial_config["cnn_specific"]["dropout"] = dropout
                
                # Generate positive weight
                trial_config["cnn_specific"]["pos_weight"] = trial.suggest_float("pos_weight", 1, 10)
                pos_weight = trial_config["cnn_specific"]["pos_weight"]

                # Generate number of warmup steps
                trial_config["cnn_specific"]["n_lrWarmup_steps"] = trial.suggest_int("n_lrWarmup_steps", 100, 700, step=200)
                n_lrWarmup_steps = trial_config["cnn_specific"]["n_lrWarmup_steps"]

                # Generate number of CNN layers
                trial_config["cnn_specific"]["num_CNN_layers"] = trial.suggest_categorical("num_CNN_layers", [3, 4])
                
                # Generate Ks
                trial_config["cnn_specific"]["Ks"] = trial.suggest_categorical("Ks", [3, 4])
                
                # Generate Units
                trial_config["cnn_specific"]["units"] = trial.suggest_categorical("units", [32, 64, 128])
                
                # Model
                model = define_modelCNN(trial_config).to(device)
                
            elif( trial_config["model_selected"] == 4 ):
                print("MLP has been selected")

                # General
                trial_config["mlp_specific"]["lr"] = lr
                trial_config["mlp_specific"]["dropout"] = dropout
                
                # Generate positive weight
                trial_config["mlp_specific"]["pos_weight"] = trial.suggest_float("pos_weight", 1, 10)
                pos_weight = trial_config["mlp_specific"]["pos_weight"]

                # Generate number of warmup steps
                trial_config["mlp_specific"]["n_lrWarmup_steps"] = trial.suggest_int("n_lrWarmup_steps", 100, 700, step=200)
                n_lrWarmup_steps = trial_config["mlp_specific"]["n_lrWarmup_steps"]
                
                # Generate number of MLP layers
                trial_config["mlp_specific"]["num_MLP_layers"] = trial.suggest_categorical("num_MLP_layers", [3, 4])
                
                # Generate Units
                trial_config["mlp_specific"]["units"] = trial.suggest_categorical("units", [32, 64, 128])
                
                # Model
                model = define_modelMLP(trial_config).to(device)  
            
            elif( trial_config["model_selected"] == 5 ):
                print("LSTM has been selected")

                # General
                trial_config["lstm_specific"]["lr"] = lr
                trial_config["lstm_specific"]["dropout"] = dropout
                
                # Generate positive weight
                trial_config["lstm_specific"]["pos_weight"] = trial.suggest_float("pos_weight", 1, 10)
                pos_weight = trial_config["lstm_specific"]["pos_weight"]

                # Generate number of warmup steps
                trial_config["lstm_specific"]["n_lrWarmup_steps"] = trial.suggest_int("n_lrWarmup_steps", 100, 700, step=200)
                n_lrWarmup_steps = trial_config["lstm_specific"]["n_lrWarmup_steps"]
                
                # Generate number of LSTM layers
                trial_config["lstm_specific"]["num_LSTM_layers"] = trial.suggest_categorical("num_LSTM_layers", [3, 4])
                
                # Generate Units
                trial_config["lstm_specific"]["units"] = trial.suggest_categorical("units", [32, 64, 128])
                
                # Model
                model = define_modelLSTM(trial_config).to(device)
            
            elif( trial_config["model_selected"] == 6 ):
                print("EOTGMoE has been selected")

                # General
                trial_config["eotgmoe_specific"]["lr"] = lr
                trial_config["eotgmoe_specific"]["dropout"] = dropout
                
                # Generate positive weight
                trial_config["eotgmoe_specific"]["pos_weight"] = trial.suggest_float("pos_weight", 2, 10)
                pos_weight = trial_config["eotgmoe_specific"]["pos_weight"]

                # Generate number of warmup steps
                trial_config["eotgmoe_specific"]["n_lrWarmup_steps"] = trial.suggest_int("n_lrWarmup_steps", 100, 700, step=200)
                n_lrWarmup_steps = trial_config["eotgmoe_specific"]["n_lrWarmup_steps"]
                
                # Generate number of transformer heads
                trial_config["eotgmoe_specific"]["num_head"] = trial.suggest_categorical("num_head", [2, 4, 8])
                
                # Generate number of MoE layers
                trial_config["eotgmoe_specific"]["numEOTGMoE_layers"] = trial.suggest_categorical("numEOTGMoE_layers", [1, 2])
                
                # Generate dimensions of the gater(FFN)
                trial_config["eotgmoe_specific"]["d_router"] = trial.suggest_categorical("d_router", [128, 256, 512])

                # Generate dimensions of the attention and LapPE components
                trial_config["eotgmoe_specific"]["d_model"] = trial.suggest_categorical("d_model", [128, 256, 512])

                # Generate hidden features
                trial_config["eotgmoe_specific"]["hidden_channels"] = trial.suggest_categorical("hidden_channels", [128, 256, 512])

                # Configuration specific information
                if(trial_config["eotgmoe_specific"]["model_type"] == 0):
                    # [ARMA] Generate number of stacks
                    trial_config["eotgmoe_specific"]["ARMAConv_config"]["num_stacks"] = trial.suggest_categorical("num_stacks", [3, 4, 5])
                    
                    # [ARMA] Generate number of layers
                    trial_config["eotgmoe_specific"]["ARMAConv_config"]["num_layers"] = trial.suggest_categorical("num_layers", [4, 5, 6])
                    
                    # [ARMA] Generate number of ARMA layers
                    trial_config["eotgmoe_specific"]["ARMAConv_config"]["num_ARMA_layers"] = trial.suggest_categorical("num_ARMA_layers", [2, 3, 4])

                    # [CGCN] Generate number of CGCN layers
                    trial_config["eotgmoe_specific"]["CGCN_config"]["num_CGCN_layers"] = trial.suggest_categorical("num_CGCN_layers", [2, 3, 4])
                    
                    # [CGCN] Generate Ks
                    trial_config["eotgmoe_specific"]["CGCN_config"]["Ks"] = trial.suggest_categorical("Ks", [3, 4, 5, 7])

                elif(trial_config["eotgmoe_specific"]["model_type"] == 1 or trial_config["eotgmoe_specific"]["model_type"] == 2 or trial_config["eotgmoe_specific"]["model_type"] == 3):
                    # [ARMA] Generate number of stacks
                    trial_config["eotgmoe_specific"]["ARMAConv_config"]["num_stacks"] = trial.suggest_categorical("num_stacks", [3, 4, 5])
                    
                    # [ARMA] Generate number of layers
                    trial_config["eotgmoe_specific"]["ARMAConv_config"]["num_layers"] = trial.suggest_categorical("num_layers", [4, 5, 6])
                    
                    # [ARMA] Generate number of ARMA layers
                    trial_config["eotgmoe_specific"]["ARMAConv_config"]["num_ARMA_layers"] = trial.suggest_categorical("num_ARMA_layers", [2, 3, 4])

                    # [LSTM] Generate number of LSTM layers
                    trial_config["eotgmoe_specific"]["LSTM_config"]["num_LSTM_layers"] = trial.suggest_categorical("num_LSTM_layers", [2, 3, 4])

                # Prevent trials with extreme computation overhead because they are not feasible
                if(True):
                    eot_cfg = trial_config["eotgmoe_specific"]
                    arma_cfg = eot_cfg["ARMAConv_config"]

                    # Avoid very wide 2-layer MoE
                    if (
                        eot_cfg["d_model"] == 512
                        and eot_cfg["hidden_channels"] == 512
                        and eot_cfg["numEOTGMoE_layers"] == 2
                    ):
                        raise optuna.TrialPruned("Too wide for 2 MoE layers")
                    
                    # Avoid maximum ARMA with hidden=512
                    arma_depth = (
                        arma_cfg["num_ARMA_layers"]
                        * arma_cfg["num_stacks"]
                        * arma_cfg["num_layers"]
                    )

                    if eot_cfg["hidden_channels"] == 512 and arma_depth >= 100:
                        raise optuna.TrialPruned("ARMA depth too high for hidden=512")
                    
                    # Avoid deep BiLSTM with hidden=512
                    if eot_cfg["model_type"] == 3:
                        lstm_cfg = eot_cfg["LSTM_config"]

                        if eot_cfg["hidden_channels"] == 512 and lstm_cfg["num_LSTM_layers"] >= 3:
                            raise optuna.TrialPruned("BiLSTM too deep for hidden=512")
                    
                    # General temporal expensive setup
                    if eot_cfg["model_type"] in [1, 2, 3]:
                        lstm_cfg = eot_cfg["LSTM_config"]

                        if (
                            eot_cfg["d_model"] == 512
                            and eot_cfg["hidden_channels"] == 512
                            and eot_cfg["numEOTGMoE_layers"] == 2
                            and arma_depth >= 100
                            and lstm_cfg["num_LSTM_layers"] >= 3
                        ):
                            raise optuna.TrialPruned("ARMA+LSTM configuration too expensive")
                    
                    # Expensive CGCN case
                    if eot_cfg["model_type"] == 0:
                        cgcn_cfg = eot_cfg["CGCN_config"]

                        cgcn_depth = cgcn_cfg["num_CGCN_layers"] * cgcn_cfg["Ks"]

                        if eot_cfg["hidden_channels"] == 512 and cgcn_depth >= 28:
                            raise optuna.TrialPruned("CGCN too expensive with hidden=512") 

                # Model
                model = define_modelEOTGMoE(trial_config).to(device)

            elif( trial_config["model_selected"] == 7 ):
                print("GATv2 has been selected")

                # General
                trial_config["gatv2_specific"]["lr"] = lr
                trial_config["gatv2_specific"]["dropout"] = dropout
                
                # Generate positive weight
                trial_config["gatv2_specific"]["pos_weight"] = trial.suggest_float("pos_weight", 1, 10)
                pos_weight = trial_config["gatv2_specific"]["pos_weight"]

                # Generate number of warmup steps
                trial_config["gatv2_specific"]["n_lrWarmup_steps"] = trial.suggest_int("n_lrWarmup_steps", 100, 700, step=200)
                n_lrWarmup_steps = trial_config["gatv2_specific"]["n_lrWarmup_steps"]
                
                # Generate number of LSTM layers
                trial_config["gatv2_specific"]["num_GAT_layers"] = trial.suggest_categorical("num_GAT_layers", [2, 3, 4])
                
                # Generate hidden channels size
                trial_config["gatv2_specific"]["hidden_channels"] = trial.suggest_categorical("hidden_channels", [32, 64, 128])
                
                # Generate number of heads
                trial_config["gatv2_specific"]["num_heads"] = trial.suggest_categorical("num_heads", [1, 2, 4, 8])
                
                # Model
                model = define_modelGATv2(trial_config).to(device)

            elif( trial_config["model_selected"] == 8 ):
                print("GCN has been selected")

                # General
                trial_config["gcn_specific"]["lr"] = lr
                trial_config["gcn_specific"]["dropout"] = dropout
                
                # Generate positive weight
                trial_config["gcn_specific"]["pos_weight"] = trial.suggest_float("pos_weight", 1, 10)
                pos_weight = trial_config["gcn_specific"]["pos_weight"]

                # Generate number of warmup steps
                trial_config["gcn_specific"]["n_lrWarmup_steps"] = trial.suggest_int("n_lrWarmup_steps", 100, 700, step=200)
                n_lrWarmup_steps = trial_config["gcn_specific"]["n_lrWarmup_steps"]
                
                # Generate number of LSTM layers
                trial_config["gcn_specific"]["num_GCN_layers"] = trial.suggest_categorical("num_GCN_layers", [2, 3, 4])
                
                # Generate hidden channels size
                trial_config["gcn_specific"]["hidden_channels"] = trial.suggest_categorical("hidden_channels", [32, 64, 128])
                
                # Model
                model = define_modelGCN(trial_config).to(device)
            
            elif( trial_config["model_selected"] == 9 ):
                print("TGAT has been selected")

                # General
                trial_config["tgat_specific"]["lr"] = lr
                trial_config["tgat_specific"]["dropout"] = dropout
                
                # Generate positive weight
                trial_config["tgat_specific"]["pos_weight"] = trial.suggest_float("pos_weight", 1, 10)
                pos_weight = trial_config["tgat_specific"]["pos_weight"]

                # Generate number of warmup steps
                trial_config["tgat_specific"]["n_lrWarmup_steps"] = trial.suggest_int("n_lrWarmup_steps", 100, 700, step=200)
                n_lrWarmup_steps = trial_config["tgat_specific"]["n_lrWarmup_steps"]
                
                # Generate number of LSTM layers
                trial_config["tgat_specific"]["num_TGAT_layers"] = trial.suggest_categorical("num_TGAT_layers", [2, 3, 4])
                
                # Generate hidden channels size
                trial_config["tgat_specific"]["hidden_channels"] = trial.suggest_categorical("hidden_channels", [32, 64, 128])

                # Generate number of heads
                trial_config["tgat_specific"]["num_heads"] = trial.suggest_categorical("num_heads", [1, 2, 4, 8])
                
                # Model
                model = define_modelTGAT(trial_config).to(device)

            elif( trial_config["model_selected"] == 10 ):
                print("T_PITGAT has been selected")

                # General
                trial_config["t_pitgat_specific"]["lr"] = lr
                trial_config["t_pitgat_specific"]["dropout"] = dropout

                # Physics loss scaler
                physics_loss_influence = trial.suggest_float("physics_loss_influence", 1e-5, 0.05)
                trial_config["t_pitgat_specific"]["physics_loss_influence"] = physics_loss_influence

                # Generate positive weight
                trial_config["t_pitgat_specific"]["pos_weight"] = trial.suggest_float("pos_weight", 1, 10)
                pos_weight = trial_config["t_pitgat_specific"]["pos_weight"]

                # Generate number of warmup steps
                trial_config["t_pitgat_specific"]["n_lrWarmup_steps"] = trial.suggest_int("n_lrWarmup_steps", 100, 700, step=200)
                n_lrWarmup_steps = trial_config["t_pitgat_specific"]["n_lrWarmup_steps"]
                
                # Generate number of LSTM layers
                trial_config["t_pitgat_specific"]["num_TGAT_layers"] = trial.suggest_categorical("num_TGAT_layers", [2, 3, 4])
                
                # Generate hidden channels size
                trial_config["t_pitgat_specific"]["hidden_channels"] = trial.suggest_categorical("hidden_channels", [32, 64, 128])

                # Generate the number of heads for the graph information aggregator
                trial_config["t_pitgat_specific"]["tgat_num_heads"] = trial.suggest_categorical("tgat_num_heads", [2, 4, 8])

                # Generate the number of heads for the classifier
                trial_config["t_pitgat_specific"]["cross_trans_num_heads"] = trial.suggest_categorical("cross_trans_num_heads", [ 2, 4, 8])
                
                # Model
                model = define_modelT_PITGAT(trial_config).to(device)

            else:
                raise IndexError("Incorrect model ID selected")
                
            # - Define the criterion  - 
            criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight).to(device))
        
            # - Define the optimizer -
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            
            # - Define scheduler -
            # Computing steps per epoch
            accum_steps = max(1, trial_config["accumulated_batch_size"] // trial_config["batch_size"])
            steps_per_epoch = math.ceil(len(train_loader) / accum_steps)
            num_epochs = trial_config.get("tune_num_epochs", trial_config["num_epochs"])
            
            # Warm-up function
            def lr_lambda(current_step: int):
                if current_step < n_lrWarmup_steps:
                    return float(current_step) / n_lrWarmup_steps
                return 1.0  # keep base_lr after warm-up
            
            # Linear scheduler for a warmup
            scheduler1 = LambdaLR(optimizer, lr_lambda)
    
            # Cosine drop in learning rate all the way to nearly 0 at the last epoch
            scheduler2 = CosineAnnealingLR(
                optimizer, T_max=(steps_per_epoch * num_epochs - n_lrWarmup_steps)
            )
    
            # Combination of the two schedulers
            scheduler = SequentialLR(
                optimizer, schedulers=[scheduler1, scheduler2], milestones=[n_lrWarmup_steps]
            )
            
            # Define a new scaler
            scaler = GradScaler(enabled=use_amp)
            
            # - Training&Validating of the model -
            trial.set_user_attr("last_epoch", num_epochs)


            # Derive accumulation from trial_config
            accum_steps = max(1, trial_config["accumulated_batch_size"] // trial_config["batch_size"])
            for epoch in range(num_epochs):
                print(f"\n\nCurrent trial: {trial.number}")  
                print(f"Epoch {epoch}")
                
                train_loss = train_epoch(model, optimizer, accum_steps, train_loader, criterion, 
                                         scheduler, trial_config, device, autocast, use_amp, scaler, 
                                         physics_loss_influence)
                
                # Conduct a validation for a single epoch
                det_rec, det_FA, det_f1, loc_acc, det_acc, avg_loss, avg_sw_f1 = validate(model, valid_loader, criterion, trial_config, device)
                
                # Print out the training information
                print(f"Average SW F1={avg_sw_f1:.4f}")
                
                # Track local best value 
                score = avg_sw_f1
                improved = (score > best_score + min_delta)
                if improved:
                    det_best_score = det_f1
                    best_score = score
                    best_epoch = epoch
                
                # If this model has shown the highest F1 across all trials finished so far, save it
                if (best_score + min_delta > current_bestF1_optuna) and (not saved_atleast_once):
                    saved_atleast_once = True
                    save_checkpoint({
                        'model_state_dict': model.state_dict(),
                        'expert_state_dict': model.expert.state_dict() if getattr(model, "pretraining_flag", False) else None,
                        'optimizer_state_dict': optimizer.state_dict(),
                        'config': trial_config,
                        'currentEpoch': epoch,
                        'trainingTime': -1,
                        'loc_accuracies': None,
                        'det_accuracies': None,
                        'prec': None,
                        'rec': None,
                        'f1': None,
                        'fa': None
                    }, "weights_"+trial_config["optuna_study_name"])

                # Check if the model converges via early prunning
                if avg_loss + min_delta < local_best_valid_loss:
                    local_best_valid_loss = avg_loss
                    patience_counter = 0

                    # Save the version of the best model with the smallest validation loss 
                    # If it is has shown the best F1 across all trials (useful for generalization)
                    if saved_atleast_once:
                        save_checkpoint({
                            'model_state_dict': model.state_dict(),
                            'expert_state_dict': model.expert.state_dict() if getattr(model, "pretraining_flag", False) else None,
                            'optimizer_state_dict': optimizer.state_dict(),
                            'config': trial_config,
                            'currentEpoch': epoch,
                            'trainingTime': -1,
                            'loc_accuracies': None,
                            'det_accuracies': None,
                            'prec': None,
                            'rec': None,
                            'f1': None,
                            'fa': None
                        }, "weights_"+trial_config["optuna_study_name"])
                else:
                    if epoch > trial_config["patience_warmup"]:
                        patience_counter += 1
            
                # Report current score 
                trial.report(score, epoch+1)
                
                # Handle pruning based on the intermediate value
                if trial.should_prune():
                    print("Pruning... Reason: Optuna pruner's decision")
                    trial.set_user_attr("last_epoch", epoch)
                    trial.set_user_attr("det_best_score", det_best_score)
                    raise optuna.exceptions.TrialPruned()
            
                # Early pruning to avoid overfitting
                if patience_counter >= patience:
                    print("Early stop... Reason: Patience counter ran out")
                    trial.set_user_attr("last_epoch", epoch)
                    break
            
            # Custom trial data
            trial.set_user_attr("best_epoch", best_epoch)
            trial.set_user_attr("det_best_score", det_best_score)

            # Return the score for the analysis by the Optuna algorithm
            return best_score
        
        # Catching error
        except (AssertionError, FloatingPointError, ValueError, RuntimeError, KeyError) as e:
            # Store error message
            trial.set_user_attr("failed_reason", repr(e))
    
            # The trial will be counted as PRUNED (not FAILED):
            print("Pruning... Reason: critical error.")
            print(repr(e))
            traceback.print_exc()
            raise optuna.exceptions.TrialPruned()
        
        # Free GPU memory between each trial
        finally:
            del model, optimizer, scheduler, criterion
            #torch.cuda.empty_cache()
    
    
    # # # # # # # # # # # # # # # # # #
    # ---- Hyperparameter tuning ---- #
    # # # # # # # # # # # # # # # # # #

    # Study name:
    study_name = base_config["optuna_study_name"]
    #study_name = "study"+base_config["study_name"]+"_"+datetime.now().strftime("%m_%d_%y")
    
    # Enabling print out
    optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))
    
    # Enabling the reusability of the study
    storage_name = "sqlite:///saved_Optuna/{}.db".format(study_name)
        
    # Study definition
    study = optuna.create_study(
                                direction="maximize", 
                                sampler=TPESampler(multivariate=True, group=True, n_startup_trials=30),
                                pruner=optuna.pruners.HyperbandPruner(
                                    min_resource=30,
                                    max_resource=base_config.get("tune_num_epochs", base_config["num_epochs"]),
                                    reduction_factor=3
                                ),
                                study_name=study_name,
                                storage=storage_name,
                                load_if_exists=True
                                )
    
    # Apply initial parameters if they exist for the corresponding model
    already_done = len(study.trials)
    if(already_done == 0 and base_config["init_params"] is not None):
        study.enqueue_trial(base_config["init_params"])
    
    # Study with aggressive sampling
    remaining = max(0, base_config["max_num_trials"] - already_done)
    print(f"Remaining number of trials: {remaining}")
    study.optimize(objective, n_trials=remaining, timeout=None, gc_after_trial=False)
        
    """ In case you want to mix samplers in a single tuning run
    # Studying with fine sampling
    study.sampler = TPESampler(multivariate=True);
    study.optimize(objective, n_trials=100, timeout=None)
    """
    
    
    
    #  # # # # # # # # # # # # # #
    # ---- Printing results ---- #
    #  # # # # # # # # # # # # # #
    
    pruned_trials = study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
    complete_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])
    
    print("Study statistics: ")
    print("  Number of finished trials: ", len(study.trials))
    print("  Number of pruned trials: ", len(pruned_trials))
    print("  Number of complete trials: ", len(complete_trials))
    
    print("Best trial:")
    trial = study.best_trial
    
    print("  Value: ", trial.value)
    
    print("  Params: ")
    for key, value in trial.params.items():
        print("    {}: {}".format(key, value))