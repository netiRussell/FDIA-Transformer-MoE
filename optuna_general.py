import torch
import torch.nn as nn
import torch.optim as optim
import logging
import math

import pandapower.topology as pptop
import pandapower.networks as pn

from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR

import optuna
from optuna.trial import TrialState
from optuna.samplers import TPESampler
from datetime import datetime

from dataset import FDIADataset
from dataset_generators.functions import preparePyGDataset, selectDevice
from dataset_generators.functions import define_modelCGCN, define_modelARMA, define_modelTransformer, define_modelCNN, define_modelMLP, define_modelLSTM, define_modelEOTGMoE, define_modelEOTGMoE_ARMAConv, define_modelEOTGMoE_CGCN, define_modelEOTGMoE_LSTM
from dataset_generators.functions import train_epoch, validate, seed_everything

# TODO: delete at the final stage
import sys

if __name__ == '__main__':
    
    seed_everything(123)
    
    # hyperparams at every function, configs
    
    # -- Define the params and hyperparams for training --
    config = {
                  "dataset_root": "./final_datasetIEEE118",
                  "num_nodes": 118,
                  "model_selected": 6,
                      #0 = CGCN                 (118 here)
                      #1 = ARMAConv             (118, 300 here)
                      #2 = ARMA-Transformer     (118 here)
                      #3 = CNN                  (...)
                      #4 = MLP                  (..., 118 is done)
                      #5 = LSTM                 (300 is running on different server, 118 is done)
                      #6 = EOT-GMoE             (...)
                      #7 = EOT-GMoE ARMAConv    (fully running on different server)
                      #8 = EOT-GMoE CGCN        (118 is running on different server)
                      #9 = EOT-GMoE LSTM        (...)
                  "optuna_study_name": "studyEOTConvMoE118_040426",
                  # studyARMA_02_17_26
                  # studyARMA300_031726
                  # studyACEOT_02_17_26#4
                  # studyCGCN_02_17_26#7
                  # studyEOTConvMoE118_040426
                  
                  
                  "accumulated_batch_size": 256,
                  "in_channels": 2,
                  "early_stop_patience": 15,
                  "num_workers": 2,
                  
                  "tuning": True,              # only True during Optuna
                  "tune_train_samples": 30000,
                  "tune_val_samples": 4000,
                  "tune_num_epochs": 256,
                  "init_params": None,
                                   
                  "num_epochs": 256,
                  "batch_size": 4, # 256 with gradient accumulation
                  "n_lrWarmup_steps": 500, # 1 batch = 1 step
                  

                  
                  "cgcn_specific": {
                      "lr": 1e-3, 
                      "weight_decay": 1e-2,
                      "n_lrWarmup_steps": 500, # 1 batch = 1 step
                      
                      "num_CGCN_layers": 3,
                      "u": 96, # hidden channels
                      "Ks": 4,
                      "dropout": 0.3,
                      "pos_weight": 3,
                      },
                  
                  "arma_specific": {
                      "lr": 1e-3, 
                      "weight_decay": 1e-2,
                      "n_lrWarmup_steps": 500, # 1 batch = 1 step
                      
                      "num_ARMA_layers": 3, # TODO: TRY CHANGING THESE FOUR
                      "hidden_channels": 64, # TODO: TRY CHANGING THESE FOUR
                      "num_stacks": 3,  # K
                      "num_layers": 5, # TODO: TRY CHANGING THESE FOUR
                      "dropout": 0.2,
                      "pos_weight": 1.5,
                      },
                  
                  "transformer_specific": {
                      # TODO: make the dim_feedforward parameter adjustable from here
                      "lr": 1e-3, 
                      "weight_decay": 1e-2,
                      "n_lrWarmup_steps": 500, # 1 batch = 1 step
                      
                      "num_ARMA_layers": 3,
                      "hidden_channels": 32, # channels for ARMA
                      "num_stacks": 3,  # K
                      "num_layers": 5,
                      "d_model_channels": 256, # channels of a transformer-encoder
                      "dim_feedforward": 512, # Feed Forward dimensions
                      "transformer_heads": 4,
                      "transformer_layers": 2,
                      "leakyRelu_rate": 0.1,
                      "dropout": 0.2, 
                      "pos_weight": 9,
                      },
                  
                  "cnn_specific": {
                      "lr": 1e-3, 
                      "weight_decay": 1e-2,
                      "n_lrWarmup_steps": 500, # 1 batch = 1 step
                      
                      "num_CNN_layers": 3,
                      "Ks": 3,
                      "units": 64,
                      "padding": "same",
                      "dropout": 0.2,
                      "pos_weight": 2,
                      },
                  
                  "mlp_specific": {
                      "lr": 1e-3, 
                      "weight_decay": 1e-2,
                      "n_lrWarmup_steps": 500, # 1 batch = 1 step
                      
                      "num_MLP_layers": 4,
                      "units": 128,
                      "dropout": 0.2,
                      "pos_weight": 4.5,
                      },
                  
                  "lstm_specific": {
                      "lr": 1e-3, 
                      "weight_decay": 1e-2,
                      "n_lrWarmup_steps": 500, # 1 batch = 1 step
                      
                      "num_LSTM_layers": 3,
                      "units": 128,
                      "dropout": 0.2,
                      "pos_weight": 4.5,
                      },
                  
                  "eotgmoe_specific": {
                      "lr": 3e-4, 
                      "weight_decay": 1e-3,
                      "n_lrWarmup_steps": 800, # 1 batch = 1 step
                      
                      "d_model": 128,    # channels of a transformer-encoder
                      "d_router": 256,  # channels for FFN-like router
                      "num_head": 8,    # num of transformer heads
                      "dropout": 0.1357,  # dropout
                      "numEOTGMoE_layers": 2,
                      "leakyRelu_rate": 0.1,
                      
                      "CGCN_config": {
                          "num_CGCN_layers": 4,
                          "hidden_channels": 128,
                          "Ks": 4,
                          },
                          
                      "ARMAConv_config": {
                          "num_ARMA_layers": 3, 
                          "hidden_channels": 128,
                          "num_stacks": 3,  # K
                          "num_layers": 2,    
                          },
                      
                      "LSTM_config": {
                          "num_LSTM_layers": 3,
                          "units": 32,   
                          },
                      
                      "pretrained_MoE_config": {
                          "apply": False,
                          "CGCN_checkpoint_name": "CGCN_expert2026_02_10", # don't include .tar extensions
                          "ARMAConv_checkpoint_name": "ARMAConv_expert2026_02_10", # don't include .tar extensions
                          },
                        
                      "pos_weight": 6,
                      "MoE_type": "soft",
                      "router_entropy_weight": 5e-3,   # encourages using multiple experts (prevents collapse)
                      "router_z_loss_weight": 5e-4,    # stabilizes router logits (Switch-style z-loss)
                      "router_temperature": 1.0,       # >1 softer, <1 sharper routing
                      "router_lr_mult": 1.0,           # router LR multiplier vs base LR
                      },
                  
              }
    
    # -- Prepare the dataset --
    train_loader, valid_loader, _, in_feats = preparePyGDataset(config, FDIADataset)
    
    # - Select device -
    device = selectDevice()
    
    # - Scaler and Autocast -
    use_amp = (device.type == 'cuda')
    
    n_lrWarmup_steps = 0
    if( config["model_selected"] == 0 ):
        print("CGCN selected for the training")
        
        n_lrWarmup_steps = config["cgcn_specific"]["n_lrWarmup_steps"]
        config["study_name"] = "CGCN"
        
        config["init_params"] = {
                "num_CGCN_layers": 3,
                "u": 96, # hidden channels
                "Ks": 4,
                "dropout": 0.1,
                "pos_weight": 3,
            }
        
    elif( config["model_selected"] == 1 ):
        print("ARMA selected for the training")
        
        n_lrWarmup_steps = config["arma_specific"]["n_lrWarmup_steps"]
        config["study_name"] = "ARMA"
        
        config["init_params"] = {
                "num_ARMA_layers": 3, 
                "hidden_channels": 64,
                "num_stacks": 3,
                "num_layers": 5,
                "dropout": 0.20,
                "pos_weight": 1.5,
            }
        
    elif( config["model_selected"] == 2 ):
        print("ARMA-Transformer selected for the training")
        
        n_lrWarmup_steps = config["transformer_specific"]["n_lrWarmup_steps"]
        config["study_name"] = "ARMA-Transformer"
        
        config["init_params"] = {
                "num_ARMA_layers": 3, 
                "hidden_channels": 64, # channels for ARMA 
                "num_stacks": 2,  # K
                "num_layers": 3,
                "d_model_channels": 256, # channels of a transformer-encoder
                "dim_feedforward": 512,
                "transformer_heads": 4,
                "transformer_layers": 2,
                "leakyRelu_rate": 0.1,
                "dropout": 0.2, 
                "pos_weight": 9,
            }
        
    elif( config["model_selected"] == 3 ):
        print("CNN selected for the training")
        
        n_lrWarmup_steps = config["cnn_specific"]["n_lrWarmup_steps"]
        config["study_name"] = "CNN"
        
        config["init_params"] = {
                "num_CNN_layers": 3,
                "Ks": 3,
                "units": 64,
                "dropout": 0.15,
                "pos_weight": 2,
            }
    
    elif( config["model_selected"] == 4 ):
        print("MLP selected for the training")
        
        n_lrWarmup_steps = config["mlp_specific"]["n_lrWarmup_steps"]
        config["study_name"] = "MLP"
        
        config["init_params"] = {
                "num_MLP_layers": 3,
                "units": 128,
                "dropout": 0.114533,
                "pos_weight": 1.794952,
                "lr": 3.664e-3,
            }
        
    elif( config["model_selected"] == 5 ):
        print("LSTM selected for the training")
        
        n_lrWarmup_steps = config["lstm_specific"]["n_lrWarmup_steps"]
        config["study_name"] = "LSTM"
        
        config["init_params"] = {
                "num_LSTM_layers": 4,
                "units": 64, 
                "dropout": 0.1,
                "pos_weight": 8.4,
            }
    
    elif( config["model_selected"] == 6 or config["model_selected"] == 7
         or config["model_selected"] == 8 or config["model_selected"] == 9 ):
        print("EOTGMoE selected for the training")
        
        if config["num_nodes"] == 14:
            net = pn.case14()
        elif config["num_nodes"] == 118:
            net = pn.case118()
        elif config["num_nodes"] == 300:
            net = pn.case300()
        else:
            raise IndexError("Incorrect config['num_nodes'] provided")
    
        config["eotgmoe_specific"]["G"] = pptop.create_nxgraph(net, respect_switches=False, include_impedances=False)
        n_lrWarmup_steps = config["eotgmoe_specific"]["n_lrWarmup_steps"]
    
        if( config["model_selected"] == 6 ):
            print("The entire MoE model is selected for the training")
            
            config["study_name"] = "EOTGMoE"
            config["init_params"] = {
                    
                }
            
        elif( config["model_selected"] == 7 ):
            print("EOTGMoE ARMAConv expert selected for the training")
            
            config["study_name"] = "EOTGMoE_ARMAConv"
            config["init_params"] = {
                    "dropout":0.2,
                    "pos_weight": 1.5,
                    "num_ARMA_layers": 3,
                    "hidden_channels": 64,
                    "num_stacks": 3,
                    "num_layers": 5,
                }
            
        elif( config["model_selected"] == 8 ):
            print("EOTGMoE CGCN expert selected for the training")

            config["study_name"] = "EOTGMoE_CGCN"
            config["init_params"] = {
                    "pos_weight": 3,
                    "num_CGCN_layers": 4,
                    "hidden_channels": 96,
                    "Ks": 4,
                    "dropout": 0.1,
                }
            
        elif( config["model_selected"] == 9 ):
            print("EOTGMoE LSTM expert selected for the training")

            config["study_name"] = "EOTGMoE_LSTM"
            config["init_params"] = {
                    "num_LSTM_layers": 4,
                    "hidden_channels": 96,
                    "dropout": 0.1,
                }
        
    else:
        raise IndexError("Incorrect model ID selected")
    
    # Warm-up function
    def lr_lambda(current_step: int):
        if current_step < n_lrWarmup_steps:
            return float(current_step) / n_lrWarmup_steps
        return 1.0  # keep base_lr after warm-up
    
    # -- Optuna functions --
    def objective(trial):
        model = None
        optimizer = None
        scheduler = None
        criterion = None
        
        try:
            print(f"---- Current trial: {trial.number} ----")
            
            # Initialization of variables for early pruning
            patience_counter = 0
            best_score = -float("inf")
            f1_best_score = -float("inf")
            det_best_score = -float("inf")
            best_epoch = -1
            min_delta = 1e-4
            patience = config.get("early_stop_patience", 4)
            
            # Model-specific values:
            weight_decay = 0
            if( config["model_selected"] == 0 ):
                weight_decay = config["cgcn_specific"]["weight_decay"]
            elif( config["model_selected"] == 1 ):
                weight_decay = config["arma_specific"]["weight_decay"]
            elif( config["model_selected"] == 2 ):
                weight_decay = config["transformer_specific"]["weight_decay"]
            elif( config["model_selected"] == 3 ):
                weight_decay = config["cnn_specific"]["weight_decay"]
            elif( config["model_selected"] == 4 ):
                weight_decay = config["mlp_specific"]["weight_decay"]
            elif( config["model_selected"] == 5 ):
                weight_decay = config["lstm_specific"]["weight_decay"]
            elif( config["model_selected"] == 6 or config["model_selected"] == 7 
                 or config["model_selected"] == 8 or config["model_selected"] == 9  ):
                weight_decay = config["eotgmoe_specific"]["weight_decay"]
            else:
                raise IndexError("Incorrect model ID selected")
            
            hyperparams = {}
            
            # - Define the hyperparameters --
            
            # Generate dropout
            hyperparams["dropout"] = trial.suggest_float("dropout", 0.1, 0.5)
            
            # Generate the lr
            hyperparams["lr"] = trial.suggest_float("lr", 1e-4, 3e-2, log=True)
            
            # Generate the model and model-specific hyperparameters
            model = None
            if( config["model_selected"] == 0 ):
                print("CGCN has been selected")
                
                # Generate positive weight
                hyperparams["pos_weight"] = trial.suggest_float("pos_weight", 1, 4)
                
                # Generate number of CGCN layers
                hyperparams["num_CGCN_layers"] = trial.suggest_categorical("num_CGCN_layers", [3, 4])
                
                # Generate hidden channels
                hyperparams["hidden_channels"] = trial.suggest_categorical("u", [16, 32, 64, 96, 128])
                
                # Generate Ks
                hyperparams["Ks"] = trial.suggest_categorical("Ks", [3, 4, 5, 7])
                
                # Model
                model = define_modelCGCN(hyperparams, config).to(device)
                
            elif( config["model_selected"] == 1 ):
                print("ARMA has been selected")
                
                # Generate positive weight
                hyperparams["pos_weight"] = trial.suggest_float("pos_weight", 1, 4)
                
                # Generate hidden features
                hyperparams["hidden_channels"] = trial.suggest_categorical("hidden_channels", [32, 64, 96, 128])
                
                # Generate number of stacks
                hyperparams["num_stacks"] = trial.suggest_categorical("num_stacks", [3, 4, 5])
                
                # Generate number of layers
                hyperparams["num_layers"] = trial.suggest_categorical("num_layers", [4, 5, 6])
                
                # Generate number of ARMA layers
                hyperparams["num_ARMA_layers"] = trial.suggest_categorical("num_ARMA_layers", [3, 4])
                
                # Model
                model = define_modelARMA(hyperparams, config).to(device)
                
            elif( config["model_selected"] == 2 ):
                print("Transformer has been selected")
                
                # Generate channels for attention
                hyperparams["d_model_channels"] = trial.suggest_categorical("d_model_channels", [32, 64, 128, 256, 512])
                
                # Generate FFN dimensions
                hyperparams["dim_feedforward"] = trial.suggest_categorical("dim_feedforward", [64, 128, 256, 512, 1024])
                
                # Generate number of transformer heads
                hyperparams["transformer_heads"] = trial.suggest_categorical("transformer_heads", [2, 4, 6])
                
                # Generate number of transformer layers
                hyperparams["transformer_layers"] = trial.suggest_categorical("transformer_layers", [1, 2, 3, 4])
                
                # Generate hidden features
                hyperparams["hidden_channels"] = trial.suggest_categorical("hidden_channels", [32, 64, 96, 128])
                
                # Generate number of stacks
                hyperparams["num_stacks"] = trial.suggest_categorical("num_stacks", [2, 3, 4, 5])
                
                # Generate number of layers
                hyperparams["num_layers"] = trial.suggest_categorical("num_layers", [3, 4, 5, 6])
                
                # Generate number of ARMA layers
                hyperparams["num_ARMA_layers"] = trial.suggest_categorical("num_ARMA_layers", [3, 4])
                
                # Generate positive weight
                hyperparams["pos_weight"] = trial.suggest_float("pos_weight", 1, 12)
                
                # Model
                model = define_modelTransformer(hyperparams, config).to(device)
                
            elif( config["model_selected"] == 3 ):
                print("CNN has been selected")
                
                # Generate positive weight
                hyperparams["pos_weight"] = trial.suggest_float("pos_weight", 1, 10)
                
                # Generate number of CNN layers
                hyperparams["num_CNN_layers"] = trial.suggest_categorical("num_CNN_layers", [3, 4])
                
                # Generate Ks
                hyperparams["Ks"] = trial.suggest_categorical("Ks", [3, 4])
                
                # Generate Units
                hyperparams["units"] = trial.suggest_categorical("units", [32, 64, 128])
                
                # Padding is set to "same"
                hyperparams["padding"] = "same"
                
                # Model
                model = define_modelCNN(hyperparams, config).to(device)
                
            elif( config["model_selected"] == 4 ):
                 print("MLP has been selected")
                 
                 # Generate positive weight
                 hyperparams["pos_weight"] = trial.suggest_float("pos_weight", 1, 10)
                 
                 # Generate number of MLP layers
                 hyperparams["num_MLP_layers"] = trial.suggest_categorical("num_MLP_layers", [3, 4])
                 
                 # Generate Units
                 hyperparams["units"] = trial.suggest_categorical("units", [32, 64, 128])
                 
                 # Model
                 model = define_modelMLP(hyperparams, config).to(device)  
            
            elif( config["model_selected"] == 5 ):
                print("LSTM has been selected")
                
                # Generate positive weight
                hyperparams["pos_weight"] = trial.suggest_float("pos_weight", 1, 10)
                
                # Generate number of LSTM layers
                hyperparams["num_LSTM_layers"] = trial.suggest_categorical("num_LSTM_layers", [3, 4])
                
                # Generate Units
                hyperparams["units"] = trial.suggest_categorical("units", [32, 64, 128])
                
                # Model
                model = define_modelLSTM(hyperparams, config).to(device)
            
            elif( config["model_selected"] == 6 ):
                print("EOTGMoE has been selected")
                
                # Generate positive weight
                hyperparams["pos_weight"] = trial.suggest_float("pos_weight", 1, 15)
                
                # Generate number of transformer heads
                hyperparams["transformer_heads"] = trial.suggest_categorical("transformer_heads", [2, 4, 6, 8])
                
                # Generate number of MoE layers
                hyperparams["numEOTGMoE_layers"] = trial.suggest_categorical("numEOTGMoE_layers", [1, 2, 3])
                
                # Generate dimensions of the gater(FFN)
                hyperparams["d_ffn"] = trial.suggest_categorical("d_ffn", [64, 128, 256, 512])
                
                # Model
                model = define_modelEOTGMoE(hyperparams, config).to(device)
            
            elif( config["model_selected"] == 7 ):
                print("EOTGMoE ARMAConv has been selected")
                
                # Generate positive weight
                hyperparams["pos_weight"] = trial.suggest_float("pos_weight", 1, 10)
                
                # Generate hidden features
                hyperparams["hidden_channels"] = trial.suggest_categorical("hidden_channels", [32, 64, 96, 128])
                
                # Generate number of stacks
                hyperparams["num_stacks"] = trial.suggest_categorical("num_stacks", [3, 4, 5])
                
                # Generate number of layers
                hyperparams["num_layers"] = trial.suggest_categorical("num_layers", [4, 5, 6])
                
                # Generate number of ARMA layers
                hyperparams["num_ARMA_layers"] = trial.suggest_categorical("num_ARMA_layers", [3, 4])
                
                # Model
                model = define_modelEOTGMoE_ARMAConv(hyperparams, config).to(device)
            
            elif( config["model_selected"] == 8 ):
                print("EOTGMoE CGCN has been selected")
                
                # Generate positive weight
                hyperparams["pos_weight"] = trial.suggest_float("pos_weight", 1, 4)
                
                # Generate number of CGCN layers
                hyperparams["num_CGCN_layers"] = trial.suggest_categorical("num_CGCN_layers", [3, 4])
                
                # Generate hidden channels
                hyperparams["hidden_channels"] = trial.suggest_categorical("u", [16, 32, 64, 96, 128])
                
                # Generate Ks
                hyperparams["Ks"] = trial.suggest_categorical("Ks", [3, 4, 5, 7])
                
                # Model
                model = define_modelEOTGMoE_CGCN(hyperparams, config).to(device)
            
            elif( config["model_selected"] == 9 ):
                print("EOTGMoE LSTM has been selected")
                
                # Generate positive weight
                hyperparams["pos_weight"] = trial.suggest_float("pos_weight", 1, 10)
                
                # Generate number of CGCN layers
                hyperparams["num_LSTM_layers"] = trial.suggest_categorical("num_LSTM_layers", [2, 3, 4, 5])
                
                # Generate hidden channels
                hyperparams["hidden_channels"] = trial.suggest_categorical("u", [16, 32, 64, 96, 128, 256])
                
                # Model
                model = define_modelEOTGMoE_LSTM(hyperparams, config).to(device)
                
            else:
                raise IndexError("Incorrect model ID selected")
                
            # - Define the criterion  - 
            criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(hyperparams["pos_weight"]).to(device))
        
            # - Define the optimizer -
            optimizer = optim.AdamW(model.parameters(), lr=hyperparams["lr"], weight_decay=weight_decay)
            
            # - Define scheduler -
            # Computing steps per epoch
            accum_steps = max(1, config["accumulated_batch_size"] // config["batch_size"])
            steps_per_epoch = math.ceil(len(train_loader) / accum_steps)
            num_epochs = config.get("tune_num_epochs", config["num_epochs"])
            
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
            for epoch in range(num_epochs):
                
                print(f"\n\nCurrent trial: {trial.number}")  
                print(f"Epoch {epoch}")
                
                train_loss = train_epoch(model, optimizer, epoch, train_loader, criterion, 
                                         scheduler, config, device, autocast, use_amp, scaler)
                
                if (epoch+1) % 2 == 0:
                    # Conduct a validation for a single epoch
                    det_rec, det_FA, det_f1, f1_95_sw, f1_5_sw, f1_95_nw, f1_5_nw, loc_acc, det_acc, avg_loss = validate(model, valid_loader, criterion, config, device)
                    
                    
                    # Check how much time have passed since the beginning of the model training
                    # and print out the information of the epoch
                    print(f"Avg Train Loss={train_loss:.4f}, Avg Validation Loss: {avg_loss:.4f},")
                    print(f"Detection DR: {det_rec:.4f}, Detection FA: {det_FA:.4f}, Detection F1: {det_f1:.4f}")
                    print(f"SW F1>=95: {f1_95_sw:.4f}, SW F1<=5: {f1_5_sw:.4f}")
                    print(f"NW F1>=95: {f1_95_nw:.4f}, NW F1<=5: {f1_5_nw:.4f}")
                    print(f"Localization accuracy={loc_acc:.4f}, Detection accuracy:{det_acc:.4f}")
                    
    
                    print("----------------------------------------------------")
                    print("🔧 Trial Hyperparameters:")
                    for key, value in hyperparams.items():
                        print(f"\t• {key}: {value}")
                    print("----------------------------------------------------\n\n")
            
                    # track best value 
                    score = 0.5*det_f1 + 0.5*f1_95_sw
                    improved = (score > best_score + min_delta)
                    if improved:
                        f1_best_score = f1_95_sw
                        det_best_score = det_f1
                        best_score = score
                        best_epoch = epoch
                        patience_counter = 0
                    else:
                        patience_counter += 1
                
                    # report a monotonic series
                    trial.report(score, epoch+1)
                    
                    # Handle pruning based on the intermediate value
                    if trial.should_prune():
                        print("Pruning... Reason: Optuna pruner's decision")
                        trial.set_user_attr("last_epoch", epoch)
                        trial.set_user_attr("f1_best_score", f1_best_score)
                        trial.set_user_attr("det_best_score", det_best_score)
                        raise optuna.exceptions.TrialPruned()
                
                    # Early pruning to avoid overfitting
                    if patience_counter >= patience:
                        trial.set_user_attr("last_epoch", epoch)
                        break
            
            trial.set_user_attr("best_epoch", best_epoch)
            trial.set_user_attr("f1_best_score", f1_best_score)
            trial.set_user_attr("det_best_score", det_best_score)
            return best_score
        
        # Catching error
        except (AssertionError, FloatingPointError, ValueError, RuntimeError) as e:
            # Store error message
            trial.set_user_attr("failed_reason", repr(e))
    
            # The trial will be counted as PRUNED (not FAILED):
            print("Pruning... Reason: critical error.")
            print(repr(e))
            raise optuna.exceptions.TrialPruned()
        
        # Free GPU memory between each trial
        finally:
            del model, optimizer, scheduler, criterion
            torch.cuda.empty_cache()
    
    
    # # # # # # # # # # # # # # # # # #
    # ---- Hyperparameter tuning ---- #
    # # # # # # # # # # # # # # # # # #
    resume = True
    
    if( resume ):
        # Study name:
        study_name = config["optuna_study_name"]
    else:
        # Study name:
        study_name = "study"+config["study_name"]+"_"+datetime.now().strftime("%m_%d_%y")
    
    # Enabling print out
    optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))
    
    # Enabling the reusability of the study
    storage_name = "sqlite:///saved_Optuna/{}.db".format(study_name)
        
    # Study definition
    study = optuna.create_study(
                                direction="maximize", 
                                sampler=TPESampler(multivariate=True, group=True, n_startup_trials=20),
                                pruner=optuna.pruners.HyperbandPruner(
                                    min_resource=10,
                                    max_resource=config.get("tune_num_epochs", config["num_epochs"]),
                                    reduction_factor=3
                                ),
                                study_name=study_name,
                                storage=storage_name,
                                load_if_exists=True
                                )
    
    # Apply initial parameters if they exist for the corresponding model
    if(config["init_params"] is not None):
        study.enqueue_trial(config["init_params"])
    
    # Study with aggressive sampling
    study.optimize(objective, n_trials=300, timeout=None, gc_after_trial=True)
        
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