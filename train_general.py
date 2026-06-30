import torch
import torch.nn as nn
import torch.optim as optim
import math
import pandapower.topology as pptop
import pandapower.networks as pn
from torch.amp import autocast, GradScaler
import gc
import time
import numpy as np
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR
from config import config
from dataset_generators.functions import (
    save_checkpoint,
    get_dataset_loader,
    selectDevice,
    validate,
    train_epoch,
    seed_everything,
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
)


if __name__ == '__main__':
    
    # - Exclude randomness -
    seed_everything(123)
    
    # - Clear cache from the previous training -
    torch.cuda.empty_cache()
    gc.collect()
    
    # - Prepare the dataset -
    train_loader, valid_loader = get_dataset_loader(config, test=False)

    # -- Instantiate model, loss, optimizer, scheduler --
    # - Select device -
    device = selectDevice()
    
    # - Scaler and Autocast -
    use_amp = False # (device.type == 'cuda')  # or make it a config flag
    scaler = GradScaler(enabled=use_amp)
    
    # - Define the model and model-specific hyperparameters -
    model = None
    lr = 1e-3
    weight_decay = 0
    pos_weight = 0
    n_lrWarmup_steps = 0
    physics_loss_influence = 0
    moe_stats_flag = False
    checkpoint_name = ""
    if( config["model_selected"] == 0 ):
        print("CGCN selected for the training")
        
        model = define_modelCGCN(config).to(device)
        checkpoint_name = "CGCN"
        lr = config["cgcn_specific"]["lr"]
        weight_decay = config["cgcn_specific"]["weight_decay"]
        pos_weight = config["cgcn_specific"]["pos_weight"]
        n_lrWarmup_steps = config["cgcn_specific"]["n_lrWarmup_steps"]
        
    elif( config["model_selected"] == 1 ):
        print("ARMA selected for the training")
        
        model = define_modelARMA(config).to(device)
        checkpoint_name = "ARMA" 
        lr = config["arma_specific"]["lr"]
        weight_decay = config["arma_specific"]["weight_decay"]
        pos_weight = config["arma_specific"]["pos_weight"]
        n_lrWarmup_steps = config["arma_specific"]["n_lrWarmup_steps"]
        
    elif( config["model_selected"] == 2 ):
        print("ARMA-Transformer selected for the training")
        
        model = define_modelACEOT(config).to(device)
        checkpoint_name = "ARMATrans"
        lr = config["transformer_specific"]["lr"]
        weight_decay = config["transformer_specific"]["weight_decay"]
        pos_weight = config["transformer_specific"]["pos_weight"]
        n_lrWarmup_steps = config["transformer_specific"]["n_lrWarmup_steps"]
    
    elif( config["model_selected"] == 3 ):
        print("CNN selected for the training")
        
        model = define_modelCNN(config).to(device)
        checkpoint_name = "CNN"
        lr = config["cnn_specific"]["lr"]
        weight_decay = config["cnn_specific"]["weight_decay"]
        pos_weight = config["cnn_specific"]["pos_weight"]
        n_lrWarmup_steps = config["cnn_specific"]["n_lrWarmup_steps"]
    
    elif( config["model_selected"] == 4 ):
        print("MLP selected for the training")
        
        model = define_modelMLP(config).to(device)
        checkpoint_name = "MLP"
        lr = config["mlp_specific"]["lr"]
        weight_decay = config["mlp_specific"]["weight_decay"]
        pos_weight = config["mlp_specific"]["pos_weight"]
        n_lrWarmup_steps = config["mlp_specific"]["n_lrWarmup_steps"]
        
    elif( config["model_selected"] == 5 ):
        print("LSTM selected for the training")
        
        model = define_modelLSTM(config).to(device)
        checkpoint_name = "LSTM"
        lr = config["lstm_specific"]["lr"]
        weight_decay = config["lstm_specific"]["weight_decay"]
        pos_weight = config["lstm_specific"]["pos_weight"]
        n_lrWarmup_steps = config["lstm_specific"]["n_lrWarmup_steps"]
    
    elif( config["model_selected"] == 6 ):
        
        if config["num_nodes"] == 14:
            net = pn.case14()
        elif config["num_nodes"] == 118:
            net = pn.case118()
        elif config["num_nodes"] == 300:
            net = pn.case300()
        else:
            raise IndexError("Incorrect config['num_nodes'] provided")
    
        config["eotgmoe_specific"]["G"] = pptop.create_nxgraph(net, respect_switches=False, include_impedances=False)
        moe_stats_flag = True
        checkpoint_name = "EOTGMoE"
        
        # Pre-training logic
        if(config["eotgmoe_specific"]["pretrained_MoE_config"]["pretrainARMA"]):
            print("EOTGMoe_exp_ARMAConv selected for the training")
            checkpoint_name += "_pretrain_ARMAConv"
        elif(config["eotgmoe_specific"]["pretrained_MoE_config"]["pretrainCGCN"]):
            checkpoint_name += "_pretrain_CGCN"
            print("EOTGMoe_exp_CGCN selected for the training")
        elif(config["eotgmoe_specific"]["pretrained_MoE_config"]["pretrainLSTM"]):
            print("EOTGMoe_exp_LSTM selected for the training")
            checkpoint_name += "_pretrain_LSTM"
        elif(config["eotgmoe_specific"]["pretrained_MoE_config"]["applyARMA_CGCN"]):
            checkpoint_name += "_apply_ARMAandCGCN"
        elif(config["eotgmoe_specific"]["pretrained_MoE_config"]["applyARMA_LSTM"]):
            checkpoint_name += "_apply_ARMAandLSTM"
        else:
            print("EOT-GMoE selected for the training")

        # MoE type
        if(config["eotgmoe_specific"]["MoE_type"] == "hard"):
            print("MoE type: hard")
            checkpoint_name += "_hard"
        elif(config["eotgmoe_specific"]["MoE_type"] == "soft"): 
            print("MoE type: soft")
            checkpoint_name += "_soft"
        else:
            raise RuntimeError("Incorrect type of MoE is provided")
    
        model = define_modelEOTGMoE(config).to(device)

        lr = config["eotgmoe_specific"]["lr"]
        weight_decay = config["eotgmoe_specific"]["weight_decay"]
        pos_weight = config["eotgmoe_specific"]["pos_weight"]
        n_lrWarmup_steps = config["eotgmoe_specific"]["n_lrWarmup_steps"]

    elif( config["model_selected"] == 7 ):
        print("GATv2 is selected for the training")
        
        model = define_modelGATv2(config).to(device)
        checkpoint_name = "GATv2"
        lr = config["gatv2_specific"]["lr"]
        weight_decay = config["gatv2_specific"]["weight_decay"]
        pos_weight = config["gatv2_specific"]["pos_weight"]
        n_lrWarmup_steps = config["gatv2_specific"]["n_lrWarmup_steps"]

    elif( config["model_selected"] == 8 ):
        print("GCN is selected for the training")
        
        model = define_modelGCN(config).to(device)
        checkpoint_name = "GCN"
        lr = config["gcn_specific"]["lr"]
        weight_decay = config["gcn_specific"]["weight_decay"]
        pos_weight = config["gcn_specific"]["pos_weight"]
        n_lrWarmup_steps = config["gcn_specific"]["n_lrWarmup_steps"]

    elif( config["model_selected"] == 9 ):
        print("TGAT is selected for the training")
        
        model = define_modelTGAT(config).to(device)
        checkpoint_name = "TGAT"
        lr = config["tgat_specific"]["lr"]
        weight_decay = config["tgat_specific"]["weight_decay"]
        pos_weight = config["tgat_specific"]["pos_weight"]
        n_lrWarmup_steps = config["tgat_specific"]["n_lrWarmup_steps"]

    elif( config["model_selected"] == 10 ):
        print("T_PITGAT is selected for the training")
        
        model = define_modelT_PITGAT(config).to(device)
        checkpoint_name = "T_PITGAT"
        lr = config["t_pitgat_specific"]["lr"]
        weight_decay = config["t_pitgat_specific"]["weight_decay"]
        pos_weight = config["t_pitgat_specific"]["pos_weight"]
        n_lrWarmup_steps = config["t_pitgat_specific"]["n_lrWarmup_steps"]
        physics_loss_influence = config["t_pitgat_specific"]["physics_loss_influence"]

    else:
        raise IndexError("Incorrect model ID selected")

    model = model.to(device)
    checkpoint_name =  str(config["num_nodes"]) + checkpoint_name

    # - Define the criterion, optimizer, and scheduler -
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight).to(device))
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    def lr_lambda(current_step: int):
        if current_step < n_lrWarmup_steps:
            return float(current_step) / n_lrWarmup_steps
        return 1.0  # keep base_lr after warm-up
    
    
    # - Computing steps per epoch -
    accum_steps = max(1, config["accumulated_batch_size"] // config["batch_size"])
    steps_per_epoch = math.ceil(len(train_loader) / accum_steps)
    
    # - Linear scheduler for a warmup
    scheduler1 = LambdaLR(optimizer, lr_lambda)
    
    # - Cosine drop in learning rate all the way to nearly 0 at the last epoch -
    scheduler2 = CosineAnnealingLR(
        optimizer, T_max=(steps_per_epoch * config["num_epochs"] - n_lrWarmup_steps)
    )
    
    # - Combination of the two schedulers -
    scheduler = SequentialLR(
        optimizer, schedulers=[scheduler1, scheduler2], milestones=[n_lrWarmup_steps]
    )
    
    
    # # # # # # # # # # # # # # # # # # #
    # ---- Training and validation ---- #
    # # # # # # # # # # # # # # # # # # #
    print(f"The training procedure was started with the following dataset: {config['dataset_root']}")
    
    # Declaration of global variables
    best_loss = -float("inf")
    start = time.time()
    loc_accuracies_arr = np.zeros(config["num_epochs"])
    det_accuracies_arr = np.zeros(config["num_epochs"])
    f1_arr = np.zeros(config["num_epochs"])
    rec_arr = np.zeros(config["num_epochs"]) # DR
    fa_arr = np.zeros(config["num_epochs"])
    prec = 0
     
    # Initialization of variables for early stopping
    patience_counter = 0
    best_score = float("inf")
    best_epoch = -1
    min_delta = 1e-4
    
    # Derive accumulation from config
    accum_steps = max(1, config["accumulated_batch_size"] // config["batch_size"])

    for epoch in range(1, config["num_epochs"] + 1):
        # Conduct a training for a single epoch
        train_loss = train_epoch(model, optimizer, accum_steps, train_loader, criterion, scheduler, config, device, autocast, use_amp, scaler, physics_loss_influence)
        
        # Output MoE information if MoE model is chosen
        if moe_stats_flag:
            counts = model.moe_expert_counts_epoch
            total = int(counts.sum())
            if total > 0:
                pct = (counts.float() / total * 100.0).tolist()
                print(f"MoE expert usage (epoch): counts={counts.tolist()} | pct={[round(x,1) for x in pct]}")
        
        # Conduct a validation for a single epoch
        det_rec, det_FA, det_f1, loc_acc, det_acc, avg_loss, avg_sw_f1 = validate(model, valid_loader, criterion, config, device)
        
        # Append all the metrics from the validation
        loc_accuracies_arr[epoch-1] = loc_acc
        det_accuracies_arr[epoch-1] = det_acc
        f1_arr[epoch-1] = avg_sw_f1
        rec_arr[epoch-1] = det_rec
        fa_arr[epoch-1] = det_FA
        
        # Check how much time have passed since the beginning of the model training
        # and print out the information of the epoch
        elapsed = time.time() - start
        print(f"\nEpoch {epoch}: Time={elapsed:.1f}s,")
        print(f"Avg Train Loss={train_loss:.4f}, Avg Validation Loss: {avg_loss:.4f},")
        print(f"Detection DR: {det_rec:.4f}, Detection FA: {det_FA:.4f}, Detection F1: {det_f1:.4f}")
        print(f"Average SW F1={avg_sw_f1:.4f}")
        print(f"Strict attack localization accuracy={loc_acc:.4f}, General detection accuracy:{det_acc:.4f}")
    
        # Track best value, whenever, there is an imporvement, save the checkpoint 
        if(epoch >= config["patience_warmup"]):
            improved = ( avg_loss + min_delta < best_score)
            if improved:
                patience_counter = 0
                best_score = avg_loss
                best_epoch = epoch

                # Save checkpoint
                save_checkpoint({
                    'model_state_dict': model.state_dict(),
                    'expert_state_dict': model.expert.state_dict() if getattr(model, "pretraining_flag", False) else None,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'config': config,
                    'currentEpoch': epoch,
                    'trainingTime': time.time() - start,
                    'loc_accuracies': np.array(loc_accuracies_arr),
                    'det_accuracies': np.array(det_accuracies_arr),
                    'prec': prec,
                    'rec': rec_arr,
                    'f1': f1_arr,
                    'fa': fa_arr
                }, checkpoint_name)
            else:
                patience_counter += 1
                if patience_counter > (config["patience_limit"]*2):
                    print(f"Early stopping due to no significant convergence for over {config['patience_limit']*2}")
                    break
            
        best_loc_index = np.argmax(loc_accuracies_arr)
        best_det_index = np.argmax(det_accuracies_arr)
        print(f"Best localization={loc_accuracies_arr[best_loc_index]*100:.2f}% at epoch#{best_loc_index}, Best detection={det_accuracies_arr[best_det_index]*100:.2f} at epoch#{best_det_index}")
        print(f"Best average validation loss: {best_score:.3f} at epoch#{best_epoch}")
        print("----------------------------------------------------\n\n")