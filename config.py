config = {
        # !! TODO: IMPLEMENT UNIFORM WEIGHTS INITIALIZATION FOR MODELS WITH SOFTWARE LIKE XAVIER !!

        # General parameters
        "dataset_root": "./final_datasetIEEE14",
        "init_dataset_root": "./init_datasetIEEE14",
        "num_nodes": 14,
        "model_selected": 10,
            #0 = CGCN
            #1 = ARMAConv
            #2 = ARMA-Transformer (ACEOT)
            #3 = CNN
            #4 = MLP
            #5 = LSTM
            #6 = EOT-GMoE
            #7 = GATv2
            #8 = GCN
            #9 = TGAT 
            #10 = T_PITGAT 

        "patience_limit": 16,
        "patience_warmup": 40, # number of epochs before the patience counter is enabled 

        "seq_length": 3, 
        "in_channels": 2,
        "num_workers": 2, # number of workers for the data loading
        "batch_size": 256, # how many samples to load in per grads calculations(not per optimization step)
        "eval_batch_size": 256, # can accept more because there is no gradient accumulation
        "accumulated_batch_size": 256, # once in how many batches the optimization step(backpropogation) will take place 
        "num_epochs": 256,


        # Optuna-specific parameters
        "optuna_study_name": "14__TPITGAT__t=resid__06292026",
            # 14__TPITGAT__t=x_tilde__06292026
            # 14__TPITGAT__t=resid__06292026
        "max_num_trials": 250,
        "init_params": None,


        # Training-specific parameters 
        "n_lrWarmup_steps": 500, # 1 batch = 1 step, optuna tunes this parameter

        
        # Model-specific parameters
        "cgcn_specific": {
            "lr": 1.00e-2, 
            "weight_decay": 1e-2,
            "n_lrWarmup_steps": 200, # 1 batch = 1 step
            
            "num_CGCN_layers": 4,
            "u": 128, # hidden channels
            "Ks": 7,
            "dropout": 0.115,
            "pos_weight": 3.15,
            },
        
        "arma_specific": {
            "lr": 9.86e-4, 
            "weight_decay": 1e-2,
            "n_lrWarmup_steps": 300, # 1 batch = 1 step
            
            "num_ARMA_layers": 3, 
            "hidden_channels": 128,
            "num_stacks": 5,
            "num_layers": 6,
            "dropout": 0.108,
            "pos_weight": 3.86,
            },
        
        "transformer_specific": {
            "lr": 1.53e-3, 
            "weight_decay": 1e-2,
            "n_lrWarmup_steps": 500, # 1 batch = 1 step
            
            "num_ARMA_layers": 4, 
            "hidden_channels": 96, # channels for ARMA 
            "num_stacks": 5,  # K
            "num_layers": 5,
            "d_model_channels": 64, # channels of a transformer-encoder
            "dim_feedforward": 128,
            "transformer_heads": 2,
            "transformer_layers": 3,
            "leakyRelu_rate": 0.1,
            "dropout": 0.181, 
            "pos_weight": 2.87,
            },
        
        "cnn_specific": {
            "lr": 2.414e-3, 
            "weight_decay": 1e-2,
            "n_lrWarmup_steps": 500, # 1 batch = 1 step
            
            "num_CNN_layers": 4,
            "Ks": 4,
            "units": 128,
            "padding": "same",
            "dropout": 0.125,
            "pos_weight": 4.90,
            },
        
        "mlp_specific": {
            "lr": 2.89e-3, 
            "weight_decay": 1e-2,
            "n_lrWarmup_steps": 300, # 1 batch = 1 step
            
            "num_MLP_layers": 4,
            "units": 128,
            "dropout": 0.103,
            "pos_weight": 3.33,
            },
        
        "lstm_specific": {
            "lr": 9.93e-3,
            "weight_decay": 1e-2,
            "n_lrWarmup_steps": 600, # 1 batch = 1 step
            
            "num_LSTM_layers": 3,
            "units": 128, 
            "dropout": 0.101,
            "pos_weight": 5.28,
            },
        
        "eotgmoe_specific": {
            "lr": 6.33e-4, 
            "n_lrWarmup_steps": 500, # 1 batch = 1 step
            "pos_weight": 3.98,
            "dropout": 0.128,  # dropout
            "model_type": 2,
                # 0 = ARMAConv + CGCN
                # 1 = ARMAConv + LSTM
                # 2 = ARMAConv + proposed LSTM
                # 3 = ARMAConv + BiLSTM

            "num_head": 4,    # num of transformer heads
            "numEOTGMoE_layers": 1,
            "d_model": 128,    # channels of a transformer-encoder
            "d_router": 512,  # channels for FFN-like router
            "hidden_channels": 256, # channels for experts

            "weight_decay": 1e-3,
            "leakyRelu_rate": 0.1,
            
            "CGCN_config": {
                "num_CGCN_layers": 4,
                "Ks": 3,
                },
                
            "ARMAConv_config": {
                "num_ARMA_layers": 4, 
                "num_stacks": 5,  # K
                "num_layers": 6,    
                },
            
            "LSTM_config": {
                "num_LSTM_layers": 3,
                },
            
            "pretrained_MoE_config": {
                # [NOTE] - only one parameter can be set to True at a time
                "pretrainARMA": False, # set model_type to 0
                "pretrainCGCN": False, # set model_type to 0
                "pretrainLSTM": False, # set model_type to 1 or 2

                "applyARMA_CGCN": False, # set model_type to 0
                "applyARMA_LSTM": False, # set model_type to 1 or 2
                "CGCN_checkpoint_name": "CGCN_expert2026_03_21", # don't include .tar extensions
                "ARMAConv_checkpoint_name": "ARMAConv_expert2026_03_18_f182", # don't include .tar extensions
            },
            
            "MoE_type": "soft",
            "router_entropy_weight": 5e-3,   # encourages using multiple experts (prevents collapse)
            "router_z_loss_weight": 5e-4,    # stabilizes router logits (Switch-style z-loss)
            "router_temperature": 1.0,       # >1 softer, <1 sharper routing
            "router_lr_mult": 1.0,           # router LR multiplier vs base LR
        },

        "gatv2_specific": {
            "lr": 6.74e-4, 
            "weight_decay": 1e-2,
            "n_lrWarmup_steps": 100, # 1 batch = 1 step
            
            "num_GAT_layers": 4, 
            "hidden_channels": 64,
            "num_heads": 8, 
            "dropout": 0.127,
            "pos_weight": 2.14,
        },
        
        "gcn_specific": {
            "lr": 4.97e-3, 
            "weight_decay": 1e-2,
            "n_lrWarmup_steps": 700, # 1 batch = 1 step
            
            "num_GCN_layers": 4, 
            "hidden_channels": 128,
            "dropout": 0.100,
            "pos_weight": 7.17,
        },
        
        "tgat_specific": {
            "lr": 9.86e-4, 
            "weight_decay": 1e-2,
            "n_lrWarmup_steps": 300, # 1 batch = 1 step
            
            "num_TGAT_layers": 3, 
            "hidden_channels": 128,
            "num_heads": 4, 
            "dropout": 0.108,
            "pos_weight": 3.86,
        },

        "t_pitgat_specific": {
            "lr": 9.86e-4, 
            "weight_decay": 1e-2,
            "n_lrWarmup_steps": 300, # 1 batch = 1 step
            "physics_loss_influence": 0.01, # scaler between 0 and 1
            
            "num_TGAT_layers": 3, 
            "hidden_channels": 128,
            "tgat_num_heads": 8,
            "cross_trans_num_heads": 4,
            "dropout": 0.108,
            "pos_weight": 3.86,
        },

    }