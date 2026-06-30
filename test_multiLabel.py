import torch
from model.ARMA import GNNArma
from model.ARMA_Transformer import GNNArmaTransformer
import random
import numpy as np
from sklearn.metrics import average_precision_score 
import time

from dataset_generators.functions import (
    get_dataset_loader,
    selectDevice,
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

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


if __name__ == '__main__':

    # Enable reproducibility
    seed_everything(123)

    test_config = {
        "checkpoint_name": "weights_118_MoE_Conv_0610262026_06_18",
        "num_nodes": 14,
        "eps": 1e-12, # needed to prevent of the division by zero
        "threshold": 0.5,
        }

    # -- Select device --
    device = selectDevice()
    print(f"Launching checkpoint: {test_config['checkpoint_name']}")

    # -- Load the saved state --
    checkpoint = torch.load(f"./saved_grads/{test_config['checkpoint_name']}.tar", map_location=device, weights_only=False)
    config = checkpoint['config']

    # -- Instantiate model --
    if( config["model_selected"] == 0 ):
        print("CGCN selected for the training")
        model = define_modelCGCN(config).to(device)

    elif( config["model_selected"] == 1 ):
        print("ARMA selected for the training")    
        model = define_modelARMA(config).to(device)
        
    elif( config["model_selected"] == 2 ):
        print("ARMA-Transformer selected for the training")
        model = define_modelACEOT(config).to(device)
    
    elif( config["model_selected"] == 3 ):
        print("CNN selected for the training") 
        model = define_modelCNN(config).to(device)
    
    elif( config["model_selected"] == 4 ):
        print("MLP selected for the training")     
        model = define_modelMLP(config).to(device)
        
    elif( config["model_selected"] == 5 ):
        print("LSTM selected for the training")       
        model = define_modelLSTM(config).to(device)
    
    elif( config["model_selected"] == 6 ):
        print("EOT-GMoE selected for the training")
        model = define_modelEOTGMoE(config).to(device)

    elif( config["model_selected"] == 7 ):
        print("GATv2 is selected for the training") 
        model = define_modelGATv2(config).to(device)

    elif( config["model_selected"] == 8 ):
        print("GCN is selected for the training")   
        model = define_modelGCN(config).to(device)

    elif( config["model_selected"] == 9 ):
        print("TGAT is selected for the training")      
        model = define_modelTGAT(config).to(device)

    elif( config["model_selected"] == 10 ):
        print("T_PITGAT is selected for the training")      
        model = define_modelT_PITGAT(config).to(device)

    else:
        raise IndexError("Incorrect model ID selected")

    model = model.to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # -- Transferrable model case --
    if( config["model_selected"] == 10 ):
        # Recompute network-specific data for the model
        model.compute_net_specific_data(test_config["num_nodes"])
        print(f"The model has been updated to match the test case with {model.num_nodes} buses")
        
        # Adjust the config to the testcase
        if test_config["num_nodes"] == 14:
            config["num_nodes"] = 14
            config["init_dataset_root"] = "./init_datasetIEEE14"
            config["dataset_root"] = "./final_datasetIEEE14"
        elif test_config["num_nodes"] == 118:
            config["num_nodes"] = 118
            config["init_dataset_root"] = "./init_datasetIEEE118"
            config["dataset_root"] = "./final_datasetIEEE118"
        elif test_config["num_nodes"] == 300:
            config["num_nodes"] = 300
            config["init_dataset_root"] = "./init_datasetIEEE300"
            config["dataset_root"] = "./final_datasetIEEE300"

    # -- Prepare the dataset --
    test_loader = get_dataset_loader(config, test=True) 

    # # # # # # # # # # #
    # ---- Testing ---- #
    # # # # # # # # # # #
    model.eval()
    with torch.inference_mode():
        # General variables
        eps = test_config["eps"]
        avg_output_time = 0.0
        total_n_samples = len(test_loader)
        attacked_n_samples = 0
        threshold = torch.logit(torch.tensor(test_config["threshold"], device=device))
        
        # Main metrics holders
        F1_avg = 0.0
        mAP_avg = 0.0

        
        # Graph-level confusion
        det_correct = 0
        gTP = torch.zeros((), device=device, dtype=torch.long)
        gFP = torch.zeros((), device=device, dtype=torch.long)
        gFN = torch.zeros((), device=device, dtype=torch.long)
        gTN = torch.zeros((), device=device, dtype=torch.long)
        det_F1 = torch.zeros((), dtype=torch.long)
        det_FA = torch.zeros((), dtype=torch.long)
        det_DR = torch.zeros((), dtype=torch.long)
        
        
        # Go over all of the samples in the loader
        for sample_id, sample in enumerate(test_loader):
            # Get targets
            target_graph = sample.y_graph.reshape(-1).to(torch.bool)
            target_nodes = sample.y.reshape(-1).to(torch.bool).cpu()
            
            # Get output and compute the time the model requires for the prediction
            start_time = time.perf_counter()
            sample = sample.to(device)
            logits_nodes, logits_graph = model(sample.x, sample.edge_index, weights=sample.edge_attr, batch=sample.batch)
            avg_output_time += (time.perf_counter()-start_time)
            
            # -- Graph-wise output and detection metrics -- 
            logits_graph = logits_graph.reshape(-1)
            pred_graph = (logits_graph > threshold).cpu()
            
            if(pred_graph == target_graph):
                det_correct += 1
                current_det_acc = 1
            gTP += (pred_graph &  target_graph).sum()
            gFP += (pred_graph & ~target_graph).sum()
            gFN += (~pred_graph &  target_graph).sum()
            gTN += (~pred_graph & ~target_graph).sum()
                
            
            # -- Node-wise output --
            logits_nodes = logits_nodes.reshape(-1)               # [num_nodes]
            pred_nodes   = (logits_nodes >= threshold).to(torch.bool).cpu()
            
            if( target_graph == 0 ):
                # - No attack case -
                # If prediction is 100% correct (all nodes = 0 since no attack)
                if(pred_nodes.sum() == 0):
                    F1_avg += 1.0
            else:
                # - Attack took place case -
                # Compute F1
                t_nodes_b = target_nodes.to(torch.bool)
                TP = (pred_nodes &  t_nodes_b).sum()
                FP = (pred_nodes & ~t_nodes_b).sum()
                FN = (~pred_nodes &  t_nodes_b).sum()

                precision = TP.float() / (TP.float() + FP.float() + eps)
                recall = TP.float() / (TP.float() + FN.float() + eps)
                F1_avg += 2 * precision * recall / (precision + recall + eps)

                # Compute mAP
                attacked_n_samples += 1
                mAP_avg += average_precision_score(t_nodes_b.cpu(), logits_nodes.cpu())
            
        
        # Graph detection metrics
        det_FA     = gFP.float() / (gFP + gTN + eps)
        det_DR     = gTP.float() / (gTP + gFN + eps)
        det_prec   = gTP.float() / (gTP + gFP + eps)
        det_F1     = 2 * det_prec * det_DR / (det_prec + det_DR + eps)
        
        # Final conclusion
        print("\n\n\n---------------------------------------------")
        print(f"Average time for a single sample output: {(avg_output_time/total_n_samples)*1000:.2f}ms")
        print(f"Detection test score: {((det_correct / total_n_samples) * 100):.2f}%")
        print(f"\tDetection F1: {((det_F1) * 100):.2f}%")
        print(f"\tDetection DR: {((det_DR) * 100):.2f}%")
        print(f"\tDetection FA: {((det_FA) * 100):.2f}%")
        
        
        print("\n------")
        print(f"Average F1: {(((F1_avg / total_n_samples) * 100)):.2f}%")
        print(f"Average mAP: {((mAP_avg / attacked_n_samples) * 100):.2f}%")