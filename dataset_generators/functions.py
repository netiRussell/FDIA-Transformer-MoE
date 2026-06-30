import numpy as np
import os
import torch
from datetime import datetime
import matplotlib.pyplot as plt
import random
from torch_geometric.loader import DataLoader
import networkx as nx
from torch.nn.utils import clip_grad_norm_
import torch.nn.functional as F
from pathlib import Path
import sys
from dataset import FDIADatasetRegular, FDIADatasetTemporal

# Import models relative to the root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

GNNArma = GNNArmaTransformer = CGCN = CNN = MLP = LSTM = EOTGMoE = LSTM_scratch = None
try:
    from model.ARMA import GNNArma
    from model.ARMA_Transformer import GNNArmaTransformer
    from model.CGCN import CGCN
    from model.CNN import CNN
    from model.MLP import MLP
    from model.LSTM import LSTM
    from model.EOTGMoE import EOTGMoE
    from model.LSTM_scratch import LSTM_scratch
    from model.GATv2 import GATv2
    from model.GCN import GCN
    from model.TGAT import TGAT
    from model.T_PITGAT import T_PITGAT
except Exception:
    print("[WARNING] Models were not imported. Source: functions.py")
    import traceback; traceback.print_exc()


# Enable reproducibility
def seed_everything(seed: int):
    """
    Enable reproducibility

    Parameters:
    ----------
    seed : int
    Seed numerical value


    Returns:
    -------
    None
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def selectDevice():
    """
    Selects either GPU or CPU for tensor processing 

    Parameters:
    ----------
        None

      
    Returns:
    -------
       The device selected for tensors (e.g., CPU, GPU) 
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device selected: {device}")
    
    return device


def saveNetwork( X, target, i, location):
  """
  Saves the network into a Ad(or As)_dataset folder

  Parameters:
  ----------
  X : NumPy array filled with float values
    Node features array
    
  target: a NumPy array filled with integers
    Expected output of the model that is composed of the attack status and IDs of the attacked nodes

  i : Integer
    Current iteration (i from 0 to 36000)

  location : String
    Path to where the target and X will be saved

    
  Returns:
  -------
    None
  """
  np.save(f"{location}/X_{i}", X)
  np.save(f"{location}/target_{i}", target)


def load_tobeAttacked(G, irrelevant_buses, t_load, entry_bus, radius, r_min, number_nodes, init_dataset_path):
    """
    Returns node features of timestep t_load and a mask 
    filled with False values of size number_nodes

    Parameters:
    ----------
    G : NX network object
       Graph topology of the currently chosen electrical network(bus system)

    irrelevant_buses : list or set of integers
        Buses that should be excluded from attack consideration (e.g., generator or zero-injection buses).
 
    t_load : Integer
        Current timestep used to load the correct snapshot of node features.
 
    entry_bus : Integer
        The bus from which the attack (or BFS traversal) begins.
 
    radius : Integer
        The maximum number of hops from the entry bus to include in the BFS region.
    
    r_min : Integer
        The minimum number of buses that must be present in the BFS region.
    
    number_nodes : Integer
        The number of nodes in the network
        
    init_dataset_path : String
        The path to the directory where initial samples are located

    Returns:
    -------
    Z : NumPy array filled with float values
      Node features array

    mask : NumPy array filled with boolean values
      Boolean mask used to selectively modify only the rows of data corresponding to True values in it
    
    T_x: list of integers
        List of nodes to be attacked
    """
    T_x = list()
    
    # Get attacked buses indices
    lengths = nx.single_source_shortest_path_length(G, entry_bus, cutoff=radius)
    attacked_buses = list(lengths.keys())

    # Filter out the 0-injection and generator buses (otherwise => easy to detect)
    T_x = [b for b in attacked_buses if b not in irrelevant_buses]
    
    # Make sure the number of attacked buses are always >= r_min (2 for IEEE14, 3 for IEEE118, 6 for IEEE300)
    if(len(T_x) < r_min):
        print("Couldn't find a suitable set of attacked buses. Error origin: load_tobeAttacked()")
        return None, None, None
    
    # Create an empty mask
    mask = np.full(number_nodes, False, dtype="bool")
    
    # Fill the mask with the buses to be attacked
    mask[T_x] = True
    
    # Z = Node features array
    try:
        Z = np.load(f"{init_dataset_path}/Z_{t_load}.npy")
    except Exception:
        return None, None, None
    
    return Z, mask, T_x


def load_honest( t_load, number_nodes, init_dataset_path ):
    """
    Returns node features of timestep t_load and a mask 
    filled with False values of size number_nodes

    Parameters:
    ----------
    t_load: Integer
        Current timestep
        
    number_nodes: Integer
        Number of nodes present in the current network

    init_dataset_path : String
        The path to the directory where initial samples are located

    Returns:
    -------
    Z : NumPy array filled with float values
    Node features array

    mask : NumPy array filled with boolean values
        Boolean mask used to selectively modify only the rows of data corresponding to True values in it
    """
    # Z = Node features array
    try:
        Z = np.load(f"{init_dataset_path}/Z_{t_load}.npy")
    except Exception:
        return None, None

    # Declare and Define mask with no True values(nothing to attack)
    mask = np.full(number_nodes, False, dtype="bool")

    return Z, mask


def save_checkpoint(state, name="checkpoint", path='./saved_grads/'):
    """
    Saves current progress as a .tar file

    Parameters:
    ----------
    state : Python object
      Object containing model's and optimizer's parameters
    
    name : string
      Name of the state to be saved

    path: string
      Path to the folder where the file containing current state will be saved

      
    Returns:
    -------
      None
    """
    # Get current date and time
    now = datetime.now()
    timestamp = now.strftime("%Y_%m_%d")
    
    # Define the final path with file name
    finalPath = path + name + timestamp + ".tar"
    
    """
    # Make sure not to overwrite previous saved grads
    counter = 0
    while(os.path.isfile(finalPath)):
        finalPath = finalPath = path + "checkpoint" + counter + timestamp + ".pth.tar"
        counter += 1
    """
    
    torch.save(state, finalPath)


def visualizeLossValid(fa, dr, f1, acc):
    """
    Visualizes precision, recall, f1, and accuracy collected during the training
    

    Parameters:
    ----------
    fa: a NumPy array
      An array that contains fa values from each epoch of the training
      
    dr: a NumPy array
      An array that contains dr values from each epoch of the training
    
    f1: a NumPy array
      An array that contains F1 values from each epoch of the training
    
    acc: a NumPy array
      An array that contains accuracy values from each epoch of the training

      
    Returns:
    -------
      None
    """
    # Create a figure with two subplots side by side
    fig, ((g1, g2), (g3, g4)) = plt.subplots(2, 2)
    
    print(fa)
    
    # First plot
    g1.plot(range(1,len(fa)+1), fa, label='FA')
    g1.set_title('FA over epoch')
    g1.set_xlabel('Epoch #')
    g1.set_ylabel('FA')
    g1.legend()
    
    # Second plot
    g2.plot(range(1, len(dr)+1), dr, label='DR')
    g2.set_title('DR over epoch')
    g2.set_xlabel('Epoch #')
    g2.set_ylabel('DR')
    g2.legend()
    
    # Third plot
    g3.plot(range(1, len(f1)+1), f1, label='F1')
    g3.set_title('F1 over epoch')
    g3.set_xlabel('Epoch #')
    g3.set_ylabel('F1')
    g3.legend()
    
    # Third plot
    g4.plot(range(1, len(acc)+1), acc, label='Accuracy')
    g4.set_title('Accuracy over epoch')
    g4.set_xlabel('Epoch #')
    g4.set_ylabel('Accuracy')
    g4.legend()
    
    # Adjust layout and show the plot
    plt.tight_layout()
    plt.show()
  

def prepareSequentialPyGDataset(config, FDIADataset):
    """
    Prepares PyG loaders and computes the demensions of input features
    

    Parameters:
    ----------
    config: a Python dictionary
      A dictionary of settings for the model and datasets
      
    FDIADataset: a PyTorch Dataset class
      A PyG dataset that turns NumPy arrays into structured 'Data's

      
    Returns:
    -------
      train_loader: a PyTorch DataLoader
          A DataLoader that holds samples for training
          
      valid_loader: a PyTorch DataLoader
          A DataLoader that holds samples for validation
          
      test_loader: a PyTorch DataLoader
          A DataLoader that holds samples for testing
          
      in_feats: Integer
          An integer that represents the demensions of the input for the 1st layer
          Which is just 4=(P, Q, V, angle) or 2=(P, Q) per node
    """
    # Get dataset map to navigate where each sample belongs
    dataset_map_path = os.path.join(config["dataset_root"], "dataset_map.npy")
    dataset_map = np.load(dataset_map_path, allow_pickle=True)

    # Get indices for each dataset
    train_indices = list(dataset_map[0])
    val_indices = list(dataset_map[1])
    test_indices = list(dataset_map[2])

    # Get datasets
    train_dataset = FDIADataset(train_indices, config["init_dataset_root"], config["dataset_root"], config["num_nodes"], config["seq_length"], config["in_channels"], config["include_PQ_true"])
    val_dataset = FDIADataset(val_indices, config["init_dataset_root"], config["dataset_root"], config["num_nodes"], config["seq_length"], config["in_channels"], config["include_PQ_true"])
    test_dataset = FDIADataset(test_indices, config["init_dataset_root"], config["dataset_root"], config["num_nodes"], config["seq_length"], config["in_channels"], config["include_PQ_true"])

    # Enable parallelism
    num_workers = config.get("num_workers", 2)
    dl_kwargs = dict(pin_memory=False, num_workers=num_workers)
    if num_workers > 0:
        dl_kwargs.update(dict(persistent_workers=True, prefetch_factor=1))
    
    # Define loaders for each data subset to sequentially load batches
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True, **dl_kwargs)
    valid_loader = DataLoader(val_dataset, batch_size=config["eval_batch_size"], shuffle=False, **dl_kwargs)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, **dl_kwargs)

    # Get input features (Size of X in the first dimension)
    # Size expected is 4 (P, Q, V, angle) or 2 (P, Q)
    in_feats = train_dataset[0].x.size(1)

    return train_loader, valid_loader, test_loader, in_feats

def get_dataset_loader(config, test=False):
    # Include V and Theta, depending on the model(PI-based models often need extra information)
    if( config["model_selected"] == 10 ):
        print("Note: The true P and Q are included to the dataset")
        config["include_PQ_true"] = True
    else:
        config["include_PQ_true"] = False


    # Include multuple timestamps, depending on the model
    if( config["model_selected"] == 5 or
        (config["model_selected"] == 6 and (config["eotgmoe_specific"]["model_type"] == 1 or config["eotgmoe_specific"]["model_type"] == 2 
                                            or config["eotgmoe_specific"]["model_type"] == 3 or config["eotgmoe_specific"]["model_type"] == 4))
        or config["model_selected"] == 9 or config["model_selected"] == 10
        ):
        # Temporal-operator-driven model, load in multiple timestamps per sample
        print(f"Note: dataset with {config['seq_length']} timestamps per samples is loaded")
        train_loader, valid_loader, test_loader, _ = prepareSequentialPyGDataset(config, FDIADatasetTemporal)
    else:
        # Regular model, load in a single timesemp per sample
        train_loader, valid_loader, test_loader, _ = prepareSequentialPyGDataset(config, FDIADatasetRegular)
    
    # Return loop-specific datasets
    if(test):
        return test_loader
    else:
        return train_loader, valid_loader 


# # # # # # # # # # # # # # # # # # # # 
# ---- Definitions of the models ---- #
# # # # # # # # # # # # # # # # # # # #
def define_modelCGCN(config):
    model = CGCN(
            in_channels=config["in_channels"],
            num_CGCN_layers=config["cgcn_specific"]["num_CGCN_layers"],
            u=config["cgcn_specific"]["u"],
            Ks=config["cgcn_specific"]["Ks"],
            dropout=config["cgcn_specific"]["dropout"],
            num_nodes = config["num_nodes"],
        )
    
    return model

def define_modelARMA(config):
    model = GNNArma(
            in_channels=config["in_channels"], 
            num_ARMA_layers=config["arma_specific"]["num_ARMA_layers"],
            hidden_channels=config["arma_specific"]["hidden_channels"],
            num_stacks=config["arma_specific"]["num_stacks"],
            num_layers=config["arma_specific"]["num_layers"], 
            dropout=config["arma_specific"]["dropout"],
            num_nodes=config["num_nodes"]
        )
    
    return model

def define_modelACEOT(config):
    model = GNNArmaTransformer(
            in_channels=config["in_channels"],
            num_ARMA_layers=config["transformer_specific"]["num_ARMA_layers"],
            hidden_channels=config["transformer_specific"]["hidden_channels"],
            d_model_channels=config["transformer_specific"]["d_model_channels"],
            dim_feedforward = config["transformer_specific"]["dim_feedforward"],
            num_stacks=config["transformer_specific"]["num_stacks"], 
            num_layers=config["transformer_specific"]["num_layers"],
            transformer_heads=config["transformer_specific"]["transformer_heads"],
            transformer_layers=config["transformer_specific"]["transformer_layers"],
            dropout=config["transformer_specific"]["dropout"],
            num_nodes=config["num_nodes"],
            leakyRelu_rate=config["transformer_specific"]["leakyRelu_rate"]
        )
    
    return model

def define_modelCNN(config):
    model = CNN(
            in_channels=config["in_channels"], 
            num_CNN_layers=config["cnn_specific"]["num_CNN_layers"],
            Ks=config["cnn_specific"]["Ks"],
            units=config["cnn_specific"]["units"],
            padding=config["cnn_specific"]["padding"],
            dropout=config["cnn_specific"]["dropout"],
            num_nodes=config["num_nodes"]
        )
    
    return model

def define_modelMLP(config):
    model = MLP(
            in_channels=config["in_channels"], 
            num_MLP_layers=config["mlp_specific"]["num_MLP_layers"],
            units=config["mlp_specific"]["units"],
            dropout=config["mlp_specific"]["dropout"],
            num_nodes=config["num_nodes"]
        )
    
    return model

def define_modelLSTM(config):
    model = LSTM(
            in_channels=config["in_channels"], 
            num_LSTM_layers=config["lstm_specific"]["num_LSTM_layers"],
            units=config["lstm_specific"]["units"],
            dropout=config["lstm_specific"]["dropout"],
            num_nodes=config["num_nodes"]
        )
    
    return model

def define_modelLSTMscratch(config):
    model = LSTM_scratch(
            in_channels=config["in_channels"], 
            num_LSTM_layers=config["lstm_specific"]["num_LSTM_layers"],
            units=config["lstm_specific"]["units"],
            dropout=config["lstm_specific"]["dropout"],
            num_nodes=config["num_nodes"]
        )
    
    return model

def define_modelEOTGMoE(config):
    model = EOTGMoE(
            MoE_type = config["eotgmoe_specific"]["MoE_type"],
            model_type = config["eotgmoe_specific"]["model_type"],
            G=config["eotgmoe_specific"]["G"],
            in_channels=config["in_channels"], 
            d_model=config["eotgmoe_specific"]["d_model"],
            d_router=config["eotgmoe_specific"]["d_router"],
            hidden_channels=config["eotgmoe_specific"]["hidden_channels"],
            num_head=config["eotgmoe_specific"]["num_head"],
            dropout=config["eotgmoe_specific"]["dropout"],
            bias=True, 
            num_nodes=config["num_nodes"],
            numEOTGMoE_layers=config["eotgmoe_specific"]["numEOTGMoE_layers"], 
            leakyRelu_rate=config["eotgmoe_specific"]["leakyRelu_rate"], 
            CGCN_config=config["eotgmoe_specific"]["CGCN_config"], 
            ARMAConv_config=config["eotgmoe_specific"]["ARMAConv_config"],
            LSTM_config=config["eotgmoe_specific"]["LSTM_config"],
            pretrained_MoE_config=config["eotgmoe_specific"]["pretrained_MoE_config"],
            seq_length=config["seq_length"], 
            
            router_entropy_weight=config["eotgmoe_specific"]["router_entropy_weight"],
            router_z_loss_weight=config["eotgmoe_specific"]["router_z_loss_weight"],
            router_temperature=config["eotgmoe_specific"]["router_temperature"],
        )
    
    return model

def define_modelGATv2(config):
    model = GATv2(
            in_channels=config["in_channels"], 
            num_GAT_layers=config["gatv2_specific"]["num_GAT_layers"],
            hidden_channels=config["gatv2_specific"]["hidden_channels"],
            num_heads=config["gatv2_specific"]["num_heads"],
            dropout=config["gatv2_specific"]["dropout"],
            num_nodes=config["num_nodes"]
        )
    
    return model

def define_modelGCN(config):
    model = GCN(
            in_channels=config["in_channels"], 
            num_GCN_layers=config["gcn_specific"]["num_GCN_layers"],
            hidden_channels=config["gcn_specific"]["hidden_channels"],
            dropout=config["gcn_specific"]["dropout"],
            num_nodes=config["num_nodes"]
        )
    
    return model

def define_modelTGAT(config):
    model = TGAT(
            in_channels=config["in_channels"], 
            num_TGAT_layers=config["tgat_specific"]["num_TGAT_layers"],
            batch_size=config["batch_size"],
            hidden_channels=config["tgat_specific"]["hidden_channels"],
            num_heads=config["tgat_specific"]["num_heads"],
            dropout=config["tgat_specific"]["dropout"],
            num_nodes=config["num_nodes"],
        )
    
    return model

def define_modelT_PITGAT(config):
    model = T_PITGAT(
            in_channels=config["in_channels"], 
            num_TGAT_layers=config["t_pitgat_specific"]["num_TGAT_layers"],
            batch_size=config["batch_size"],
            hidden_channels=config["t_pitgat_specific"]["hidden_channels"],
            tgat_num_heads=config["t_pitgat_specific"]["tgat_num_heads"],
            cross_trans_num_heads=config["t_pitgat_specific"]["cross_trans_num_heads"],
            dropout=config["t_pitgat_specific"]["dropout"],
            num_nodes=config["num_nodes"],
        )
    
    return model

# # # # # # # # # # # # # # # # # # # # # # #
# ---- Training & evaluation functions ---- #
# # # # # # # # # # # # # # # # # # # # # # #
def train_epoch(model, optimizer, accum_steps, train_loader, criterion, 
                scheduler, config, device, autocast, use_amp, scaler, physics_loss_influence):
    # Turn on the training mode
    model.train()

    total_loss = torch.zeros((), device=device)  # stays on GPU
    
    # for MoE model only, MoE epoch stats
    moe_aux_total = torch.zeros((), device=device)
    expert_counts_epoch = None
    if config["model_selected"] == 6 and not model.pretraining_flag:
        num_experts = len(model.list_of_experts.experts)
        expert_counts_epoch = torch.zeros(num_experts, device=device, dtype=torch.long)

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(train_loader):
        batch = batch.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=use_amp):
            raw_loss = 0

            # Logits
            if(getattr(model, "physics_based", False)):
                # With physics loss
                logits_nodes, logits_graph, pq_hat = model(
                    x=batch.x, edge_index=batch.edge_index, weights=batch.edge_attr, batch=batch.batch
                )
                # [NOTE] - P and Q in the final dataset are in p.u., output of the model is expected to be in MW and MVAr
                #           Becasue P and Q in the initial dataset are also in the pandapower units, that is, in MW and MVAr
                p_hat = pq_hat[:, :, 0].reshape(-1) # [B*N]
                q_hat = pq_hat[:, :, 1].reshape(-1) # [B*N]
                loss_phys = (
                    F.huber_loss(p_hat.float(), batch.p_true.float()) +
                    F.huber_loss(q_hat.float(), batch.q_true.float())
                )
                raw_loss += physics_loss_influence * loss_phys
                #print(f"Original physics loss: {loss_phys}, weighted loss: {raw_loss}")
            else:
                # Regular
                logits_nodes, logits_graph = model(
                    x=batch.x, edge_index=batch.edge_index, weights=batch.edge_attr, batch=batch.batch,
                )

            # normalize shapes
            logits_nodes = logits_nodes.reshape(-1)
            targets_nodes = batch.y.to(logits_nodes.dtype)
            
            # Graph loss
            targets_graph = batch.y_graph.reshape(-1).to(logits_graph.dtype)
            loss_graph = F.binary_cross_entropy_with_logits(
                logits_graph.reshape(-1).float(),
                targets_graph.float()
            )

            # raw loss for logging (node + graph losses)
            raw_loss += criterion(logits_nodes, targets_nodes) + 0.25*loss_graph
            #print(f"Final loss: {raw_loss}")
            
            # for MoE model only, add MoE auxiliary loss (router regularization)
            if config.get("model_selected", None) == 6 and hasattr(model, "moe_aux_loss"):
                if model.moe_aux_loss is not None:
                    raw_loss += model.moe_aux_loss

        # accumulate loss for logging
        total_loss += raw_loss.detach()
        
        # for MoE model only, collect MoE stats
        if expert_counts_epoch is not None:
            if model.moe_expert_counts is not None:
                expert_counts_epoch += model.moe_expert_counts.to(device).long()
        if config["model_selected"] == 6:
            if model.moe_aux_loss is not None:
                moe_aux_total += model.moe_aux_loss.detach()

        # divide only for backward to average gradients across accum_steps
        loss_for_backward = raw_loss / accum_steps

        scaler.scale(loss_for_backward).backward()
        
        # Full-batch step
        if ((step + 1) % accum_steps == 0) or ((step + 1) == len(train_loader)):
            if use_amp:
                scaler.unscale_(optimizer)  # <-- needed before clipping
            
            # Check one what is the current grad (Commented out for performance)
            # Clip spikes in grad
            clip_grad_norm_(model.parameters(), max_norm=10.0)  
            '''
            total_norm = clip_grad_norm_(model.parameters(), max_norm=10.0)
            print(f"Grad norm before clipping: {total_norm:.4f}")
            '''
            
            # Print current epoch, batch, loss (Commented out for performance)
            '''
            print(f"Epoch#{epoch}, Batch#{(step // accum_steps):04d} | Current loss: {loss_for_backward:.4f}\n")
            '''
            
            # Applying grads
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

    # for MoE model only,store MoE epoch stats on the model for easy printing in train.py
    if expert_counts_epoch is not None:
        model.moe_expert_counts_epoch = expert_counts_epoch.detach().cpu()
        model.moe_aux_loss_epoch = (moe_aux_total / len(train_loader)).item()

    # avg per minibatch
    return (total_loss / len(train_loader)).item()

def validate(model, valid_loader, criterion, config, device):
    model.eval()
    eps = 1e-12 # needed for efficient prevention of the division by zero
    num_nodes = config["num_nodes"]

    # SW counters
    total_loss = torch.zeros((), device=device)
    localization_acc = torch.zeros((), device=device, dtype=torch.long)
    detection_acc = torch.zeros((), device=device, dtype=torch.long)
    sum_f1_sw = torch.zeros((), device=device, dtype=torch.float32)
    attacked_count = torch.zeros((), device=device, dtype=torch.long)

    # Graph-level confusion
    gTP = torch.zeros((), device=device, dtype=torch.long)
    gFP = torch.zeros((), device=device, dtype=torch.long)
    gFN = torch.zeros((), device=device, dtype=torch.long)
    gTN = torch.zeros((), device=device, dtype=torch.long)
    
    # Final denominator
    total_graphs = 0

    with torch.inference_mode():
        for batch in valid_loader:
            batch = batch.to(device, non_blocking=True)
            logits_nodes, logits_graph = model(
                x=batch.x, edge_index=batch.edge_index, weights=batch.edge_attr, batch=batch.batch,
            )
    
            B = batch.num_graphs
            total_graphs += B # Last batch might have different size
            logits_nodes = logits_nodes.view(B, num_nodes)
            logits_graph = logits_graph.view(B)
    
            targets_nodes = batch.y.view(B, num_nodes).to(logits_nodes.dtype)
            targets_graph_float = batch.y_graph.view(B).to(logits_graph.dtype)
            targets_graph_bool = batch.y_graph.view(B).to(torch.bool)
            
            loss_graph = F.binary_cross_entropy_with_logits(
                logits_graph.float(),
                targets_graph_float.float()
            )
            
            # average batch loss, weighted by B so final mean is per-graph
            batch_loss = criterion(logits_nodes, targets_nodes) + 0.5 * loss_graph
            total_loss += batch_loss.detach() * B

            # Threshold logits directly (BCEWithLogitsLoss)
            pred_nodes = (logits_nodes > 0)
            pred_graph = (logits_graph > 0)
            
            # Graph metrics
            detection_acc += (pred_graph == targets_graph_bool).sum()
            gTP += (pred_graph &  targets_graph_bool).sum()
            gFP += (pred_graph & ~targets_graph_bool).sum()
            gFN += (~pred_graph &  targets_graph_bool).sum()
            gTN += (~pred_graph & ~targets_graph_bool).sum()

            # Sample-wise SW metrics
            t_nodes_b = targets_nodes.to(torch.bool)

            TP = (pred_nodes &  t_nodes_b).sum(dim=1)
            FP = (pred_nodes & ~t_nodes_b).sum(dim=1)
            FN = (~pred_nodes &  t_nodes_b).sum(dim=1)

            precision = TP.float() / (TP.float() + FP.float() + eps)
            recall = TP.float() / (TP.float() + FN.float() + eps)
            f1 = 2 * precision * recall / (precision + recall + eps)

            # No-attack case: F1 = 1 only if all zeros predicted
            no_attack_mask = (~t_nodes_b).all(dim=1)
            attacked_mask = ~no_attack_mask
            attacked_count += attacked_mask.sum()

            perfect_zero = (pred_nodes.sum(dim=1) == 0).float()
            temp_F1_SW = torch.where(no_attack_mask, perfect_zero, f1)
            sum_f1_sw += temp_F1_SW.sum()

            # Strict match for attack samples; for no-attack, perfect_zero already used
            strict_match = (pred_nodes == t_nodes_b).all(dim=1).long()
            localization_acc += strict_match[attacked_mask].sum()

    # Graph detection metrics
    det_FA     = gFP.float() / (gFP + gTN + eps)
    det_recall = gTP.float() / (gTP + gFN + eps)
    det_prec   = gTP.float() / (gTP + gFP + eps)
    det_F1     = 2 * det_prec * det_recall / (det_prec + det_recall + eps)

    return (
        det_recall.item(),
        det_FA.item(),
        det_F1.item(),
        (localization_acc.float() / (attacked_count + eps)).item(),
        (detection_acc.float()   / total_graphs).item(),
        (total_loss / total_graphs).item(),
        (sum_f1_sw.float() / total_graphs).item()
    )


# # # # # # # # # # # # # # # #
# ---- Private functions ---- #
# # # # # # # # # # # # # # # #
from collections import deque

"""
Runs vanilla BFS algorithm
"""
def _bfs(root, k, neighbors):
  visited = {root}
  q = deque([root])
  out = [root]

  while q and len(out) < k:
    u = q.popleft()

    for v in neighbors[u]:
      if v not in visited:
        visited.add(v)
        out.append(v)
        q.append(v)

        if len(out) >= k:
            break
        
  print(f"# of buses attacked: {len(out)}")
  return out