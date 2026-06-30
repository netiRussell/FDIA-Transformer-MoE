import os
import numpy as np
import torch
from torch_geometric.data import Data


# The base for custom PyG datasets
class FDIADatasetBase(torch.utils.data.Dataset):
    def __init__(self, indices, init_root_dir, final_root_dir, num_nodes, seq_length, in_channels=2, include_PQ_true=False):
        # Folder where the dataset is stored at
        self.final_root = final_root_dir
        self.init_root = init_root_dir
        
        # Corresponding X_{i}.npy files
        self.indices = sorted(indices)

        # Sequence length
        self.seq_length = seq_length

        # Number of nodes
        self.num_nodes = num_nodes

        # Number of channels per bus
        self.in_channels = in_channels

        # V and Theta inclusion flag
        self.include_PQ_true = include_PQ_true
        
        # Save repetitive components just once
        # edge_index: shape [2, num_edges]
        ei = np.load(self.final_root + "/" + "edge_indices.npy", mmap_mode='r')
        self.edge_index = torch.tensor(ei, dtype=torch.long)
        
        # edge weights (impedances): shape [num_edges]
        w = np.load(os.path.join(self.final_root, "weights.npy"), mmap_mode='r')
        
        # turn into shape [num_edges, 1] so it can be Data.edge_attr
        self.edge_attr = torch.tensor(w, dtype=torch.float).unsqueeze(-1)
        

    def __len__(self):
        return len(self.indices)
    
    def get_x(self, i, idx):
        raise RuntimeError("Children classes must implement this method. You're proboably running the base class, which is not meant to be utilized on its own")

    def __getitem__(self, idx):
        # Get the real index of the sample selected(the dataset might not be contiguous)
        i = self.indices[idx]

        # X, V, and Theta (can be different based on the model, e.g., might include multiple samples or V and Theta)
        # if self.include_PQ_true = False, then p_true and q_true = None
        x, p_true, q_true = self.get_x(i, idx)
        
        # Raw target with both node-level and graph-level labels
        raw_y = torch.from_numpy(np.load(os.path.join(self.final_root, f"target_{i}.npy"))).float()

        # Node-level labels: 0/1 per–node target array
        y = raw_y[:-1]
        # Graph-level labels: 0 - no attack present, 1 - an attack took place
        y_graph = raw_y[-1]
        
        return Data(x=x, edge_index=self.edge_index, edge_attr=self.edge_attr, y=y, y_graph=y_graph, p_true=p_true, q_true=q_true)


# The PyG dataset class for temporal models
class FDIADatasetTemporal(FDIADatasetBase):
    def get_x(self, i, idx):
        # Logic: the timestamp with ID=idx is the sample being evaluated but for the sake of 
        # temporal-operator support, self.seq_length-1 of previous timestamps is loaded for x as well
        # The target will represent only the timestamp with ID=idx

        # Create a holder for the timestamps and load the most recent timestamp
        x = torch.zeros(self.seq_length, self.num_nodes, 4) # 4 elements assumed (P,Q,V,Theta)
        x[-1] = torch.from_numpy(np.load(os.path.join(self.final_root, f"X_{i}.npy"))).float()

        # Safely load in the rest of the timestamps
        current_sample = idx
        for t in range(self.seq_length-1, 0, -1):
            current_sample -= 1
            if current_sample >= 0:
                # Save the past timestamp
                x[t-1] = torch.from_numpy(np.load(os.path.join(self.final_root, f"X_{self.indices[current_sample]}.npy"))).float()

            else:
                # Clone the last existing timestamp if there is not timestamp under such ID 
                x[t-1] = x[t].clone()

        # Handle the true P and Q (P,Q,V,Theta order is assumed)
        p_true = None
        q_true = None
        if( self.include_PQ_true ):
            pq = torch.from_numpy(np.load(os.path.join(self.init_root, f"X_{i}.npy"))).float()
            p_true = pq[:, 0]
            q_true = pq[:, 1]

        # Clip V and Theta
        x = x[:, :, :self.in_channels]

        # Combine the timestamps (num_nodes, sequence_length, in_channels)
        x = x.permute(1, 0, 2).contiguous()
        
        return x, p_true, q_true
     

# The PyG dataset class for regular models
class FDIADatasetRegular(FDIADatasetBase):
    def get_x(self, i, idx):
        # Load x
        x = torch.from_numpy(np.load(os.path.join(self.final_root, f"X_{i}.npy"))).float()
        
        # Handle the true P and Q (P,Q,V,Theta order is assumed)
        p_true = None
        q_true = None
        if( self.include_PQ_true ):
            pq = torch.from_numpy(np.load(os.path.join(self.init_root, f"X_{i}.npy"))).float()
            p_true = pq[:, 0]
            q_true = pq[:, 1]


        # Clip V and theta
        x = x[:, :self.in_channels]
         
        return x, p_true, q_true
