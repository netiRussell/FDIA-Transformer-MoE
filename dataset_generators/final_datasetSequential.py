import numpy as np
import torch
import warnings
import pandapower as pp
import pandapower.networks as pn
import pandapower.topology as pptop
from pandapower.estimation import estimate
from pandapower.create import create_measurement
import pandas as pd
import random
import os
import glob
from collections import deque
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import networkx as nx

# Implemented functions
from functions import saveNetwork, load_honest, load_tobeAttacked, selectDevice, seed_everything

# Limit the GPU usage to 70%
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.70, device=0)

"""
    Z is the bus measurement matrix
    X is the bus state (modified and then passed to PSSE for Ao, or just modified for other FDIAs)

    This code runs calculations with the following units
        P: MW
        Q: MVAr
        V: p.u.
        theta: degrees
    The output is then converted into the p.u. and rad
        P: p.u.
        Q: p.u.
        V: p.u.
        theta: radians
"""

# # # # # # # # # # # # # #  #
# ---- Global variables ---- #
# # # # # # # # # # # # # #  #

# Avoid scientific notation
torch.set_printoptions(sci_mode=False)

# Global Config
dataset_config = {
    "num_nodes": 300,
    "standardize_data": False,
    "show_tsne": True,
    
    "min_subset_range": 100,
    "max_subset_range": 500,
}

# Automatically adjust global config
if dataset_config["num_nodes"] == 14:
    dataset_config["max_timesteps"] = 44636+1
    dataset_config["tau_outliner"] = 0.9
    dataset_config["r_min"] = 2
    dataset_config["r_max"] = 3
    dataset_config["net_template"] = pn.case14()
    dataset_config["init_dataset_path"] = "../init_datasetIEEE14"
    dataset_config["final_dataset_path"] = "../final_datasetIEEE14"
elif dataset_config["num_nodes"] == 118:
    dataset_config["max_timesteps"] = 44636+1
    dataset_config["tau_outliner"] = 3.8
    dataset_config["r_min"] = 3
    dataset_config["r_max"] = 4
    dataset_config["net_template"] = pn.case118()
    dataset_config["init_dataset_path"] = "../init_datasetIEEE118"
    dataset_config["final_dataset_path"] = "../final_datasetIEEE118"
elif dataset_config["num_nodes"] == 300:
    dataset_config["max_timesteps"] = 44635+1 # 1 sample didn't converge in the init_dataset.py file
    dataset_config["tau_outliner"] = 10.7
    dataset_config["r_min"] = 6
    dataset_config["r_max"] = 8
    dataset_config["net_template"] = pn.case300()
    dataset_config["init_dataset_path"] = "../init_datasetIEEE300"
    dataset_config["final_dataset_path"] = "../final_datasetIEEE300"

dataset_config["G"] = pptop.create_nxgraph(dataset_config["net_template"], respect_switches=False, include_impedances=False)
    
# -- Create a mask of non-attackable buses --
# Consider all buses
all_buses = set(dataset_config["net_template"].bus.index)

# Find generator buses
#    include all synchronous gens, static gens, and the external grid (slack)
gen_buses = set()
if hasattr(dataset_config["net_template"], "gen"):
    gen_buses |= set(dataset_config["net_template"].gen.bus.values)
if hasattr(dataset_config["net_template"], "sgen"):
    gen_buses |= set(dataset_config["net_template"].sgen.bus.values)
if hasattr(dataset_config["net_template"], "ext_grid"):
    gen_buses |= set(dataset_config["net_template"].ext_grid.bus.values)

# Find buses with some injections
inj_buses = set()
for attr in ("load", "shunt", "gen", "sgen", "ext_grid"):
    if hasattr(dataset_config["net_template"], attr):
        inj_buses |= set(getattr(dataset_config["net_template"], attr).bus.values)

# Find zero-injection buses: complement of buses with some injections
zero_inj_buses = all_buses - inj_buses

# Create a mask where 0-injection and generator buses are included
irrelevant_buses = gen_buses | zero_inj_buses


# Hyperparameters for Ao
SIGMA_N = 0.005       # initial disturbance variance
LAMBDA_Z = 1.0        # weight for measurement loss
LAMBDA_X = 1.0        # weight for state loss
ETA = 0.005           # learning rate for optimizer
EPOCHS = 1000         # number of attack optimization epochs
TAU_FREQ = 1.0        # attack frequency threshold
TAU_LOSS = 0.1        # attack quality (loss) threshold
R_MIN = dataset_config["r_min"]  # minimum attack radius for 2:IEEE14, 3:IEEE118, 6:IEEE300
R_MAX = dataset_config["r_max"]  # maximum attack radius for 3:IEEE14, 4:IEEE118, 8:IEEE300
SENSOR_SIGMA = 0.01   # matches the sigma used in the init_dataset
TAU_OUTLINER = dataset_config["tau_outliner"]
MAX_REL_CHANGE = 0.50 # 50% max relative change for all FDIAs
device = selectDevice()


# # # # # # # # # # # #
# ---- Functions ---- #
# # # # # # # # # # # #

def get_attack_surface(entry_bus, radius):
    lengths = nx.single_source_shortest_path_length(
        dataset_config["G"],
        entry_bus,
        cutoff=radius
    )

    attacked_buses = list(lengths.keys())

    T_x = np.array(
        [b for b in attacked_buses if b not in irrelevant_buses],
        dtype=int
    )

    if len(T_x) < R_MIN:
        return None

    return T_x


def build_valid_attack_surfaces():
    valid = []

    for p in range(dataset_config["num_nodes"]):
        for r in range(R_MIN, R_MAX + 1):
            T_x = get_attack_surface(p, r)
            if T_x is not None:
                valid.append((p, r, T_x))

    total = dataset_config["num_nodes"] * (R_MAX - R_MIN + 1)
    print(f"Valid attack surfaces: {len(valid)} / {total}")

    if not valid:
        raise RuntimeError(
            "No valid attack surfaces exist. Check irrelevant_buses, R_MIN/R_MAX, and topology."
        )

    return valid


VALID_ATTACK_SURFACES = build_valid_attack_surfaces()


def sample_attack_surface():
    idx = np.random.randint(0, len(VALID_ATTACK_SURFACES))
    _, _, T_x = VALID_ATTACK_SURFACES[idx]
    return T_x.copy()


def load_Z_and_mask(t_load, T_x):
    try:
        Z = np.load(f"{dataset_config['init_dataset_path']}/Z_{t_load}.npy")
    except FileNotFoundError:
        return None, None

    mask = np.full(dataset_config["num_nodes"], False, dtype=bool)
    mask[T_x] = True

    return Z, mask


BASE_MVA = float(dataset_config["net_template"].sn_mva)
def to_dataset_units(A, base_mva=BASE_MVA):
    """
    Converts from pandapower-style units:
        [p_mw, q_mvar, vm_pu, va_degree]

    to final dataset units:
        [p_pu, q_pu, vm_pu, va_rad]
    """
    B = np.asarray(A, dtype=float).copy()

    B[:, 0] = B[:, 0] / base_mva # MW -> p.u.
    B[:, 1] = B[:, 1] / base_mva # MVAr -> p.u.
    B[:, 2] = B[:, 2] # voltage is already in p.u.
    B[:, 3] = np.deg2rad(B[:, 3]) # degrees -> radians

    return B

# T-SNE visualization
def tsne(files, num_nodes, title):
    print(f"Running t-SNE on {len(files)} samples...")

    tsneX = TSNE(
        n_components=2,
        perplexity=50,
        learning_rate=200,
        early_exaggeration=5,
        max_iter=1000,
        init='pca',
    )

    # (n_samples, num_nodes*num_features) – flatten each grid
    x_dims = np.load(files[0]).shape[1]
    X = np.zeros((len(files), num_nodes * x_dims), dtype=float)

    for idx, fp in enumerate(files):
        """
        if idx % 10000 == 0:
            print(f"[t-SNE] loading samples... {idx}: {fp}")
        """
        arr = np.load(fp)          # shape (num_nodes, 4)
        X[idx] = arr.reshape(-1)   # flatten to (num_nodes*4,)

    print("Preparing T-SNE embedding...")
    with threadpool_limits(limits=4):
        X_embedded = tsneX.fit_transform(X)
    print(f"TSNE shape: {X_embedded.shape}")

    # Plot
    plt.figure(figsize=(8, 8))
    plt.scatter(
        X_embedded[:, 0],
        X_embedded[:, 1],
        s=5,
        alpha=0.7,
    )
    plt.title(title)
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.grid(False)
    plt.show()

# Ensure that |attacked - original| <= max_rel * max(|original|, floor) to avoid severe outliers
def clip_relative(original, attacked, max_rel=MAX_REL_CHANGE, floor=1.0):
    delta = attacked - original
    scale = np.maximum(np.abs(original), floor)
    rel = np.abs(delta) / scale
    mask = rel > max_rel
    if np.any(mask):
        attacked[mask] = original[mask] + np.sign(delta[mask]) * max_rel * scale[mask]
    return attacked


# Utility: map complex state to net measurements
def measurement_model(x_complex, Ybus, baseMVA):
    # Compute complex power injection S = V * conj(I) = V * conj(Ybus @ V)
    S = x_complex * torch.conj(Ybus @ x_complex)
    
    # Extract real and imaginary parts
    P = -S.real.float()*baseMVA      # active‐power injections
    Q = -S.imag.float()*baseMVA      # reactive‐power injections
    
    # Direct measurements
    V_mag = torch.abs(x_complex).float()
    angle_rad = torch.angle(x_complex).float()
    
    # Convert angle to degrees
    angle_deg = angle_rad * (180.0 / torch.pi)
    
    # Extract bus measurements: p_mw, q_mvar, vm_pu, va_degree
    return torch.stack([P, Q, V_mag, angle_deg], dim=1)  # (n,4)

def _safe_std(value, rel_sigma, floor):
    return max( abs(float(value))*rel_sigma, floor )
    
def run_psse(net, z, sigma_n, nodelist):
    # Clear old measurements
    net.measurement = net.measurement.iloc[0:0].copy()

    # Load measurements
    for idx, bus in enumerate(nodelist):
        p, q, vm, va = map(float, z[idx])
        create_measurement(net, "p", "bus", p, std_dev=_safe_std(p, sigma_n, 1e-4), element=bus)
        create_measurement(net, "q", "bus", q, std_dev=_safe_std(q, sigma_n, 1e-4), element=bus)
        create_measurement(net, "v", "bus", vm, std_dev=_safe_std(vm, sigma_n, 1e-4), element=bus)
        create_measurement(net, "va", "bus", va, std_dev=_safe_std(va, sigma_n, 1e-4), element=bus)

    # Run WLS estimation, if it doesn't converge => return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.SettingWithCopyWarning)
            success_status = estimate(
                net,
                algorithm="wls",
                init="flat",
                tolerance=1e-6,
                maximum_iterations=20,
            )
    except Exception as e:
        #print(f"[ERROR!]: The estimation didn't converge! {e}")
        return None
    
    if not success_status:
        return None
    
    if not hasattr(net, "res_bus_est"):
        return None

    # Build estimated feature matrix    
    cols = ["p_mw", "q_mvar", "vm_pu", "va_degree"]
    
    # reindex the estimator result to exactly nodelist (will insert NaNs for missing buses)
    est = net.res_bus_est.reindex(nodelist)
    
    if(est[cols].isna().any().any()):
        return None
    
    return est[cols].to_numpy(dtype=float)


class Attacker_Ao:
    def __init__(self, Ybus, baseMVA, mu_pq, cov_inv):
        self.Ybus = Ybus
        self.baseMVA = baseMVA
        self.mu_pq = torch.as_tensor(mu_pq, dtype=torch.float32, device=device) 
        self.cov_inv = torch.as_tensor(cov_inv, dtype=torch.float32, device=device)
    

    def attack(self, z0, x_hat_phasor, V, th, T_x):
        # Number of nodes
        n = len(x_hat_phasor)
        
        # Add noise to both V and th
        V_noise = np.random.normal(0, SIGMA_N, size=V[T_x].shape)
        th_noise = np.random.normal(0, SIGMA_N, size=th[T_x].shape)
        V[T_x] += V_noise
        th[T_x] += th_noise 
        
        # Turn honest variables into torch variables:
        z0_t     = torch.tensor(z0, dtype=torch.float32, device=device)
        x_hat_t  = torch.tensor(x_hat_phasor,
                        dtype=torch.complex64,
                        device=device,
                        requires_grad=False)
        
        # Turn V and th to torch tensors:
        V = torch.nn.Parameter(torch.from_numpy(V).float().to(device))
        th = torch.nn.Parameter(torch.from_numpy(th).float().to(device))

        # Clamp V and Theta
        with torch.no_grad():
            V.clamp_(0.9, 1.1)
            th.clamp_(-np.pi, np.pi)
        
        # Define optimizer and loss
        optimizer = torch.optim.Adam([V, th], lr=ETA)
        loss = None
        
        # Define masks for T_x
        attacked = torch.zeros(n, dtype=torch.bool, device=device)
        attacked[T_x] = True
        keep = ~attacked  # non-attacked buses
        
        # Stealth hyperparams
        EPS_KEEP   = 1e-4        # RMSE threshold on non-attacked
        BUDGET_REL = 0.10  # [NOTE] - different from tha paper where 3% cap on |Δ(P,Q)|_∞ at attacked is used
        CHI2_CUT   = 11.83       # ~99.7% for df=2 (Mahalanobis gate)

        # Minimize loss from L = LAMBDA_Z * Lz - LAMBDA_Z * Lx
        for epoch in range(EPOCHS):
            # The goal of this training is to find a new x̃ that:
            #   Maximally corrupts the measurements in Tₓ (the attacked nodes),
            #   While keeping the measurements outside Tₓ (i.e. all i∉Tₓ) as close as possible to the originals.
            
            optimizer.zero_grad()
        
            # Build phasors and analytic measurements
            x_complex = V * torch.exp(1j * th)
            za = measurement_model(x_complex, self.Ybus, self.baseMVA)
            z0_mat = z0_t.view(n, 4)   # reshape honest z
            
            # Lz: RMSE on NON-ATTACKED sensors
            e_keep = za[keep] - z0_mat[keep]
            Lz = torch.sqrt(torch.mean(e_keep**2) + 1e-12) 
            
            # Lx: MAE on ATTACKED states
            Lx = torch.mean(torch.abs(x_complex[attacked] - x_hat_t[attacked]))
            
            # Total loss
            L = LAMBDA_Z * Lz - LAMBDA_X * Lx
            L.backward()
            
            # zero out grads in the non-attacked nodes
            V.grad  *= attacked.float()
            th.grad *= attacked.float()
            
            # Update parameters based on the gradients (only nodes from T_x == 1 have influence)
            # and Clamp into [0.9,1.1] and [−pi, pi]
            optimizer.step()
            with torch.no_grad():
                V.clamp_(0.9, 1.1)
                th.clamp_(-np.pi, np.pi)            

            loss = L.item()
            
            # Trivial early-stop to follow the paper
            if loss <= TAU_LOSS:
                break
        
        # Outliner gate
        #print(f"Loss: {loss}, Status: {loss <= TAU_OUTLINER}")
        if( loss > TAU_OUTLINER ):
            #print(f"Current sample is an outliner. Loss: {loss}")
            return None, None
        
        # Compute complex state variable
        x_c_opt = V * torch.exp(1j * th)
        #x_c_opt = (V * torch.exp(1j*th)).detach().cpu()
        
        # Get new Z
        za_opt = measurement_model(x_c_opt, self.Ybus, self.baseMVA)
        
        return za_opt.detach().cpu().numpy(), loss

# Generate function per timestep
def step_Ao( attacker, z0, x_hat, net, t):   
    # Number of buses
    n = x_hat.shape[0]
    z0_mat = z0.reshape(n, 4)      # original honest measurements
    z0_pq  = z0_mat[:, :2].copy()  # original P,Q only
    
    # Initialize V and th
    V = abs(x_hat[:, 2])
    th = x_hat[:, 3] * np.pi/180
    
    # Compute x_phasor
    x_hat_phasor = V * np.exp(1j * th)
    
    # Info required for an attack
    T_x = sample_attack_surface()
    
    # Attack attempt
    z, loss = attacker.attack(z0, x_hat_phasor, V, th, T_x)
    if( loss is None ):
        return None, None, None
    
    # Build a length-n vector of 0/1 labels 
    y = np.zeros_like(x_hat_phasor, dtype=int)
    y[T_x] = 1

    # Reshape z_out to (n,4)
    z = z.reshape((len(x_hat_phasor), 4))
    
    # Keep all non-target measurements honest
    target_mask = np.zeros(n, dtype=bool)
    target_mask[T_x] = True
    z[~target_mask] = z0_mat[~target_mask]

    # Keep V and Theta unchanged
    z[:, 2:] = z0_mat[:, 2:]

    # Build a nodelist matching the order of your z vector
    # e.g., in IEEE300 it's just [0, 1, 2, ..., 299]
    nodelist = list(range(len(x_hat_phasor)))

    # Estimated X is not utilized later on
    """
    # Run the WLSE estimation 
    x_est = run_psse(net, z, SENSOR_SIGMA, nodelist)
    
    # run_psse returns None if it didn’t converge
    if( x_est is None ):
        return None, None, None

    return z, x_est, y
    """
        
    return z, None, y


def worker_Ao(t, attacker, net, mu, cov_inv):
    # Input holders
    try:
        z0 = np.load(f"{dataset_config['init_dataset_path']}/Z_{t}.npy")
        x_hat = np.load(f"{dataset_config['init_dataset_path']}/X_{t}.npy")
    except FileNotFoundError:
        return None 
    
    # Flatten z0 for future calculations
    z0 = z0.flatten()
    
    # Compute Z and X
    z_att, x_est, y = step_Ao(attacker, z0, x_hat, net, t)
    if( y is None ):
        return None
    
    # Save current attacked sample
    # Use measurements just like all the other FDIAs
    np.save(f'{dataset_config["final_dataset_path"]}/X_{t}.npy', to_dataset_units(z_att))
        
    # Estimated X
    #np.save(f'{dataset_config["final_dataset_path"]}/Xest_{t}.npy', x_est)
    
    # Attach "attacked" graph-level flag to the target
    y = np.concatenate([y, [1]])
    np.save(f'{dataset_config["final_dataset_path"]}/target_{t}.npy', y)
    
    return t


def generate_Ao(t, mu, cov_inv):
    # Generate Ybus and base unit of measurements from the current network
    if dataset_config["num_nodes"] == 14:
        net = pn.case14()
    elif dataset_config["num_nodes"] == 118:
        net = pn.case118()
    elif dataset_config["num_nodes"] == 300:
        net = pn.case300()
    pp.runpp(net)                              # just to build net._ppc
    
    Y_ppc = net._ppc['internal']['Ybus'].toarray()
    pd2ppc = net._pd2ppc_lookups['bus']        # map: pandapower index -> ppc index
    Y_aligned = Y_ppc[pd2ppc][:, pd2ppc]       # reindex Ybus into pandapower order
    
    Ybus = torch.tensor(Y_aligned, dtype=torch.complex64, device=device)
    baseMVA = net.sn_mva

    # Initialize the attacker with the Ybus and the unit computed
    attacker = Attacker_Ao(Ybus, baseMVA, mu, cov_inv)
    
    # Parallel generation
    # [WARNING] there is a chance of a time step not converging; in this case, the time step is marked as disregarded
    status = None
    
    # Attempt multiple times before giving up
    patience_counter = 0
    while( status is None ):
        if( patience_counter >= 8 ):
            return False
        
        # Next attempt
        status = worker_Ao(t, attacker, net, mu, cov_inv)
        patience_counter += 1
    return True

def generate_Ad(t, mu, cov_sam):
    # Load a node features and a mask with the buses to be attacked marked as True
    # If Z is None => no set of attacked busses passes the "len(T_x) < minimal therhsold"
    T_x = sample_attack_surface()
    Z, mask = load_Z_and_mask(t, T_x)

    if(Z is None):
        return False
    
    # - Ad attack -
    idx = np.where(mask)[0]

    for b in idx:
        # Sample jointly with a 2-D Gaussian per attacked bus
        x = np.random.multivariate_normal(mean=mu[b], cov=cov_sam[b], check_valid='raise')
        # Save
        Z[b, :2] = x
  
    # Generate target(expected output) for multi-label supervised learning
    target = np.concatenate([mask.astype(int), [1]])
  
    # Save the modified files
    saveNetwork(to_dataset_units(Z), target, t, dataset_config["final_dataset_path"])
    
    return True


def generate_As(t):
    # Load a node features and a mask with the buses to be attacked marked as True
    # If Z is None => no set of attacked busses passes the "len(T_x) < minimal therhsold"
    T_x = sample_attack_surface()
    Z, mask = load_Z_and_mask(t, T_x)

    if(Z is None):
        return False

        
    # - As data subset -
    # Apply the scale-based attack on the marked buses
    scales = np.random.uniform(0.9, 1.1, size=mask.sum())
    Z[mask, :2] = Z[mask, :2] * scales[:, None]
  
    # Generate target(expected output) for multi-label supervised learning
    target = np.concatenate([mask.astype(int), [1]])
  
    # Save the modified files
    saveNetwork(to_dataset_units(Z), target, t, dataset_config["final_dataset_path"])
    
    return True


def generate_Ar(t):
    tau = 4

    if t - tau < 1:
        return False

    T_x = sample_attack_surface()

    Z, mask = load_Z_and_mask(t, T_x)
    Z_tau, _ = load_Z_and_mask(t - tau, T_x)

    if Z is None or Z_tau is None:
        return False 

    # - Ar data subset -
    # Apply the data replay based attack on the marked buses
    Z[mask, :2] = Z_tau[mask, :2]
  
    # Generate target(expected output) for multi-label supervised learning
    target = np.concatenate([mask.astype(int), [1]])
  
    # Save the modified files
    saveNetwork(to_dataset_units(Z), target, t, dataset_config["final_dataset_path"])
    
    return True


def generate_honest(t):
    # Load a node features and a mask filled with False values
    Z, mask = load_honest(t, dataset_config["num_nodes"], dataset_config["init_dataset_path"])
    if(Z is None):
        return False
  
    # Generate target(expected output) for multi-label supervised learning
    target = np.concatenate([mask.astype(int), [0]])
  
    # Save the modified files
    saveNetwork(to_dataset_units(Z), target, t, dataset_config["final_dataset_path"])

    return True




# # # # # # # # # # # #
# ---- Main code ---- #
# # # # # # # # # # # #

"""
The data(44635 samples) is splt into:
    Training: ~67% = 23'040
        - 11'520 healthy (50%)
        - 5'760 Ao      (25%)
        - 0 Ar
        - 0 As
        - 5'760 Ad      (25%)
        
    Validation: ~17% = 5'760
        - 2'880 healthy (50%)
        - 1'440 Ao      (25%)
        - 0 Ar
        - 0 As
        - 1'440 Ad      (25%)
    
    Test: ~17% = 5'760
        - 2'880 healthy (50%)
        - 720 Ao        (12.5%)
        - 720 Ar        (12.5%)
        - 720 As        (12.5%)
        - 720 Ad        (12.5%)
"""

# Define functions to be executed asynchronously
def async_Ao(t, mu, cov_inv):
    status = generate_Ao(t, mu, cov_inv)
    return t, status

def async_Ad(t, mu, cov_sam):
    status = generate_Ad(t, mu, cov_sam)
    return t, status

def async_As(t):
    status = generate_As(t)
    return t, status

def async_Ar(t):
    status = generate_Ar(t)
    return t, status

if __name__ == '__main__':
    # Enable reproducibility
    seed_everything(123)
    
    # Libraries for the parallelism
    import multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    
    # -- Prepare splits and initialize holder variables --
    # List containing time steps that never converged (source: Ao)
    # The idea: during the training of temporal-based models, the previous state is looked up in 
    # this list to ensure the timestep exist in the final dataset. If it doesnt, continue decrementing
    disregarded_t = set()
    
    # The map for the sets to stay consistent with the layout
    # [0] = training, [1] = validation, [2] = test
    dataset_map = np.array([set(), set(), set()])

    # The map that represents the type of each timestamp
    # -1 - The timestamp is dismissed
    # 0  - Benign
    # 1  - Ao
    # 2  - Ad
    # 3  - As
    # 4  - Ar
    datatype_map = np.full(dataset_config["max_timesteps"], -1, dtype=np.int16)
    
    # Split data beforehand
    subsets_split = deque()
    cur_t = 1
    last_t = dataset_config["max_timesteps"] - 1
    
    while cur_t <= last_t:
        subset_len = random.randint(
            dataset_config["min_subset_range"],
            dataset_config["max_subset_range"]
        )
        end_t = min(cur_t + subset_len - 1, last_t)
        subsets_split.append([cur_t, end_t])
        cur_t = end_t + 1
    
    subsets_split = list(subsets_split) # turn into list to shuffle
    random.shuffle(subsets_split)
    subsets_split = deque(subsets_split)
    

    # -- Function for healthy samples generation --
    def generateHonest_wrapper(boundary, set_id):
        counter = 0
        while(counter < boundary):
            if not subsets_split:
                raise RuntimeError("Ran out of timesteps while generating honest samples")
            min_t, max_t = subsets_split.pop()
            
            # Go over the subset
            t = min_t
            while t <= max_t and counter < boundary:
                if generate_honest(t):
                    dataset_map[set_id].add(t) # save the time step into the training set
                    datatype_map[t] = 0
                    counter += 1
                else:
                    disregarded_t.add(t) # dismiss the timestamp if it doesn't exist(probably didn't converge in the initial dataset)
                    print(f"Couldn't generate a healthy timestamp with ID = {t}")
                t += 1
            
            if(t <= max_t):
                subsets_split.append([t, max_t])
    

    # -- Function for attack generation --
    def generateFDIA(target_count, n_processes, async_func, set_id, attack_type, worker_args=()):
        produced = 0
    
        with mp.Pool(processes=n_processes) as pool:
            while produced < target_count:
                if not subsets_split:
                    raise RuntimeError("[ERROR] Ran out of timestep subsets")
    
                min_t, max_t = subsets_split.pop()
    
                while min_t <= max_t and produced < target_count:
                    n_steps = min( n_processes, max_t - min_t + 1, target_count - produced )
    
                    t_inputs = [(i, *worker_args) for i in range(min_t, min_t + n_steps)]
                    results = pool.starmap(async_func, t_inputs)
    
                    for t_done, status in results:
                        if status:
                            dataset_map[set_id].add(t_done)
                            datatype_map[t_done] = attack_type
                            produced += 1
                        else:
                            disregarded_t.add(t_done)
    
                    min_t += n_steps
    
                if min_t <= max_t:
                    subsets_split.append([min_t, max_t])
    
    # -- Generate honest samples (not-attacked) for training => set_id=0 --
    generateHonest_wrapper(11520, 0)
    
    # -- Save the unattacked samples from the training dataset for the standardization at the end --
    healthy_training_samples = dataset_map[0].copy()
    
    # -- Get per-bus mean and covariance for (P, Q, V, theta) --
    # Collect healthy files from the training set
    # Note: By this point, the map contains only healthy samples
    Z_files = []
    for i in healthy_training_samples:
        fn = f"{dataset_config['init_dataset_path']}/Z_{i}.npy"
        if not os.path.exists(fn):
            raise RuntimeError(f"{fn} missing")
        Z_files.append(fn)
    
    # Initialize using the first file to get number of buses and feature dimension
    A0 = np.load(Z_files[0]).astype(np.float64)   # shape (n, 4)
    n, d = A0.shape
    
    if d != 4:
        raise RuntimeError(f"Expected 4 features per bus, got {d}")
    
    mu_sum = np.zeros((n, d), dtype=np.float64)
    xx_sum = np.zeros((n, d, d), dtype=np.float64)
    m = 0 # number of timesteps
    
    for fn in Z_files:
        A = np.load(fn).astype(np.float64) # shape (n, 4)
    
        if A.shape != (n, d):
            raise RuntimeError(f"Inconsistent shape in {fn}: got {A.shape}, expected {(n, d)}")
    
        mu_sum += A
        xx_sum += A[:, :, None] * A[:, None, :] # outer product per bus -> (n,4,4)
        m += 1
    
    if m < 2:
        raise RuntimeError("Need at least 2 samples to compute sample covariance")
    
    # Per-bus mean: shape (n, 4)
    mu = mu_sum / m
    
    # Per-bus sample covariance: shape (n, 4, 4)
    cov_sam = (xx_sum - m * (mu[:, :, None] * mu[:, None, :])) / (m - 1)
    
    # Regularize covariance and build stable inverse
    eps = 1e-6
    cov_sam_reg = np.empty_like(cov_sam)
    cov_inv = np.empty_like(cov_sam)
    
    for j in range(n):
        w, V = np.linalg.eigh(cov_sam[j])
        w = np.clip(w, eps, None)
    
        cov_sam_reg[j] = V @ np.diag(w) @ V.T
        cov_inv[j] = V @ np.diag(1.0 / w) @ V.T
    
    mu_pq = mu[:, :2].copy()
    cov_pq = cov_sam_reg[:, :2, :2].copy()
    cov_inv_pq = np.empty_like(cov_pq)

    for j in range(n):
        w, V = np.linalg.eigh(cov_pq[j])
        w = np.clip(w, eps, None)
        cov_inv_pq[j] = V @ np.diag(1.0 / w) @ V.T
    
    print("\nPer-bus covarience and mean have been computed. Starting the Ao generation...")

    # -- Generate Ao => async_Ao, for Train dataset => set_id=0 --
    print("Generating Ao for the training set...")
    generateFDIA(5760, 20, async_Ao, 0, 1, (mu_pq, cov_inv_pq))

    # -- Generate Ad => async_Ad, for Training dataset => set_id=0 --
    print("Generating Ad for the training set...")
    generateFDIA(5760, 20, async_Ad, 0, 2, (mu_pq, cov_pq))
    
    # ! ---- Validation set ---- !
    # -- Generate honest samples (not-attacked) for validation => set_id=1 --
    generateHonest_wrapper(2880, 1)
    
    # -- Generate Ao => async_Ao, for Validation dataset => set_id=1 --
    print("Generating Ao for the validation set...")
    generateFDIA(1440, 20, async_Ao, 1, 1, (mu_pq, cov_inv_pq))

    # -- Generate Ad => async_Ad, for Validation dataset => set_id=1 --
    print("Generating Ad for the validation set...")
    generateFDIA(1440, 20, async_Ad, 1, 2, (mu_pq, cov_pq))   
    
    # ! ---- Test set ---- !
    # -- Generate honest samples (not-attacked) for test => set_id=2 --
    generateHonest_wrapper(2880, 2)
    
    # -- Generate Ao => async_Ao, for Testing dataset => set_id=2 --
    print("Generating Ao for the testing set...")
    generateFDIA(720, 20, async_Ao, 2, 1, (mu_pq, cov_inv_pq))
    
    # -- Generate Ad => async_Ad, for Test dataset => set_id=2 --
    print("Generating Ad for the test set...")
    generateFDIA(720, 20, async_Ad, 2, 2, (mu_pq, cov_pq))   

    # -- Generate As => async_As, for Test dataset => set_id=2 --
    print("Generating As for the test set...")
    generateFDIA(720, 20, async_As, 2, 3, ())
    
    # -- Generate Ar => async_Ar, for Test dataset => set_id=2 --
    print("Generating Ar for the test set...")
    generateFDIA(720, 20, async_Ar, 2, 4, ())
    
    # ! ---- Save the dataset map ---- ! 
    np.save(f"{dataset_config['final_dataset_path']}/dataset_map", dataset_map)

    # ! ---- Save the datatype map ---- ! 
    np.save(f"{dataset_config['final_dataset_path']}/datatype_map", datatype_map)
    
    # ! ---- Save the disregarded timesteps holder ---- ! 
    np.save(f"{dataset_config['final_dataset_path']}/disregarded_t", disregarded_t)
    
    # ! ---- Standardization ---- !
    root = f"{dataset_config['final_dataset_path']}"
    if( dataset_config["standardize_data"] ):
        # Load in the training dataset
        Z_list = []
        
        # Healthy samples only
        for i in healthy_training_samples:
            file_path = os.path.join(root, f"X_{i}.npy")
            if os.path.exists(file_path):  # check if file exists
                Z_list.append(file_path)
            else:
                raise RuntimeError(f"X_{i}.npy doesn't exist ->  dataset is corrupted")
    
        # Compute mean & std
        sumv = np.zeros(4); sumq = np.zeros(4); count = 0
        for fn in Z_list:
            A = np.load(fn)            # shape (n,4) = (P,Q,V,theta)
            sumv  += A.sum(axis=0)
            sumq += (A*A).sum(axis=0)
            count += A.shape[0]
        
        mean = sumv / count
        var  = sumq / count - mean**2
        std  = np.sqrt(var)
    
        print(f"Training dataset, mean0 = {mean[0]:.5f}, mean1 = {mean[1]:.5f},  std0 = {std[0]:.5f}, std1 = {std[1]:.5f}")

        # Load in all files:
        pattern = os.path.join(root, "X_*.npy")
        files = glob.glob(pattern)
    
        # Standardize each file
        for fn in files:
            arr = np.load(fn)
            arr = (arr - mean) / std
            base = os.path.basename(fn)
            np.save(os.path.join(root, base), arr)
    
    # T-SNE (Test)
    all_ids = list(dataset_map[2])
    all_files = [os.path.join(root, f"X_{idx}.npy") for idx in all_ids]
    if( dataset_config['show_tsne'] ):
        tsne(all_files, dataset_config["num_nodes"], "t-SNE Projection (post)")
        
    # Print out the number of disregarded time steps
    print(f"Disregarded time steps: {disregarded_t}")
    print(f"Number of disregarded time steps: {len(disregarded_t)}")
