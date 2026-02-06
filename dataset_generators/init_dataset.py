import pandapower as pp
import pandapower.networks as pn
from pandapower.estimation import estimate
from pandapower.create import create_measurement
import pandapower.topology as pptop
import networkx as nx
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import itertools

config = {
       'num_nodes': 300,
       'init_dataset_path': "../init_datasetIEEE300",
       'final_dataset_path': "../final_datasetIEEE300",
       
       'generate_S': False,
       }

if config["num_nodes"] == 14:
    config['net_template'] = pn.case14()
elif config["num_nodes"] == 118:
    config['net_template'] = pn.case118()
elif config["num_nodes"] == 300:
    config['net_template'] = pn.case300()
else:
    raise IndexError("Incorrect config['num_nodes'] provided")

"""
Each transmission line or branch connects two buses:
    A “from” bus (start node)
    A “to” bus (end node)

Bus - any point where components connect electrically.

Active load - energy converted into useful work like motion, light, or heat. 

Reactive load - energy stored and released by inductors or capacitors
Doesn't do useful work, but is essential for voltage stability.

Together, these loads determine the apparent power (S)
"""

# TODO: delete after debugging is fully complete.
import sys

# Surpress the warnings:
import logging
import warnings

logging.getLogger("pandapower").setLevel(logging.WARNING)
logging.getLogger().setLevel(logging.INFO)
warnings.filterwarnings(
    "ignore",
    message="invalid value encountered in divide",
    module="pandapower.pypower.dIbr_dV"
)
warnings.filterwarnings("ignore", category=RuntimeWarning)

def scalerGenerator():
    # -- Scaler generation --
    import pandas as pd
    import glob
    from sklearn.preprocessing import StandardScaler  # or MinMaxScaler
    
    # Load & concat
    # Summer months(Jun, Jul, Aug) in 2024 NYISO are picked
    files = glob.glob("./csv/*.csv")
    dfs = []
    for fn in files:
        # assume each CSV has columns ["Time Stamp","Load"]
        df = pd.read_csv(fn, parse_dates=["Time Stamp"], index_col="Time Stamp")
        dfs.append(df)
    
    full = pd.concat(dfs).sort_index()
    full = full[~full.index.duplicated()]
    
    # Resample to 1-min and interpolate
    #    this will create every minute from start to end
    full_1min = full.resample("1T").interpolate(method="time")
    
    # Fit the scaler
    loads = full_1min["Load"].values.reshape(-1, 1)
    scaler = StandardScaler().fit(loads)
    
    # Normalize the loads
    norm_vec = scaler.transform(loads).ravel()
    
    # Save the final vector
    np.save("S.npy", norm_vec)

# -- Initial Configurations --
# Scaling coefficients
k = 0.1
sigma_s=0.03
# Noise coefficient
sigma_n = 0.01
# Generate new S
if(config["generate_S"]):
    scalerGenerator()
    print("New S has been generated")
# Scaling vector
S = np.load("S.npy")

def run_psse(net, z, sigma_n, nodelist):
    # Clear old measurements
    net.measurement = net.measurement.iloc[0:0]

    # Load measurements
    for idx, bus in enumerate(nodelist):
        p, q, vm, va = z[idx]
        create_measurement(net, "p", "bus", p, std_dev=abs(p)*sigma_n, element=bus)
        create_measurement(net, "q", "bus", q, std_dev=abs(q)*sigma_n, element=bus)
        create_measurement(net, "v", "bus", vm, std_dev=abs(vm)*sigma_n, element=bus)
        create_measurement(net, "va", "bus", va, std_dev=abs(va)*sigma_n, element=bus)

    # Run WLS estimation
    # If it doesn't converge, skip this timestep
    try:
        estimate(
            net,
            algorithm="wls",
            init="flat",
            tolerance=1e-6,
            maximum_iterations=20,
            calculate_voltage_angles=True
        )
    except Exception as e:
        #print(f"The estimation didn't converge! {e}")
        return None

    # Build estimated feature matrix    
    cols = ["p_mw", "q_mvar", "vm_pu", "va_degree"]
    # reindex the estimator result to exactly nodelist (will insert NaNs for missing buses)
    est = net.res_bus_est.reindex(nodelist)
    # reindex the full power‐flow result
    pf  = net.res_bus.reindex(nodelist)
    # fill any NaNs in est with the pf values
    filled = est.fillna(pf)
    # now every bus is present, in order
    x = filled[cols].values   # shape (len(nodelist), 4)

    return x

# Function for a single time-step generation
def generate(net, S_t, G, nodelist, originals):
    # Generate the scale factor
    all_buses = np.unique(np.concatenate([originals["load_buses"], originals["gen_buses"]]))
    sfbus = np.random.normal(1 + k*S_t, sigma_s, size=len(all_buses))
    # Bound sf within 0.7 and 1.3
    sfbus = np.clip(sfbus, 0.7, 1.3)
    bus2sf = dict(zip(all_buses, sfbus))
    

    # Scale the buses and generator
    load_sf = [bus2sf[b] for b in originals["load_buses"]]
    net.load["p_mw"]  = originals["base_load_p"] * load_sf
    net.load["q_mvar"]= originals["base_load_q"] * load_sf
    
    gen_sf = [bus2sf[b] for b in originals["gen_buses"]]
    net.gen["p_mw"]  = originals["base_gen_p"] * gen_sf
    
    #pp.diagnostic(net, report_style="detailed", warnings_only=False)
    
    # Run the AC powerflow algorithm
    # If it doesn't converge, skip this timestep
    try:
        pp.runpp(net, init="flat", max_iteration=25, tolerance_mva=1e-6)
    except Exception as e:
        #print(f"The AC pf didn't converge! {e}")
        return None, None

    # Copy bus‐measurements into node attributes
    for b in G.nodes():
        r = net.res_bus.loc[b]
        G.nodes[b].update({
            "p_mw":    r["p_mw"],
            "q_mvar":  r["q_mvar"],
            "vm_pu":   r["vm_pu"],
            "va_degree": r["va_degree"]
        })
    
    # Build the measurement matrix; shape: [N, 4]
    attrs = ["p_mw","q_mvar","vm_pu","va_degree"]
    z = np.vstack([
        [ G.nodes[n][k] for k in attrs ]
        for n in nodelist
    ])

    # Add 1% relative uniform noise 
    z = np.random.normal(loc=z, scale=abs(z * sigma_n))
    
    # Get estimated state
    x = run_psse(net, z, sigma_n, nodelist)

    return z, x



def worker(t, G, nodelist):
    # each worker builds its own IEEE-x net
    net = None
    if config["num_nodes"] == 14:
        net = pn.case14()
    elif config["num_nodes"] == 118:
        net = pn.case118()
    elif config["num_nodes"] == 300:
        net = pn.case300()
    else:
        raise IndexError("Incorrect config['num_nodes'] provided")
    
    # Copy generator, active and reactive powers to reuse them later
    originals = {
        "base_load_p": net.load["p_mw"].values.copy(),
        "base_load_q": net.load["q_mvar"].values.copy(),
        "base_gen_p": net.gen ["p_mw"].values.copy(),
        "load_buses": net.load["bus"].values,
        "gen_buses": net.gen ["bus"].values
    }
    
    # Run the AC powerflow algorithm on the plain net
    pp.runpp(net)
    
    # Generate samples
    z, x = generate(net, S[t], G, nodelist, originals)
    if z is None or x is None:
        return None
    return z, x


# # # # # # # # # # # #
# ---- Main code ---- #
# # # # # # # # # # # #
# -- Select network --
net = config["net_template"]

# -- Run the AC powerflow algorithm to generate the Y bus --
pp.runpp(net)

# -- Extract the Ybus graph representation --
Ybus = net._ppc['internal']['Ybus'].toarray()   # complex-valued
# Reorder rows/cols to match pandapower’s bus indexing
pd2ppc = net._pd2ppc_lookups['bus']
Ybus = Ybus[pd2ppc][:, pd2ppc]

W = np.abs(Ybus) # Get real values
np.fill_diagonal(W, 0) # Exclude node-wise self-looping

# Extract sparse edges
rows, cols = np.nonzero(W)
edge_indices = np.vstack([rows, cols])          # shape [2, E]
weights = W[rows, cols]                   # shape [E]

# -- Save the net structure as edge indices and correpsonding weights  --
np.save(f"{config['init_dataset_path']}/edge_indices", edge_indices)
np.save(f"{config['final_dataset_path']}/edge_indices", edge_indices)

np.save(f"{config['init_dataset_path']}/weights", weights)
np.save(f"{config['final_dataset_path']}/weights", weights)

# -- Turn the net into a graph --
G = pptop.create_nxgraph(
    net,
    respect_switches=False,
    include_impedances=True,
    calc_branch_impedances=True,
    branch_impedance_unit="ohm"
)

# -- Sort the nodes to make sure node-order is consistent --
nodelist = sorted(G.nodes())

# -- Extract the weighted adjacency matrix -- 
W_mat = nx.to_numpy_array(G, nodelist=nodelist, weight="z_ohm")

# -- Collect direct neighbors of each node for the future use of BFS --
neighbors = [
        list(np.nonzero(W_mat[i] != 0)[0])
        for i in range(W_mat.shape[0])
    ]

# -- Save direct neighbors of each node --
# (Saved as an object because of inconsistent neighbors[:, 1].shape)
np.save(f"{config['init_dataset_path']}/neighbors", np.array(neighbors, dtype=object))

# -- For L timesteps, generate a sample --
if __name__ == "__main__":
    idx = 1
    with ProcessPoolExecutor(max_workers=2) as exe:
        # map ensures all samples are processed in parallel
        for result in exe.map(worker, range(len(S)), itertools.repeat(G), itertools.repeat(nodelist) ):
            if result is None:
                continue
            z, x = result
            
            # Save the converged sample
            np.save(f"{config['init_dataset_path']}/Z_{idx}.npy", z)
            np.save(f"{config['init_dataset_path']}/X_{idx}.npy", x)
            idx += 1
    
    print(f"Done. Saved {idx-1} samples.")

    
