import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

config = {
    "dataset_path": "final_datasetIEEE14",
    "max_num_timestamps": 44008,
    "visualize_datatype_map": True
}

# Check on the ranges
holder = np.full((config["max_num_timestamps"], 14, 4), np.nan)
for i in range(1, config["max_num_timestamps"]+1):
    try:
        holder[i-1] = np.load(f"./{config["dataset_path"]}/X_{i}.npy", mmap_mode='r')
    except:
        print(f"Couldn't load in {i}")

print("P max: ", np.nanmax(holder[:, :, 0]))
print("P mean: ", np.nanmean(holder[:, :, 0]))
print("P min: ", np.nanmin(holder[:, :, 0]))
print("Q max: ", np.nanmax(holder[:, :, 1]))
print("Q mean: ", np.nanmean(holder[:, :, 1]))
print("Q min: ", np.nanmin(holder[:, :, 1]))
print("V max: ", np.nanmax(holder[:, :, 2]))
print("V mean: ", np.nanmean(holder[:, :, 2]))
print("V min: ", np.nanmin(holder[:, :, 2]))
print("Theta max: ", np.nanmax(holder[:, :, 3]))
print("Theta mean: ", np.nanmean(holder[:, :, 3]))
print("Theta min: ", np.nanmin(holder[:, :, 3]))


# Optionally visualize the data type of the timestamps across the dataset(initial dataset doesn't have one)
if(config["visualize_datatype_map"]):
    # Prints
    datatype_map = np.load(f"./{config['dataset_path']}/datatype_map.npy")

    labels = {
        -1: "unused / dismissed",
        0: "benign",
        1: "Ao",
        2: "Ad",
        3: "As",
        4: "Ar",
    }

    # Print counts
    unique, counts = np.unique(datatype_map, return_counts=True)

    print("Datatype counts:")
    for u, c in zip(unique, counts):
        print(f"{u:2d} ({labels.get(int(u), 'unknown')}): {c}")

    # Visualization
    plot_map = datatype_map + 1

    colors = [
        "lightgray",  # -1 unused
        "green",      # 0 benign
        "red",        # 1 Ao
        "orange",     # 2 Ad
        "blue",       # 3 As
        "purple",     # 4 Ar
    ]

    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, 6.5, 1), cmap.N)

    plt.figure(figsize=(16, 2.5))
    plt.imshow(
        plot_map.reshape(1, -1),
        aspect="auto",
        cmap=cmap,
        norm=norm,
        interpolation="nearest"
    )

    plt.yticks([])
    plt.xlabel("Timestamp")
    plt.title("Datatype map across timestamps")

    legend_items = [
        Patch(facecolor=colors[0], label="-1 unused / dismissed"),
        Patch(facecolor=colors[1], label="0 benign"),
        Patch(facecolor=colors[2], label="1 Ao"),
        Patch(facecolor=colors[3], label="2 Ad"),
        Patch(facecolor=colors[4], label="3 As"),
        Patch(facecolor=colors[5], label="4 Ar"),
    ]

    plt.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.35),
        ncol=6
    )

    plt.tight_layout()
    plt.show()


