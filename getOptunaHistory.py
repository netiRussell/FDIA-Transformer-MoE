import optuna
import sys
import logging
import matplotlib.pyplot as plt
import torch
from dataset_generators.functions import selectDevice

def plot_optuna_tunings(
    df1,
    df2,
    label1="Tuning 1",
    label2="Tuning 2",
    direction="minimize",
    min_value=0.9
):
    """
    Visualize Optuna df["value"] across trials for two tunings,
    plotting only trials where value > min_value.
    """

    # Keep only completed / valid trials with value > min_value
    df1_filtered = df1[df1["value"] > min_value].copy()
    df2_filtered = df2[df2["value"] > min_value].copy()

    # Use Optuna trial number if available, otherwise dataframe index
    x1 = df1_filtered["number"] if "number" in df1_filtered.columns else df1_filtered.index
    x2 = df2_filtered["number"] if "number" in df2_filtered.columns else df2_filtered.index

    y1 = df1_filtered["value"]
    y2 = df2_filtered["value"]

    plt.figure(figsize=(10, 6))

    # Raw objective values above threshold
    plt.plot(x1, y1, marker="o", linewidth=1.5, label=f"{label1} value > {min_value}")
    plt.plot(x2, y2, marker="o", linewidth=1.5, label=f"{label2} value > {min_value}")

    # Best-so-far curves among filtered trials
    if direction == "minimize":
        best1 = y1.cummin()
        best2 = y2.cummin()
    else:
        best1 = y1.cummax()
        best2 = y2.cummax()

    plt.plot(x1, best1, linestyle="--", linewidth=2, label=f"{label1} best so far")
    plt.plot(x2, best2, linestyle="--", linewidth=2, label=f"{label2} best so far")

    plt.xlabel("Trial")
    plt.ylabel("Objective value")
    plt.title(f"Optuna Objective Value Across Trials: value > {min_value}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# --- Main code --- 
if __name__ == '__main__':
    device = selectDevice()

    config = {
        "main_study_name": "118_MoE_RegLSTM_061026",

        "additional_study_name": "14_MoE_PropSimpleYesScore_061126",
        "visualize": False,
    }

    optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))
    storage_name = "sqlite:///saved_Optuna/{}.db".format(config["main_study_name"])

    study = optuna.create_study(study_name=config["main_study_name"], storage=storage_name, load_if_exists=True)
    df = study.trials_dataframe(attrs=("number", "value", "params", "state", "user_attrs"))
    best_row = df.loc[df["value"].idxmax()]
    print("\nThe best trial: \n", best_row)
    print("\nTotal number of trials: ", len(df))
    #print("\nTop ten: \n", df["value"].nlargest(10))
    #print("\nLast trial: \n", df.iloc[-1])

    if(config["visualize"]):
        storage_name2 = "sqlite:///saved_Optuna/{}.db".format(config["additional_study_name"])
        study2 = optuna.create_study(study_name=config["additional_study_name"], storage=storage_name2, load_if_exists=True)
        df2 = study2.trials_dataframe(attrs=("number", "value", "params", "state", "user_attrs"))

        plot_optuna_tunings(df2, df, direction="maximize")
