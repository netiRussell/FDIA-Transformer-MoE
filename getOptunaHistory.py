import optuna
import sys
import logging

study_name = "studyCGCN_02_17_26#7"
# studyACEOT_02_17_26#4
# studyARMA_02_17_26
# studyARMA300_031726
# studyCGCN_02_17_26#7
# studyCNN_02_17_26


optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))
storage_name = "sqlite:///saved_Optuna/{}.db".format(study_name)

study = optuna.create_study(study_name=study_name, storage=storage_name, load_if_exists=True)
df = study.trials_dataframe(attrs=("number", "value", "params", "state", "user_attrs"))
best_row = df.loc[df["value"].idxmax()]
print("\n\n", best_row)
print("\nTotal number of trials", len(df))

# print(df.loc[183])
