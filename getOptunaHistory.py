import optuna
import sys
import logging

study_name = "studyARMA_02_17_26"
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



# As of 3/9/26:
# (went up)     ACEOT F1>=95%: 0.856 @ epoch#193, trial#75; total # trials: 114
# (went up)     ARMAConv F1>=95%: 0.762 @ epoch#247, trial#131; total # trials: 141
# (went up)     CGCN F1>=95%: 0.753 @ epoch#251, trial#56; total # trials: 95
# (went up)     CNN F1>=95%: 0.722 @ epoch#245, trial#154; total # trials: 212
# (done, same)  LSTM F1>=95%: 0.70 @ epoch#207, trial#210; total # trials: 300
# (done)        MLP F1>=95%: 0.49 @ epoch#195, trial#197; total # trials: 300

# (same)        ARMAConv expert F1>=95%: 0.821 @ epoch#245, trial#131; total # trials: 257
# (slightly up) CGCN expert F1>=95%: 0.706 @ epoch#227, trial#99; total # trials: 163




# As of 3/2/26:
# ACEOT F1>=95%: 0.84 @ epoch#251, trial#55; total # trials: 59
# ARMAConv F1>=95%: 0.75 @ epoch#227, trial#52; total # trials: 90
# CGCN F1>=95%: 0.73 @ epoch#249, trial#6; total # trials: 53
# CNN F1>=95%: 0.71 @ epoch#235, trial#76; total # trials: 118
# LSTM F1>=95%: 0.70 @ epoch#207, trial#210; total # trials: 287
# MLP F1>=95%: 0.49% @ epoch#195, trial#197; total # trials: 300

# ARMAConv expert F1>=95%: 0.82 @ epoch#245, trial#131; total # trials: 190
# CGCN expert F1>=95%: 0.70 @ epoch#225, trial#96; total # trials: 99
