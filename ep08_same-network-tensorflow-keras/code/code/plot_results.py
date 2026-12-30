import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import roc_curve, roc_auc_score

ht = json.load(open("models/hist_torch.json"))
hk = json.load(open("models/hist_keras.json"))
d = np.load("models/test_preds.npz")

plt.style.use("dark_background")
plt.rcParams.update({"font.size": 14, "axes.titlesize": 17, "axes.labelsize": 15, "legend.fontsize": 13})
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 8), dpi=110)
fig.patch.set_facecolor("#0b1020")
for ax in (a, b):
    ax.set_facecolor("#111833")
    ax.grid(alpha=0.2)
a.plot(range(1, len(ht["val_auc"]) + 1), ht["val_auc"], "o-", color="#ee4c2c", lw=2.5, label="PyTorch")
a.plot(range(1, len(hk["val_auc"]) + 1), hk["val_auc"], "s-", color="#ffa000", lw=2.5, label="Keras")
a.set(title="Validation ROC-AUC per epoch", xlabel="epoch", ylabel="ROC-AUC")
a.legend()
a.xaxis.set_major_locator(MaxNLocator(integer=True))
for name, key, c in [("PyTorch", "torch", "#ee4c2c"), ("Keras", "keras", "#ffa000"), ("XGBoost", "xgb", "#22d3ee")]:
    fpr, tpr, _ = roc_curve(d["y"], d[key])
    b.plot(fpr, tpr, color=c, lw=2.5, label=f"{name}  AUC {roc_auc_score(d['y'], d[key]):.3f}")
b.plot([0, 1], [0, 1], "--", color="#888", label="random guess  AUC 0.500")
b.set(title="ROC curve on the test snapshot", xlabel="false positive rate", ylabel="true positive rate")
b.legend(loc="lower right")
fig.tight_layout()
fig.savefig("../assets/results.png", facecolor=fig.get_facecolor())
print("saved ../assets/results.png")
