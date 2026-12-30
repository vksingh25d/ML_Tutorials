"""Charts shown in the episode, drawn from real runs (activations + training history)."""
import json

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG, FG, GRID = "#0d1121", "#e2e8f0", "#33416e"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID, "axes.labelcolor": FG,
                     "xtick.color": FG, "ytick.color": FG, "text.color": FG, "font.size": 15, "axes.grid": True,
                     "grid.color": GRID, "grid.alpha": 0.6, "legend.frameon": False})

x = torch.linspace(-4, 4, 400)
acts = {"ReLU": (torch.relu, "#ee4c2c"), "Sigmoid": (torch.sigmoid, "#22d3ee"),
        "Tanh": (torch.tanh, "#a78bfa"), "GELU": (torch.nn.functional.gelu, "#34d399")}
fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
for ax, (name, (fn, col)) in zip(axes, acts.items()):
    ax.plot(x, fn(x), color=col, lw=4)
    ax.axhline(0, color=GRID, lw=1)
    ax.axvline(0, color=GRID, lw=1)
    ax.set_title(name, fontsize=22, fontweight="bold", color=col)
    ax.set_ylim(-1.3, 4.1 if name in ("ReLU", "GELU") else 1.3)
fig.tight_layout()
fig.savefig("../charts/activations.png", dpi=110)

h = np.array(json.load(open("models/churn_mlp_history.json")))
best, best_loss = 1, h[0, 2]
for epoch, _, val_loss, _ in h:  # same rule as train_churn.py
    if val_loss < best_loss - 1e-4:
        best, best_loss = int(epoch), val_loss
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.2))
a1.plot(h[:, 0], h[:, 1], color="#ee4c2c", lw=3, label="train loss")
a1.plot(h[:, 0], h[:, 2], color="#22d3ee", lw=3, label="validation loss")
a1.axvline(best, color="#facc15", ls="--", lw=2, label=f"best epoch {best}")
a1.set_xlabel("epoch"); a1.set_ylabel("loss (BCE, weighted)"); a1.legend(); a1.set_title("Loss", fontsize=20)
a2.plot(h[:, 0], h[:, 3], color="#34d399", lw=3, label="validation ROC-AUC")
a2.axvline(best, color="#facc15", ls="--", lw=2)
a2.set_xlabel("epoch"); a2.set_ylabel("ROC-AUC"); a2.legend(); a2.set_title("Validation ROC-AUC", fontsize=20)
fig.tight_layout()
fig.savefig("../charts/learning_curves.png", dpi=110)
print("best epoch", best, "of", int(h[-1, 0]))
