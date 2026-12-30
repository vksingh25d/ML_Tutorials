"""Turn the saved results of the episode scripts into dark-theme charts for the video."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from churn_data import FEATURES

OUT = Path("../charts")
OUT.mkdir(exist_ok=True)
BG, CARD, TEXT, MUTED, LINE = "#070a1a", "#131a34", "#f1f5f9", "#94a3b8", "#33416e"
CYAN, VIOLET, PINK, GREEN, YELLOW = "#22d3ee", "#a78bfa", "#f472b6", "#34d399", "#facc15"
TORCH, TF, RED = "#ee4c2c", "#ffa000", "#f87171"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": CARD, "savefig.facecolor": BG,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": LINE, "grid.color": LINE, "font.size": 15, "axes.titlesize": 19,
    "axes.titleweight": "bold", "legend.facecolor": CARD, "legend.edgecolor": LINE,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def overfit():
    torch = json.load(open("results/reg_curves_torch.json"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 7.4), sharey=True)
    for ax, key, title in zip(axes, ["none", "all + early stop"],
                              ["No regularisation", "Dropout + weight decay +\nbatch norm + cosine LR + early stop"]):
        h = np.array(torch[key])
        ax.plot(h[:, 0], color=CYAN, lw=3, label="train loss")
        ax.plot(h[:, 1], color=PINK, lw=3, label="validation loss")
        best = int(h[:, 1].argmin())
        ax.axvline(best, color=YELLOW, ls="--", lw=2)
        ax.text(best, h[:, 1].max() * 0.97, f" best epoch {best + 1}", color=YELLOW, fontsize=14, va="top")
        ax.set_title(title, color=TEXT)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.4)
    axes[0].set_ylabel("loss (binary cross-entropy)")
    axes[0].legend(loc="center right")
    save(fig, "overfit_curves.png")


def optuna_history():
    trials = json.load(open("results/optuna_trials.json"))
    fig, ax = plt.subplots(figsize=(11.5, 7.4))
    done = [(n, v) for n, s, v in trials if s == "COMPLETE"]
    pruned = [(n, v) for n, s, v in trials if s == "PRUNED"]
    if pruned:
        ax.scatter(*zip(*pruned), s=90, color=MUTED, marker="x", lw=2.5, label="pruned early")
    ax.scatter(*zip(*done), s=110, color=CYAN, label="completed trial", zorder=3)
    best, run = [], 0.0
    for n, s, v in trials:
        if s == "COMPLETE":
            run = max(run, v)
        best.append(run if run else np.nan)
    ax.step(range(len(trials)), best, where="post", color=YELLOW, lw=3, label="best so far")
    lo = min(v for _, v in done)
    ax.set_ylim(lo - 0.002, max(v for _, v in done) + 0.002)
    ax.set_xlabel("trial number")
    ax.set_ylabel("validation AUC")
    ax.set_title("Optuna search: 30 trials, TPE sampler + median pruning")
    ax.grid(alpha=0.4)
    ax.legend(loc="lower right")
    save(fig, "optuna_history.png")


def shap_beeswarm():
    d = json.load(open("results/shap.json"))
    sv, x = np.array(d["values"]["PyTorch"]), np.array(d["x"])
    order = np.abs(sv).mean(0).argsort()
    fig, ax = plt.subplots(figsize=(11.5, 7.4))
    rng = np.random.default_rng(42)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("c", [CYAN, VIOLET, PINK])
    for row, i in enumerate(order):
        z = np.clip(x[:, i], -2, 2)
        ax.scatter(sv[:, i], row + rng.uniform(-0.28, 0.28, len(sv)), c=z, cmap=cmap, s=22, alpha=0.85, vmin=-2, vmax=2)
    ax.set_yticks(range(len(order)), [FEATURES[i] for i in order], color=TEXT)
    ax.axvline(0, color=MUTED, lw=1.5)
    ax.set_xlabel("SHAP value  (impact on churn probability)")
    ax.set_title("SHAP on 300 unseen customers (PyTorch model)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-2, 2))
    cb = fig.colorbar(sm, ax=ax, pad=0.02, aspect=30)
    cb.set_label("feature value (low  →  high)", color=MUTED)
    cb.set_ticks([])
    ax.grid(axis="x", alpha=0.4)
    save(fig, "shap_beeswarm.png")


def ig_bars():
    pat = re.compile(r"^(\w+)\s+z=([-+.\d]+)\s+IG=([-+.\d]+)")
    vals = {}
    for fw in ["torch", "tf"]:
        vals[fw] = {m[1]: float(m[3]) for line in open(f"../outputs/ig_{fw}.txt") if (m := pat.match(line))}
    feats = sorted(vals["torch"], key=lambda k: abs(vals["torch"][k]))
    y = np.arange(len(feats))
    fig, ax = plt.subplots(figsize=(11.5, 7.4))
    ax.barh(y + 0.2, [vals["torch"][f] for f in feats], 0.38, color=TORCH, label="PyTorch")
    ax.barh(y - 0.2, [vals["tf"][f] for f in feats], 0.38, color=TF, label="TensorFlow")
    ax.set_yticks(y, feats, color=TEXT)
    ax.axvline(0, color=MUTED, lw=1.5)
    ax.set_xlabel("Integrated Gradients  (← lowers risk   |   raises risk →)")
    ax.set_title("Why is this customer at risk? Integrated Gradients")
    ax.grid(axis="x", alpha=0.4)
    ax.legend(loc="lower right")
    save(fig, "ig_customer.png")


def fairness():
    g = pd.read_json("results/fairness.json")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 7.4), sharey=True)
    for ax, col, title in zip(axes, ["age_band", "loyalty_tier"], ["By age band", "By loyalty tier"]):
        sub = g[[i.startswith(f"('{col}'") or i.startswith(col) for i in map(str, g.index)]]
        names = [str(i).split(",")[-1].strip(" ')(") for i in sub.index]
        xx = np.arange(len(names))
        ax.bar(xx - 0.2, sub.flag_rate, 0.38, color=CYAN, label="flag rate")
        ax.bar(xx + 0.2, sub.recall, 0.38, color=GREEN, label="recall")
        ax.set_xticks(xx, names, color=TEXT)
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.4)
    axes[0].legend(loc="upper left")
    save(fig, "fairness.png")


if __name__ == "__main__":
    for fn in [overfit, optuna_history, shap_beeswarm, ig_bars, fairness]:
        try:
            fn()
            print("ok  ", fn.__name__)
        except FileNotFoundError as e:
            print("skip", fn.__name__, e.filename)
