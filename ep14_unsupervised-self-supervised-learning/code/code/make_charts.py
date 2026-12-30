"""Charts for the Episode 14 video, drawn from the real run artifacts."""
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BG, FG, GRID = "#0b1022", "#e6edf3", "#24304f"
PAL = ["#22d3ee", "#f472b6", "#34d399", "#a78bfa", "#facc15", "#fb923c"]
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "text.color": FG, "axes.labelcolor": FG, "xtick.color": FG,
                     "ytick.color": FG, "axes.edgecolor": GRID, "font.size": 15,
                     "axes.titlesize": 19, "axes.titleweight": "bold"})
OUT = "../charts/"
seg = pd.read_parquet("data/gold/customer_segments.parquet").segment.to_numpy()
NAMES = {}
for line in open("../outputs/segment_names.txt"):
    k, v = line.strip().split("=", 1)
    NAMES[int(k)] = v

# 1. PCA vs UMAP coloured by segment
pca, um = np.load("data/gold/pca_2d.npy"), np.load("data/gold/umap_2d.npy")
fig, ax = plt.subplots(1, 2, figsize=(11.5, 6.4), dpi=100)
for a, xy, title in [(ax[0], pca[:20_000], "PCA (linear)"), (ax[1], um, "UMAP (non-linear)")]:
    for k in sorted(NAMES):
        m = seg[:20_000] == k
        a.scatter(xy[m, 0], xy[m, 1], s=2, alpha=.55, color=PAL[k], label=NAMES[k])
    a.set_title(title); a.set_xticks([]); a.set_yticks([])
leg = ax[1].legend(loc="lower center", bbox_to_anchor=(-0.05, -0.2), ncol=3, markerscale=7,
                   frameon=False, fontsize=13)
fig.suptitle("20,000 customers, 8 features squeezed into 2D", fontsize=20, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT + "pca_umap.png"); plt.close(fig)

# 2. Elbow + silhouette from the real k-sweep
rows = [re.findall(r"k=(\d+)\s+inertia=\s*([\d,]+)\s+silhouette=([\d.]+)", l)
        for l in open("../outputs/kmeans_segments.txt")]
rows = [r[0] for r in rows if r]
k = [int(r[0]) for r in rows]; inertia = [int(r[1].replace(",", "")) for r in rows]
sil = [float(r[2]) for r in rows]
fig, a1 = plt.subplots(figsize=(11.5, 6.4), dpi=100)
a1.plot(k, inertia, "-o", color=PAL[0], lw=3, ms=9, label="inertia (lower = tighter)")
a1.set_xlabel("number of segments k"); a1.set_ylabel("inertia", color=PAL[0])
a2 = a1.twinx(); a2.plot(k, sil, "-s", color=PAL[1], lw=3, ms=9, label="silhouette (higher = cleaner)")
a2.set_ylabel("silhouette", color=PAL[1]); best = k[int(np.argmax(sil))]
a2.axvline(best, color=PAL[4], ls="--", lw=2); a2.text(best + .08, max(sil), f" k={best}", color=PAL[4], fontsize=17)
a1.grid(color=GRID); a1.set_title("Choosing k: elbow and silhouette")
fig.legend(loc="lower left", bbox_to_anchor=(.09, .13), frameon=False, fontsize=13)
fig.tight_layout(); fig.savefig(OUT + "choose_k.png"); plt.close(fig)

# 3. Reconstruction error: normal vs planted fraud
fs = pd.read_parquet("data/gold/fraud_scores.parquet")
thr = np.quantile(fs.score_torch, 0.9995)
fig, a = plt.subplots(figsize=(11.5, 6.4), dpi=100)
bins = np.logspace(np.log10(fs.score_torch.min() + 1e-6), np.log10(fs.score_torch.max()), 80)
a.hist(fs.score_torch[fs.pattern == "normal"], bins=bins, color=PAL[0], alpha=.8, label=f"normal lines ({(fs.pattern == 'normal').sum():,})")
a.hist(fs.score_torch[fs.pattern != "normal"], bins=bins, color=PAL[1], alpha=.95, label="planted fraud (1,000)")
a.axvline(thr, color=PAL[4], ls="--", lw=2.5); a.text(thr / 1.4, 40, "review threshold\n(top 0.05%)", color=PAL[4], fontsize=14, ha="right")
a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("reconstruction error (PyTorch autoencoder)")
a.set_ylabel("order lines"); a.legend(frameon=False, loc="upper right"); a.grid(color=GRID)
a.set_title("Fraud lines are hard to rebuild, so their error is high")
fig.tight_layout(); fig.savefig(OUT + "fraud_error.png"); plt.close(fig)

print("charts written")
