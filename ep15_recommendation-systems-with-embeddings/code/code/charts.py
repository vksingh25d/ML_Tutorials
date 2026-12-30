"""Charts for the video: long tail, embedding map and the results ladder. Dark theme to match the series."""
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rs_common import CATEGORIES, MODELS, VAL_START, events, item_features

OUT, RES = Path(__file__).parent.parent / "assets", Path(__file__).parent.parent / "outputs"
OUT.mkdir(exist_ok=True)
BG, FG, GRID = "#0b1026", "#e2e8f0", "#1e293b"
PALETTE = ["#22d3ee", "#a78bfa", "#f472b6", "#34d399", "#fbbf24", "#60a5fa", "#fb7185", "#c084fc"]
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID, "text.color": FG,
                     "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "font.size": 15,
                     "axes.spines.top": False, "axes.spines.right": False})

# 1. Long tail: interactions per SKU, sorted
pairs = events[events.event_ts < VAL_START][["customer_id", "sku_id"]].drop_duplicates()
counts = np.sort(np.bincount(pairs.sku_id)[1:])[::-1]
fig, ax = plt.subplots(figsize=(12, 6.4), dpi=110)
ax.fill_between(np.arange(len(counts)), counts, color="#22d3ee", alpha=0.35)
ax.plot(counts, color="#22d3ee", lw=2.5)
head = len(counts) // 10
ax.axvline(head, color="#f472b6", ls="--", lw=2)
ax.text(head + 60, counts.max() * 0.85, f"top 10% of SKUs\n= {counts[:head].sum() / counts.sum():.0%} of interactions",
        color="#f472b6", fontsize=17)
ax.set_xlabel("SKUs, most popular first")
ax.set_ylabel("customer-SKU pairs (train)")
ax.grid(color=GRID)
fig.tight_layout()
fig.savefig(OUT / "long_tail.png")

# 2. Item embeddings squashed to 2-D: SKUs of a category cluster together without being told
items = np.load(MODELS / "recsys_two_tower_torch_embeddings.npz")["items"][1:]
cats = item_features()[1:, 1] - 1
centred = items - items.mean(0)
xy = centred @ np.linalg.svd(centred, full_matrices=False)[2][:2].T
fig, ax = plt.subplots(figsize=(12, 7), dpi=110)
for k, name in enumerate(CATEGORIES):
    m = cats == k
    ax.scatter(xy[m, 0], xy[m, 1], s=9, alpha=0.65, color=PALETTE[k], label=name)
ax.legend(markerscale=3, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
ax.set_xticks([]), ax.set_yticks([])
ax.set_xlabel("embedding direction 1"), ax.set_ylabel("embedding direction 2")
fig.tight_layout()
fig.savefig(OUT / "item_embeddings.png")

# 3. Results ladder, read straight from the captured outputs
rows = []
for f in ["popularity", "mf_torch", "mf_keras", "two_tower_torch", "two_tower_keras", "ranker"]:
    for line in (RES / f"{f}.txt").read_text().splitlines():
        m = re.match(r"(.+?)\s+Recall@10 ([\d.]+)\s+NDCG@10 ([\d.]+)", line)
        if m and not m.group(1).startswith("Random"):
            rows.append((m.group(1).strip(), float(m.group(2)), float(m.group(3))))
fig, ax = plt.subplots(figsize=(12, 6.4), dpi=110)
y = np.arange(len(rows))
ax.barh(y + 0.2, [r[1] for r in rows], 0.4, color="#22d3ee", label="Recall@10")
ax.barh(y - 0.2, [r[2] for r in rows], 0.4, color="#a78bfa", label="NDCG@10")
for k, r in enumerate(rows):
    ax.text(r[1] + 0.001, k + 0.2, f"{r[1]:.3f}", va="center", fontsize=13)
ax.set_yticks(y, [r[0] for r in rows])
ax.invert_yaxis()
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="x", color=GRID)
fig.tight_layout()
fig.savefig(OUT / "results.png")
print("saved", *sorted(p.name for p in OUT.glob("*.png")))
