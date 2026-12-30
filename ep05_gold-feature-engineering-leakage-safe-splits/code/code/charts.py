"""Draws the real-data charts used in the video (run after build_gold.py and leakage_check.py)."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

BG, CARD, TEXT, MUTED, LINE = "#070a1a", "#131a34", "#f1f5f9", "#94a3b8", "#33416e"
SPLIT_COL = {"train": "#22d3ee", "val": "#a78bfa", "test": "#f472b6"}
out = Path("../assets")
out.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 15, "text.color": TEXT, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": LINE,
                     "font.family": "DejaVu Sans"})


def frame(w=13.8, h=9.1):
    fig, ax = plt.subplots(figsize=(w, h), dpi=100)
    fig.patch.set_facecolor(CARD)
    ax.set_facecolor(CARD)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig, ax


gold = pd.read_parquet("data/gold/customer_features.parquet")
snap = (gold.groupby(["snapshot_date", "split"]).churned_next_90d
        .agg(["mean", "size"]).reset_index().sort_values("snapshot_date"))
snap["snapshot_date"] = pd.to_datetime(snap.snapshot_date)

# 1) Timeline: feature window (past 365d) vs label window (next 90d) per snapshot
fig, ax = frame()
for i, r in enumerate(snap.itertuples()):
    y = len(snap) - i
    c = r.snapshot_date
    col = SPLIT_COL[r.split]
    ax.barh(y, 365, left=c - pd.Timedelta(days=365), height=0.55, color=col, alpha=0.22)
    ax.barh(y, 90, left=c, height=0.55, color=col, alpha=0.95)
    ax.plot([c, c], [y - 0.42, y + 0.42], color=TEXT, lw=2)
    ax.text(c - pd.Timedelta(days=372), y, f"{r.split}  {c:%Y-%m-%d}", va="center",
            ha="right", color=col, fontsize=14, fontweight="bold")
ax.set_yticks([])
ax.set_xlim(pd.Timestamp("2019-12-01"), pd.Timestamp("2024-08-01"))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.spines["left"].set_visible(False)
ax.set_title("Every snapshot: features from the PAST (faint)  |  label from the FUTURE (solid)",
             color=TEXT, fontsize=17, pad=16, loc="left")
fig.tight_layout()
fig.savefig(out / "timeline.png", facecolor=CARD)

# 2) Churn rate and row count per snapshot (class balance over time)
fig, ax = frame()
x = range(len(snap))
bars = ax.bar(x, snap["mean"] * 100, color=[SPLIT_COL[s] for s in snap.split], width=0.62)
for b, (m, n) in zip(bars, zip(snap["mean"], snap["size"])):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{m:.1%}",
            ha="center", color=TEXT, fontsize=14, fontweight="bold")
    ax.text(b.get_x() + b.get_width() / 2, 2, f"{n/1000:.0f}k\nrows", ha="center",
            color="#070a1a", fontsize=12, fontweight="bold")
ax.set_xticks(list(x), [f"{d:%Y-%m}\n{s}" for d, s in zip(snap.snapshot_date, snap.split)],
              fontsize=12)
ax.set_ylabel("churned_next_90d  (% of customers)")
ax.set_ylim(0, max(snap["mean"]) * 100 + 8)
ax.set_title("Class balance per snapshot: about 2 churners for every 3 stayers",
             color=TEXT, fontsize=17, pad=16, loc="left")
fig.tight_layout()
fig.savefig(out / "churn_by_snapshot.png", facecolor=CARD)

# 3) Leakage check: AUC of the three setups (parsed from the real run)
txt = Path("../outputs/leakage_check.txt").read_text()
rows = re.findall(r"^(\w+)\s+(.+?)\s+AUC = ([0-9.]+)", txt, re.M)
fig, ax = frame(13.8, 7.2)
cols = {"LEAKY": "#f87171", "RANDOM": "#fb923c", "HONEST": "#34d399"}
for i, (tag, what, auc) in enumerate(rows):
    a = float(auc)
    ax.barh(len(rows) - i, a, color=cols[tag], height=0.6)
    ax.text(a + 0.01, len(rows) - i, f"{a:.3f}", va="center", fontsize=18,
            fontweight="bold", color=TEXT)
    ax.text(0.01, len(rows) - i, f"{tag}: {what}", va="center", fontsize=15,
            fontweight="bold", color="#070a1a")
ax.axvline(0.5, color=MUTED, ls="--", lw=1.5)
ax.text(0.5, 0.45, " coin flip", color=MUTED, fontsize=13)
ax.set_xlim(0, 1.1)
ax.set_yticks([])
ax.set_xlabel("ROC AUC on held-out rows (1.0 = perfect, 0.5 = coin flip)")
ax.set_title("Leakage makes a model look brilliant - until it meets the real future",
             color=TEXT, fontsize=17, pad=16, loc="left")
fig.tight_layout()
fig.savefig(out / "leakage_auc.png", facecolor=CARD)
print("charts written:", sorted(p.name for p in out.glob("*.png")))
