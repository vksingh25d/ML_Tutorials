"""Charts for the video, built only from the captured outputs in ../outputs."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

O, C = Path("../outputs"), Path("../charts")
C.mkdir(exist_ok=True)
plt.rcParams.update({"figure.facecolor": "#0b1224", "axes.facecolor": "#0b1224", "axes.edgecolor": "#33405e",
                     "text.color": "#e8eefc", "axes.labelcolor": "#e8eefc", "xtick.color": "#c3cee8",
                     "ytick.color": "#c3cee8", "font.size": 17, "axes.titlesize": 22, "axes.titleweight": "bold"})

rows = [re.match(r"(\w+) (\w+)\s+([\d.]+) s/epoch\s+val AUC ([\d.]+)", l).groups()
        for l in (O / "bench.txt").read_text().splitlines() if "s/epoch" in l]
labels = [f"{fw}\n{m}" for fw, m, *_ in rows]
secs = [float(r[2]) for r in rows]
colors = ["#ee4c2c" if r[0] == "torch" else "#ff9f1c" for r in rows]
fig, ax = plt.subplots(figsize=(14, 7.2))
bars = ax.bar(labels, secs, color=colors, width=0.62)
for b, r in zip(bars, rows):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{float(r[2]):.2f}s\nAUC {r[3]}",
            ha="center", va="bottom", fontsize=15, color="#e8eefc")
ax.set_ylabel("seconds per epoch (lower is faster)")
ax.set_title("Churn MLP (width 512) on this 8-core CPU: same data, same AUC", pad=18)
ax.set_ylim(0, max(secs) * 1.35)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(C / "speed_modes.png", dpi=110)

pts = [tuple(map(float, re.search(r"world=(\d+): ([\d,]+) rows/s", l).groups()[0:1] +
                 (re.search(r"([\d,]+) rows/s", l).group(1).replace(",", ""),)))
       for l in (O / "ddp_scaling.txt").read_text().splitlines() if "world=" in l]
w, r = zip(*pts)
fig, ax = plt.subplots(figsize=(14, 7.2))
ax.plot(w, [r[0] * x for x in w], "--", color="#5b6b8f", lw=2, label="perfect scaling")
ax.plot(w, r, "o-", color="#22d3ee", lw=4, ms=13, label="measured DDP (gloo, CPU workers)")
for x, y in zip(w, r):
    ax.annotate(f"{y:,.0f} rows/s", (x, y), textcoords="offset points", xytext=(0, 16), ha="center")
ax.set_xticks(w)
ax.set_xlabel("workers (processes)")
ax.set_ylabel("training rows per second")
ax.set_title("DistributedDataParallel: throughput vs workers", pad=18)
ax.set_ylim(0, max(r[0] * w[-1], max(r)) * 1.2)
ax.legend(frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(C / "ddp_scaling.png", dpi=110)
print("charts:", sorted(p.name for p in C.glob("*.png")))
