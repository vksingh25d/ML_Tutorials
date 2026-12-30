"""Chart for the video, built from the captured partitioning output."""
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = []
for line in open("../outputs/partitioning.txt"):
    m = re.match(r"(\w+)\s+([\d,]+) files\s+([\d,]+) KB avg", line)
    if m:
        rows.append((m[1], int(m[2].replace(",", "")),
                     int(m[3].replace(",", ""))))

names = [r[0].replace("_", " ") for r in rows]
bg, fg, grid = "#0d1121", "#f1f5f9", "#33416e"
cols = ["#60a5fa", "#f87171", "#facc15", "#34d399"]
fig, axes = plt.subplots(1, 2, figsize=(12, 6.6), facecolor=bg)
for ax, idx, title in [(axes[0], 1, "Number of files (log)"),
                       (axes[1], 2, "Avg file size, KB (log)")]:
    vals = [r[idx] for r in rows]
    bars = ax.barh(names, vals, color=cols)
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_title(title, color=fg, fontsize=20, pad=14, weight="bold")
    ax.set_facecolor(bg)
    ax.tick_params(colors=fg, labelsize=17)
    ax.grid(axis="x", color=grid, alpha=0.6)
    for s in ax.spines.values():
        s.set_color(grid)
    for b, v in zip(bars, vals):
        ax.text(v * 1.15, b.get_y() + b.get_height() / 2, f"{v:,}",
                va="center", color=fg, fontsize=17, weight="bold")
    ax.set_xlim(1, max(vals) * 12)
axes[1].set_yticklabels([])
fig.suptitle("2M transactions written 4 ways (actual run)", color=fg,
             fontsize=23, weight="bold")
fig.tight_layout()
fig.savefig("../charts/small_files.png", dpi=110, facecolor=bg)
print("saved charts/small_files.png")
