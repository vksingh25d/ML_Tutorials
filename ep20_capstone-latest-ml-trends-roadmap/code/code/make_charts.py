"""Builds the trends scorecard chart from the captured outputs (no hand-typed numbers)."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

O = Path("../outputs")
BG, CARD, TEXT, MUTED = "#070a1a", "#131a34", "#f1f5f9", "#94a3b8"
CYAN, VIOLET, PINK, GREEN, TORCH, TF = "#22d3ee", "#a78bfa", "#f472b6", "#34d399", "#ee4c2c", "#ffa000"
nums = lambda f, pat: [float(x) for x in re.findall(pat, (O / f).read_text())]  # noqa: E731

plt.rcParams.update({"font.size": 15, "text.color": TEXT, "axes.labelcolor": MUTED, "xtick.color": TEXT,
                     "ytick.color": MUTED, "axes.edgecolor": "#33416e", "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(2, 2, figsize=(16, 8.6), facecolor=BG)
for a in ax.flat:
    a.set_facecolor(CARD)
    a.spines[["top", "right"]].set_visible(False)

def bars(a, labels, vals, colors, title, fmt, ylabel):
    b = a.bar(labels, vals, color=colors, width=0.55)
    a.bar_label(b, labels=[fmt.format(v) for v in vals], padding=4, color=TEXT, fontsize=15, fontweight="bold")
    a.set_title(title, color=TEXT, fontsize=18, fontweight="bold", loc="left", pad=12)
    a.set_ylabel(ylabel)
    a.set_ylim(0, max(vals) * 1.25)

eager, comp = nums("torch_compile.txt", r"(?:eager|compiled)\s+([\d.]+) ms")
bars(ax[0, 0], ["eager", "torch.compile"], [eager, comp], [MUTED, TORCH], "PyTorch 2: torch.compile", "{:.2f} ms", "ms per batch")

k = (O / "keras3_any_backend.txt").read_text()
names = re.findall(r"backend=(\w+)", k)
bars(ax[0, 1], names, [float(x) for x in re.findall(r"train\s+([\d.]+)s", k)], [TF, TORCH, VIOLET],
     "Keras 3: one model, three backends", "{:.1f} s", "train time (5 epochs)")

q = (O / "quantize_edge.txt").read_text()
sizes = [float(x) for x in re.findall(r"([\d.]+) KB", q)]
bars(ax[1, 0], ["PyTorch\nfp32", "PyTorch\nint8", "TFLite\nfloat", "TFLite\nint8"], sizes, [MUTED, TORCH, MUTED, TF],
     "Quantization: smaller models for the edge", "{:.1f} KB", "model size")

r = (O / "responsible_ai.txt").read_text()
grp = re.findall(r"^\s*\w+=(\S+)\s+\d+\s+[\d.]+\s+([\d.]+)$", r, re.M)
bars(ax[1, 1], [g for g, _ in grp], [float(v) * 100 for _, v in grp], [CYAN] * 3 + [PINK] * 3,
     "Responsible AI: offer rate by group", "{:.0f}%", "% customers offered")
top = max(float(v) for _, v in grp) * 100
ax[1, 1].axhline(top * 0.8, color=GREEN, ls="--", lw=2)
ax[1, 1].set_ylim(0, top * 1.5)
ax[1, 1].text(5.4, top * 1.3, "- - four-fifths line (80% of highest rate)", color=GREEN, ha="right", fontsize=13)

fig.tight_layout(pad=1.6)
Path("../charts").mkdir(exist_ok=True)
fig.savefig("../charts/trends_scorecard.png", dpi=100, facecolor=BG)
print("saved charts/trends_scorecard.png")
