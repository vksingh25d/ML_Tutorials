"""Draws the on-screen charts from the saved run results (not shown in video)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG, FG, GRID = "#0d1121", "#f1f5f9", "#33416e"
TORCH, TF, CYAN, VIOLET, GREEN, PINK = ("#ee4c2c", "#ffa000", "#22d3ee",
                                       "#a78bfa", "#34d399", "#f472b6")
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG,
                     "axes.edgecolor": GRID, "axes.labelcolor": FG,
                     "text.color": FG, "xtick.color": FG, "ytick.color": FG,
                     "grid.color": GRID, "font.size": 15,
                     "axes.titlesize": 20, "axes.titleweight": "bold"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"charts/{name}.png", dpi=100)
    plt.close(fig)


b = np.load("data/bandit.npz")
fig, ax = plt.subplots(figsize=(11.5, 7.2))
ax.plot(b["epsilon-greedy"], color=PINK, lw=3, label="epsilon-greedy (10% explore)")
ax.plot(b["Thompson"], color=CYAN, lw=3, label="Thompson sampling")
ax.set(title="Revenue lost while learning the best price",
       xlabel="shopper visits", ylabel="cumulative regret ($)")
ax.grid(alpha=.4)
ax.legend(frameon=False)
save(fig, "bandit_regret")

c = np.load("data/curves.npz")
fig, ax = plt.subplots(figsize=(11.5, 7.2))
smooth = np.ones(10) / 10
for key, col, lab in [("torch", TORCH, "PPO in PyTorch"),
                      ("keras", TF, "PPO in TensorFlow / Keras")]:
    ax.plot(c[key] / 1e6, color=col, lw=1, alpha=.35)
    ax.plot(np.arange(9, len(c[key])), np.convolve(c[key], smooth, "valid") / 1e6,
            color=col, lw=3, label=lab + " (10-iter avg)")
ax.set(title="PPO learns a better pricing policy",
       xlabel="training iteration (256 seasons each)",
       ylabel="revenue per season ($M)")
ax.grid(alpha=.4)
ax.legend(frameon=False)
save(fig, "ppo_learning")

e = np.load("data/eval.npz")
names, rev = list(e["names"]), e["revenue"] / 1e6
colors = ["#64748b", VIOLET, TORCH, TF, PINK]
fig, ax = plt.subplots(figsize=(11.5, 7.2))
bars = ax.barh(names[::-1], rev[::-1], color=colors[::-1])
for bar, r in zip(bars, rev[::-1]):
    ax.text(r + .005, bar.get_y() + bar.get_height() / 2,
            f"${r:.3f}M  ({r / rev[0] - 1:+.1%})", va="center", fontsize=15)
ax.set(title="2,000 unseen holiday seasons", xlabel="revenue per season ($M)",
       xlim=(rev.min() * .9, rev.max() * 1.07))
ax.grid(alpha=.4, axis="x")
save(fig, "revenue_compare")

prices = np.array([0.7, 0.8, 0.9, 1.0, 1.1])[e["season"]]
hol = np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1])
fig, ax = plt.subplots(figsize=(11.5, 7.2))
weeks = np.arange(41, 53)
ax.bar(weeks, prices * 100, color=[GREEN if h else CYAN for h in hol])
ax.axhline(100, color=FG, ls="--", lw=1.5)
ax.text(40.6, 101.5, "list price", fontsize=14)
ax.set(title="One season: the PPO price, week by week (green = holiday)",
       xlabel="ISO week", ylabel="% of list price", ylim=(60, 115),
       xticks=weeks)
ax.grid(alpha=.4, axis="y")
save(fig, "policy_season")
