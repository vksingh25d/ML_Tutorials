import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import GOLD

z = np.load("data/gold/windows.npz", allow_pickle=True)
test = pd.DataFrame({"store_id": z["store_test"], "sku_id": z["sku_test"], "week": z["week_test"],
                     "torch": np.load("models/pred_lstm_torch.npy"), "keras": np.load("models/pred_lstm_keras.npy")})
gold = pd.read_parquet(GOLD)
busiest = gold.groupby(["store_id", "sku_id"]).units.sum().idxmax()
hist = gold[(gold.store_id == busiest[0]) & (gold.sku_id == busiest[1])].set_index("week").units.iloc[-78:]
fc = test[(test.store_id == busiest[0]) & (test.sku_id == busiest[1])].set_index("week")
print(f"Store {busiest[0]}, SKU {busiest[1]}: {len(hist)} weeks of history, {len(fc)} forecast weeks")

plt.rcParams.update({"font.size": 15, "text.color": "#e6e9f5", "axes.labelcolor": "#e6e9f5",
                     "xtick.color": "#b8bfd8", "ytick.color": "#b8bfd8"})
fig, ax = plt.subplots(figsize=(14, 7), facecolor="#0f1330")
ax.set_facecolor("#0f1330")
ax.axvspan(fc.index.min(), fc.index.max(), color="#22d3ee", alpha=0.07)
ax.plot(hist.index, hist.values, color="#e6e9f5", lw=2.4, label="actual units")
ax.plot(fc.index, fc.torch, color="#ee4c2c", lw=2.6, marker="o", ms=5, label="PyTorch LSTM forecast")
ax.plot(fc.index, fc.keras, color="#ff9f1c", lw=2.6, ls="--", label="Keras LSTM forecast")
ax.text(fc.index.min(), ax.get_ylim()[1] * 0.96, "  test weeks (never seen in training)", color="#22d3ee", fontsize=14, va="top")
ax.set_ylabel("units per week")
ax.legend(loc="upper left", frameon=False)
ax.grid(color="#2a3060", alpha=0.6)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color("#3a4170")
ax.set_title(f"Store {busiest[0]} / SKU {busiest[1]}: one-week-ahead forecasts vs actual", color="#ffffff", fontsize=20, pad=14, loc="left")
fig.tight_layout()
fig.savefig("../charts/forecast_vs_actual.png", dpi=110, facecolor=fig.get_facecolor())

board = pd.read_csv("models/leaderboard.csv").iloc[::-1]
fig, ax = plt.subplots(figsize=(13, 7.2), facecolor="#0f1330")
ax.set_facecolor("#0f1330")
cols = ["#7c8db5" if n.startswith("baseline") else "#ee4c2c" if n.startswith("torch") else "#ff9f1c" for n in board.model]
bars = ax.barh(board.model, board["WAPE %"], color=cols, height=0.62)
for b, v in zip(bars, board["WAPE %"]):
    ax.text(v + 0.3, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", color="#e6e9f5", fontsize=14)
ax.set_xlabel("Test WAPE (lower is better)  |  last 26 weeks, 1,000 store-SKU series")
ax.set_xlim(0, board["WAPE %"].max() * 1.15)
ax.tick_params(axis="y", colors="#e6e9f5")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color("#3a4170")
ax.set_title("Next-week demand forecast leaderboard", color="#ffffff", fontsize=20, pad=14, loc="left")
fig.tight_layout()
fig.savefig("../charts/leaderboard.png", dpi=110, facecolor=fig.get_facecolor())
print(f"Charts saved: forecast_vs_actual.png, leaderboard.png ({len(board)} models)")
