"""Charts for Ep 2, from real runs on data/basket.parquet (run prep_basket.py first). Seed 42."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import torch

BG, CARD, TXT, MUT, GRID = "#0d1121", "#131a34", "#f1f5f9", "#94a3b8", "#33416e"
CY, VI, PK, GR, YE, TO, TF = "#22d3ee", "#a78bfa", "#f472b6", "#34d399", "#facc15", "#ee4c2c", "#ffa000"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": CARD, "axes.edgecolor": GRID, "axes.labelcolor": TXT,
                     "xtick.color": MUT, "ytick.color": MUT, "text.color": TXT, "grid.color": GRID, "font.size": 15,
                     "axes.titleweight": "bold", "axes.titlesize": 18, "legend.facecolor": CARD, "legend.edgecolor": GRID})

df = pd.read_parquet("data/basket.parquet")
xr, y = df["items"].to_numpy(float), df["value"].to_numpy(float)
mu, sd = xr.mean(), xr.std()
x = (xr - mu) / sd
rng = np.random.default_rng(42)
idx = rng.choice(len(df), 6000, replace=False)


def gd_numpy(lr, epochs=61):
    w = b = 0.0
    hist = []
    for _ in range(epochs):
        err = w * x + b - y
        hist.append((err ** 2).mean())
        w, b = w - lr * 2 * (err * x).mean(), b - lr * 2 * err.mean()
    return w, b, hist


def gd_torch(epochs=61):
    torch.manual_seed(42)
    xt, yt = torch.tensor(xr, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    xt = (xt - xt.mean()) / xt.std(correction=0)
    w, b = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([w, b], lr=0.1)
    hist = []
    for _ in range(epochs):
        loss = ((w * xt + b - yt) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(loss.item())
    return w.item(), b.item(), hist


def gd_tf(epochs=61):
    tf.random.set_seed(42)
    xt, yt = tf.constant(xr, tf.float32), tf.constant(y, tf.float32)
    xt = (xt - tf.reduce_mean(xt)) / tf.math.reduce_std(xt)
    w, b = tf.Variable(0.0), tf.Variable(0.0)
    opt = tf.keras.optimizers.SGD(learning_rate=0.1)
    hist = []
    for _ in range(epochs):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean((w * xt + b - yt) ** 2)
        opt.apply_gradients(zip(tape.gradient(loss, [w, b]), [w, b]))
        hist.append(float(loss))
    return float(w.numpy()), float(b.numpy()), hist


# 1) the data
fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=150)
ax.scatter(xr[idx] + rng.uniform(-0.25, 0.25, len(idx)), y[idx], s=7, alpha=0.35, color=CY, linewidths=0)
m = df.groupby("items")["value"].mean()
ax.plot(m.index, m.values, "o-", color=YE, lw=3, ms=7, label="average basket value per item count")
ax.set_xlabel("items in basket"); ax.set_ylabel("basket value ($)")
ax.set_title(f"RetailPulse baskets ({len(df):,} USD orders, 6,000 shown)")
ax.set_ylim(0, np.percentile(y, 99.5)); ax.grid(alpha=0.5); ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig("../charts/basket_data.png"); plt.close(fig)

# 2) learning rates: loss (left) and the $-per-item weight (right) while training
def gd_w_path(lr, epochs=40):
    w = b = 0.0
    loss, path = [], []
    for _ in range(epochs):
        err = w * x + b - y
        loss.append((err ** 2).mean()); path.append(w / sd)
        w, b = w - lr * 2 * (err * x).mean(), b - lr * 2 * err.mean()
    return loss, path


fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 7.2), dpi=150)
for lr, col, name in [(0.01, MUT, "0.01 too small"), (0.1, GR, "0.1 just right"), (0.95, YE, "0.95 zig-zags"), (1.05, PK, "1.05 explodes")]:
    loss, path = gd_w_path(lr)
    a1.plot(loss, lw=3.2, color=col, label=f"lr {name}")
    if lr < 1:
        a2.plot(path, lw=2.6, color=col, marker="o", ms=3.5)
a1.set_yscale("log"); a1.set_ylim(1.5e4, 3e5); a1.set_xlabel("epoch"); a1.set_ylabel("loss (MSE, log scale)")
a1.set_title("Loss"); a1.grid(alpha=0.5); a1.legend(loc="upper right", fontsize=13)
a2.axhline(slope_true := np.polyfit(xr, y, 1)[0], color=TXT, ls="--", lw=1.5)
a2.text(39, slope_true + 3, f"best: ${slope_true:.2f}", ha="right", va="bottom", color=TXT, fontsize=13)
a2.set_ylim(-5, 75); a2.set_xlabel("epoch"); a2.set_ylabel("$ per extra item (w / sd)")
a2.set_title("Weight while training"); a2.grid(alpha=0.5)
fig.tight_layout(); fig.savefig("../charts/learning_rates.png"); plt.close(fig)

# 3) results: NumPy by hand vs PyTorch vs TensorFlow vs closed form
wn, bn, hn = gd_numpy(0.1)
wt, bt, ht = gd_torch()
wf, bf, hf = gd_tf()
slope, icpt = np.polyfit(xr, y, 1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 7.2), dpi=150, gridspec_kw={"width_ratios": [1.25, 1]})
a1.scatter(xr[idx] + rng.uniform(-0.25, 0.25, len(idx)), y[idx], s=6, alpha=0.25, color=CY, linewidths=0)
xs = np.linspace(1, 20, 50)
for (w, b), col, lab, ls in [((wn, bn), GR, "NumPy by hand", "-"), ((wt, bt), TO, "PyTorch", "--"), ((wf, bf), TF, "TensorFlow", ":")]:
    a1.plot(xs, w * (xs - mu) / sd + b, ls, color=col, lw=4, label=lab)
a1.set_ylim(0, np.percentile(y, 99.5)); a1.set_xlabel("items in basket"); a1.set_ylabel("basket value ($)")
a1.set_title("Fitted line: value = w * items + b"); a1.grid(alpha=0.5); a1.legend(loc="upper left", fontsize=13)
a2.plot(ht, color=TO, lw=4, label="PyTorch"); a2.plot(hf, ":", color=TF, lw=4, label="TensorFlow")
a2.set_yscale("log"); a2.set_xlabel("epoch"); a2.set_ylabel("loss (MSE, log)"); a2.set_title("Training loss")
a2.grid(alpha=0.5); a2.legend(loc="upper right", fontsize=13)
fig.tight_layout(); fig.savefig("../charts/fit_result.png"); plt.close(fig)

res = {"baskets": len(df), "mean_items": round(mu, 3), "std_items": round(sd, 3),
       "numpy": {"per_item": round(wn / sd, 2), "w": round(wn, 2), "b": round(bn, 2), "final_mse": round(hn[-1], 1)},
       "torch": {"per_item": round(wt / sd, 2), "w": round(wt, 2), "b": round(bt, 2), "final_mse": round(ht[-1], 1)},
       "tf": {"per_item": round(wf / sd, 2), "w": round(wf, 2), "b": round(bf, 2), "final_mse": round(hf[-1], 1)},
       "closed_form_per_item": round(slope, 2), "closed_form_intercept": round(icpt, 2),
       "rmse_dollars": round(float(np.sqrt(hn[-1])), 2)}
print(json.dumps(res, indent=1))
