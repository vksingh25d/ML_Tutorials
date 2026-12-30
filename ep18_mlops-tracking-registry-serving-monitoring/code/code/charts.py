"""Render the MLflow leaderboard and drift-report charts shown in the video (series colours)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from mlflow import MlflowClient
from rp_mlops import DATA, FEATURES, MLFLOW_URI, ROOT, load_gold, prod_batch

BG, CARD, TEXT, MUTED = "#070a1a", "#131a34", "#f1f5f9", "#94a3b8"
TORCH, TF, CYAN, PINK, RED, YEL = "#ee4c2c", "#ffa000", "#22d3ee", "#f472b6", "#f87171", "#facc15"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": CARD, "axes.edgecolor": "#33416e",
                     "text.color": TEXT, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "font.size": 15, "axes.titlesize": 19, "axes.titleweight": "bold", "axes.titlecolor": TEXT})
out = ROOT.parent / "charts"
out.mkdir(exist_ok=True)

mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient()
runs = mlflow.search_runs(experiment_names=["retailpulse-churn"],
                          filter_string="attributes.run_name != 'torch-mlp-retrain'",
                          order_by=["metrics.val_auc DESC"])
fig, (a, b) = plt.subplots(1, 2, figsize=(16, 7.2), gridspec_kw={"width_ratios": [1.15, 1]})
for _, r in runs[runs["tags.framework"] == "pytorch"].iterrows():
    h = sorted(client.get_metric_history(r.run_id, "val_auc"), key=lambda m: m.step)
    a.plot([m.step + 1 for m in h], [m.value for m in h], lw=3, marker="o",
           label=r["tags.mlflow.runName"], alpha=0.95)
a.set(title="PyTorch runs: validation AUC per epoch", xlabel="epoch", ylabel="val AUC")
a.legend(facecolor=CARD, edgecolor="#33416e", labelcolor=TEXT)
a.grid(alpha=0.15)
names = runs["tags.mlflow.runName"][::-1]
colors = [TORCH if f == "pytorch" else TF for f in runs["tags.framework"][::-1]]
b.barh(names, runs["metrics.val_auc"][::-1], color=colors)
lo = runs["metrics.val_auc"].min() - 0.01
b.set_xlim(lo, runs["metrics.val_auc"].max() + 0.006)
for y, v in enumerate(runs["metrics.val_auc"][::-1]):
    b.text(v + 0.0005, y, f"{v:.4f}", va="center", color=TEXT, fontsize=14)
b.set(title="Leaderboard (orange = TensorFlow)", xlabel="val AUC")
fig.tight_layout()
fig.savefig(out / "mlflow_runs.png", dpi=110)

rep = json.load(open(DATA / "drift_report.json"))
ref, _ = load_gold("test")
cur = prod_batch()
fig, (a, b) = plt.subplots(1, 2, figsize=(16, 7.2), gridspec_kw={"width_ratios": [1.1, 1]})
psi = np.array([rep["psi"][f] for f in FEATURES])
a.barh(FEATURES[::-1], psi[::-1], color=[RED if p > 0.2 else YEL if p > 0.1 else CYAN for p in psi[::-1]])
a.axvline(0.1, color=YEL, ls="--", lw=2)
a.axvline(0.2, color=RED, ls="--", lw=2)
a.set(title="PSI per feature (red = drift)", xlabel="Population Stability Index")
bins = np.arange(0, 9) - 0.5
a2 = cur["frequency_90d"].clip(upper=7)
b.hist(np.clip(ref[:, 1], 0, 7), bins, density=True, alpha=0.75, color=CYAN, label="validated (Jan)")
b.hist(a2, bins, density=True, alpha=0.6, color=PINK, label="this quarter (Apr)")
b.set(title="frequency_90d: before vs now", xlabel="orders in last 90 days (7 = 7+)", ylabel="share of customers")
b.legend(facecolor=CARD, edgecolor="#33416e", labelcolor=TEXT)
fig.tight_layout()
fig.savefig(out / "drift.png", dpi=110)
print("charts:", sorted(p.name for p in out.iterdir()))
