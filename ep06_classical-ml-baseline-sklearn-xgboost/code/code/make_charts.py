"""Charts for the video, from the real saved models (dark theme to match the series)."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve, roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from common import FEATURES, load_splits
from threshold import LOST_VALUE, OFFER_COST, cost

BG, FG, GRID = "#0d1121", "#e2e8f0", "#33416e"
COL = {"LogReg": "#22d3ee", "RandomForest": "#a78bfa", "XGBoost": "#fb923c"}
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID, "axes.labelcolor": FG,
                     "xtick.color": FG, "ytick.color": FG, "text.color": FG, "font.size": 15, "axes.titlesize": 18,
                     "axes.titleweight": "bold", "grid.color": GRID, "legend.facecolor": BG, "legend.edgecolor": GRID})
OUT = "../charts"
S = load_splits()
(X_va, y_va), (X_te, y_te) = S["val"], S["test"]
xgb = XGBClassifier()
xgb.load_model("models/churn_baseline_xgb.json")
models = {"LogReg": joblib.load("models/churn_baseline_logreg.joblib"),
          "RandomForest": joblib.load("models/churn_baseline_rf.joblib"), "XGBoost": xgb}
P = {k: m.predict_proba(X_te)[:, 1] for k, m in models.items()}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7.2))
for k, p in P.items():
    fpr, tpr, _ = roc_curve(y_te, p)
    a1.plot(fpr, tpr, lw=3, color=COL[k], label=f"{k}  AUC {roc_auc_score(y_te, p):.3f}")
    pr, rc, _ = precision_recall_curve(y_te, p)
    a2.plot(rc, pr, lw=3, color=COL[k], label=f"{k}  AP {average_precision_score(y_te, p):.3f}")
a1.plot([0, 1], [0, 1], "--", color="#94a3b8", label="Random guess  AUC 0.500")
a2.axhline(y_te.mean(), ls="--", color="#94a3b8", label=f"Random guess  AP {y_te.mean():.3f}")
a1.set(title="ROC curve (test)", xlabel="False positive rate", ylabel="True positive rate (recall)")
a2.set(title="Precision-Recall curve (test)", xlabel="Recall", ylabel="Precision", ylim=(0, 1))
for a in (a1, a2):
    a.grid(alpha=0.5)
    a.legend(loc="lower right" if a is a1 else "lower left", fontsize=13)
fig.tight_layout()
fig.savefig(f"{OUT}/roc_pr.png", dpi=110)

fig, ax = plt.subplots(figsize=(8.5, 7.2))
cm = confusion_matrix(y_te, (P["XGBoost"] >= 0.5).astype(int))
ax.imshow(cm, cmap="magma", alpha=0.85)
names = [["TN", "FP"], ["FN", "TP"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{names[i][j]}\n{cm[i, j]:,}", ha="center", va="center", fontsize=26, fontweight="bold",
                color="white" if cm[i, j] < cm.max() * 0.6 else "#0d1121")
ax.set_xticks([0, 1], ["Predicted: stays", "Predicted: churns"])
ax.set_yticks([0, 1], ["Actually stays", "Actually churns"])
ax.set_title("XGBoost confusion matrix (test, threshold 0.5)")
fig.tight_layout()
fig.savefig(f"{OUT}/confusion_matrix.png", dpi=110)

fig, ax = plt.subplots(figsize=(10, 7.2))
imp = xgb.get_booster().get_score(importance_type="gain")
vals = np.array([imp.get(f, 0.0) for f in FEATURES])
order = np.argsort(vals)
ax.barh(np.array(FEATURES)[order], vals[order] / vals.sum(), color="#fb923c")
ax.set(title="XGBoost feature importance (share of gain)", xlabel="Share of total gain")
ax.grid(axis="x", alpha=0.5)
fig.tight_layout()
fig.savefig(f"{OUT}/feature_importance.png", dpi=110)

p_va = xgb.predict_proba(X_va)[:, 1]
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
cv = np.array([cost(y_va.values, p_va, t) for t in grid]) / len(y_va) * 1000
best = grid[cv.argmin()]
fig, ax = plt.subplots(figsize=(10, 7.2))
ax.plot(grid, cv, lw=3, color="#22d3ee")
ax.axvline(0.5, ls="--", color="#94a3b8")
ax.axvline(best, color="#34d399", lw=2)
ax.scatter([best], [cv.min()], s=160, color="#34d399", zorder=5)
ax.annotate(f"Best {best:.2f}: \\${cv.min():,.0f} per 1k", (best, cv.min()), xytext=(0.64, cv.min() + 0.45 * (cv.max() - cv.min())), color="#34d399", fontsize=16, arrowprops=dict(arrowstyle="->", color="#34d399"))
ax.annotate("Default 0.50", (0.5, cv.max()), xytext=(8, -10), textcoords="offset points", color="#94a3b8", fontsize=14, bbox=dict(boxstyle="round,pad=0.3", fc=ax.get_facecolor(), ec="none"))
ax.set(title=f"Business cost vs threshold (validation)\nvoucher \\${OFFER_COST}, lost customer \\${LOST_VALUE}",
       xlabel="Threshold: contact if churn probability >=", ylabel="Cost per 1,000 customers ($)")
ax.grid(alpha=0.5)
fig.tight_layout()
fig.savefig(f"{OUT}/cost_threshold.png", dpi=110)
print("charts saved")
