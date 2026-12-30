import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.metrics import f1_score, precision_score, recall_score
from torch import nn

from churn_data import make_loaders
from churn_loop import evaluate
from churn_model import ChurnMLP

ckpt = torch.load("models/churn_mlp_torch.pt")
model = ChurnMLP(n_features=len(ckpt["features"]))
model.load_state_dict(ckpt["state_dict"])

loaders, _, _ = make_loaders()
loss_fn = nn.BCEWithLogitsLoss()
_, auc, p, y = evaluate(model, loaders["test"], loss_fn)
p, y = p.ravel(), y.ravel()
pred = (p >= 0.5).astype(int)

print(f"Test customers {len(y):,}   churn rate {y.mean():.3f}")
print(f"ROC-AUC   {auc:.4f}")
print(f"PR-AUC    {average_precision_score(y, p):.4f}")
print(f"Precision {precision_score(y, pred):.3f}")
print(f"Recall    {recall_score(y, pred):.3f}")
print(f"F1        {f1_score(y, pred):.3f}")
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
print(f"TP {tp:,}  FP {fp:,}  FN {fn:,}  TN {tn:,}")

top = p.argsort()[::-1][: len(p) // 10]  # 10% riskiest
print(f"Top 10% riskiest: {y[top].mean():.1%} churn"
      f"  (lift {y[top].mean() / y.mean():.2f}x)")
