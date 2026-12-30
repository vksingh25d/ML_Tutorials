import json
import keras
import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from common import load_split

Xte, yte = load_split("test")  # newest snapshot, never seen
T = 0.40  # flag anyone above the average churn rate (40%)

# PyTorch saves weights, not code: re-declare the class
class ChurnMLP(torch.nn.Module):  # same as train_torch.py
    def __init__(self):
        super().__init__()
        L, R, D = torch.nn.Linear, torch.nn.ReLU, torch.nn.Dropout
        self.net = torch.nn.Sequential(L(8, 64), R(), D(0.2),
                                       L(64, 32), R(), D(0.2), L(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

ck = torch.load("models/churn_mlp_torch.pt", weights_only=False)
tm = ChurnMLP()
tm.load_state_dict(ck["state"])
tm.eval()
with torch.no_grad():
    x = torch.tensor((Xte - ck["mu"]) / ck["sd"])
    p_torch = torch.sigmoid(tm(x)).numpy()

# Keras: one call, scaling is inside the model
km = keras.models.load_model("models/churn_mlp_keras.keras")
p_keras = km.predict(Xte, batch_size=4096, verbose=0).ravel()

# Episode 6 baseline: XGBoost on the same features
Xtr, ytr = load_split("train")
xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                    random_state=42).fit(Xtr, ytr)
p_xgb = xgb.predict_proba(Xte)[:, 1]

print(f"{'model':<9}{'ROC-AUC':>8}{'PR-AUC':>8}{'F1':>7}{'Acc':>7}")
for name, p in [("PyTorch", p_torch), ("Keras", p_keras), ("XGBoost", p_xgb)]:
    yhat = p >= T
    print(f"{name:<9}{roc_auc_score(yte, p):>8.4f}{average_precision_score(yte, p):>8.4f}"
          f"{f1_score(yte, yhat):>7.3f}{accuracy_score(yte, yhat):>7.3f}")
agree = ((p_torch >= T) == (p_keras >= T)).mean()
print(f"Torch vs Keras: same decision {agree:.1%}, "
      f"corr {np.corrcoef(p_torch, p_keras)[0, 1]:.3f}")
print("Params:", sum(p.numel() for p in tm.parameters()), "vs",
      sum(int(np.prod(w.shape)) for w in km.trainable_weights))
np.savez("models/test_preds.npz", y=yte, torch=p_torch, keras=p_keras, xgb=p_xgb)
