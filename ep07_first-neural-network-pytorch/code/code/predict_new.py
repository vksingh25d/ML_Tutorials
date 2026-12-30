import pandas as pd
import torch

from churn_model import ChurnMLP

ckpt = torch.load("models/churn_mlp_torch.pt")   # reload from disk
model = ChurnMLP(n_features=len(ckpt["features"]))
model.load_state_dict(ckpt["state_dict"])
model.eval()

new_customers = pd.DataFrame({          # never seen in training
    "recency_days":     [2, 60, 420],
    "frequency_90d":    [5, 1, 0],
    "monetary_90d":     [480.0, 90.0, 0.0],
    "avg_basket":       [96.0, 80.0, 72.0],
    "return_rate":      [0.0, 0.0, 0.0],
    "sessions_30d":     [1, 0, 0],
    "tenure_days":      [1500, 900, 300],
    "review_sentiment": [0.75, 0.0, -0.5],
}, index=["Asha", "Ben", "Carla"])

mean, std = torch.tensor(ckpt["mean"]), torch.tensor(ckpt["std"])
x = torch.tensor(new_customers[ckpt["features"]].to_numpy("float32"))
x = (x - mean) / std                    # same scaling as training
with torch.no_grad():
    risk = torch.sigmoid(model(x)).squeeze(1)

for name, r in zip(new_customers.index, risk):
    action = "win-back offer" if r >= 0.5 else "no action"
    print(f"{name:6s} churn risk {r:.2f}  ->  {action}")
