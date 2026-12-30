import copy
import json
from pathlib import Path

import torch
from torch import nn

from churn_data import FEATURES, make_loaders
from churn_loop import evaluate, train_one_epoch
from churn_model import ChurnMLP

torch.manual_seed(42)
loaders, mean, std = make_loaders()
model = ChurnMLP(n_features=len(FEATURES))

y = loaders["train"].dataset.y
pos_weight = (1 - y.mean()) / y.mean()   # churners are rarer
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
print(f"pos_weight = {pos_weight.item():.2f}")

best, best_state, wait, patience = float("inf"), None, 0, 5
history, train_dl, val_dl = [], loaders["train"], loaders["val"]
for epoch in range(1, 101):
    train_loss = train_one_epoch(model, train_dl, loss_fn, optimizer)
    val_loss, val_auc, _, _ = evaluate(model, val_dl, loss_fn)
    history.append([epoch, train_loss, val_loss, val_auc])
    improved = val_loss < best - 1e-4
    if improved:
        best, wait = val_loss, 0
        best_state = copy.deepcopy(model.state_dict())
    else:
        wait += 1
    mark = "  *" if improved else ""
    print(f"epoch {epoch:2d}  train {train_loss:.4f}  "
          f"val {val_loss:.4f}  auc {val_auc:.4f}{mark}")
    if wait == patience:
        print(f"Early stopping: {patience} epochs without improvement")
        break

Path("models").mkdir(exist_ok=True)
torch.save({"state_dict": best_state, "features": FEATURES,
            "mean": mean.tolist(), "std": std.tolist()},
           "models/churn_mlp_torch.pt")
json.dump(history, open("models/churn_mlp_history.json", "w"))
print(f"Saved churn_mlp_torch.pt  (best val loss {best:.4f})")
