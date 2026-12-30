import json, time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from common import load_split
torch.manual_seed(42)

# 1. Data: scale with train stats, batch with DataLoader
Xtr, ytr = load_split("train")
Xva, yva = load_split("val")
mu, sd = Xtr.mean(0), Xtr.std(0)
def scale(x): return torch.tensor((x - mu) / sd)
train_dl = DataLoader(TensorDataset(scale(Xtr),
    torch.tensor(ytr)), batch_size=512, shuffle=True)

# 2. Model: subclass nn.Module
class ChurnMLP(nn.Module):
    def __init__(self, n_in=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1))  # logits

    def forward(self, x):
        return self.net(x).squeeze(-1)

model = ChurnMLP()

# 3. Loss + optimizer
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

# 4. Train: write the loop + early stopping yourself
best, wait, hist, t0 = 0.0, 0, [], time.time()
for epoch in range(1, 31):
    model.train()
    total = 0.0
    for xb, yb in train_dl:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        total += loss.item() * len(xb)
    model.eval()
    with torch.no_grad():
        auc = roc_auc_score(yva, model(scale(Xva)).numpy())
    hist.append(auc)
    print(f"epoch {epoch:2d}  loss {total / len(Xtr):.4f}  val_auc {auc:.4f}")
    if auc > best:
        best, wait = auc, 0
        torch.save({"state": model.state_dict(), "mu": mu, "sd": sd},
                   "models/churn_mlp_torch.pt")
    else:
        wait += 1
        if wait == 5:
            break

# 5. Save
secs = time.time() - t0
print(f"best val_auc {best:.4f}  ({secs:.0f}s)")
json.dump({"val_auc": hist, "secs": secs}, open("models/hist_torch.json", "w"))
