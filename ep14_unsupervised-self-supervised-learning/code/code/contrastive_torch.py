import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.preprocessing import StandardScaler

torch.manual_seed(42)
gold = pd.read_parquet("data/gold/customer_features.parquet")
X = torch.tensor(StandardScaler().fit_transform(gold.iloc[:, 1:9]),
                 dtype=torch.float32)  # 8 features, NO labels

def view(x, p=0.4):  # corrupt 40% of cells with values from other rows
    swap = torch.rand_like(x) < p
    other = x[torch.randint(len(x), x.shape), torch.arange(x.shape[1])]
    return torch.where(swap, other, x)

enc = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 16))
opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
for step in range(1, 4001):
    xb = X[torch.randint(len(X), (512,))]
    z1 = F.normalize(enc(view(xb)), dim=1)  # two views of the
    z2 = F.normalize(enc(view(xb)), dim=1)  # same 512 customers
    logits = z1 @ z2.T / 0.2  # similarity of every pair
    loss = F.cross_entropy(logits, torch.arange(512))  # find your twin
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 1000 == 0:
        print(f"step {step}  contrastive loss {loss.item():.3f}")
torch.save(enc.state_dict(), "models/customer_encoder_ssl.pt")
with torch.no_grad():
    pd.DataFrame(enc(X).numpy()).assign(customer_id=gold.customer_id) \
      .to_parquet("data/gold/customer_embeddings.parquet")
