import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.preprocessing import StandardScaler

torch.manual_seed(7)
gold = pd.read_parquet("data/gold/customer_features.parquet")
X = torch.tensor(StandardScaler().fit_transform(gold.iloc[:, 1:9]),
                 dtype=torch.float32)
enc = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 16))
enc.load_state_dict(torch.load("models/customer_encoder_ssl.pt"))

ids = torch.randperm(len(X))[:1000]  # 1,000 customers, profiles damaged:
swap = torch.rand(1000, 8) < 0.25  # about 2 of 8 fields replaced
other = X[torch.randint(len(X), (1000, 8)), torch.arange(8)]
noisy = torch.where(swap, other, X[ids])

def found_in_top10(space):  # search all 100,000 customers
    db, q = F.normalize(space(X), dim=1), F.normalize(space(noisy), dim=1)
    top = (q @ db.T).topk(10, dim=1).indices
    return (top == ids[:, None]).any(dim=1).float().mean().item()

with torch.no_grad():
    for name, fn in [("Raw features ", lambda x: x), ("SSL embedding", enc)]:
        print(f"{name}: right customer in top 10 = {found_in_top10(fn):.0%}")
