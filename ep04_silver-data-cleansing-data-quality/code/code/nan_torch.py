import pandas as pd, torch
from deltalake import DeltaTable

bronze = pd.read_parquet("data/bronze/transactions.parquet")
silver = DeltaTable("data/silver/transactions").to_pandas()
cols = ["quantity", "unit_price"]

w = torch.zeros(2, requires_grad=True)
for name, df in [("bronze", bronze), ("silver", silver)]:
    x = torch.tensor(df[cols].to_numpy()[:100_000],
                     dtype=torch.float32)
    y = x[:, 0] * x[:, 1]                 # target: line amount
    loss = ((x @ w - y) ** 2).mean()
    loss.backward()
    grad = [round(g, 1) for g in w.grad.tolist()]
    print(f"{name}: loss={loss.item():.1f}  grad={grad}")
    w.grad = None
