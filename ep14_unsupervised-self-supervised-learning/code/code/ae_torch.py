import pandas as pd
import torch
from torch import nn

torch.manual_seed(42)
df = pd.read_parquet("data/gold/fraud_features.parquet")
FEATS = [c for c in df.columns if c.startswith("f_")]
X = torch.tensor(df[FEATS].values)  # all lines, NO labels used

model = nn.Sequential(
    nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 2),  # encoder -> code
    nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 5))  # decoder -> rebuild
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(3):
    for xb in torch.split(X[torch.randperm(len(X))], 1024):
        loss = nn.functional.huber_loss(model(xb), xb)  # robust to extremes
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"epoch {epoch + 1}  reconstruction loss {loss.item():.4f}")

with torch.no_grad():  # anomaly score = reconstruction error
    df["score"] = ((model(X) - X) ** 2).mean(dim=1).numpy()
torch.save(model.state_dict(), "models/fraud_autoencoder_torch.pt")
df[["line_id", "score"]].to_parquet("data/gold/fraud_scores_torch.parquet")
