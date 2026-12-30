import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

FEATS = ["recency_days", "frequency_90d", "monetary_90d", "avg_basket",
         "return_rate", "sessions_30d", "tenure_days", "review_sentiment"]
gold = pd.read_parquet("data/gold/customer_features.parquet")
train = gold[gold.split == "train"]
mu, sd = train[FEATS].mean(), train[FEATS].std()  # fit on TRAIN only


def to_dataset(df):
    X = ((df[FEATS] - mu) / sd).values
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(df.churned_next_90d.values, dtype=torch.float32)
    return TensorDataset(X, y)


pos = train.churned_next_90d.mean()
pos_weight = torch.tensor((1 - pos) / pos)  # up-weight the rare class
loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
torch.manual_seed(42)
loader = DataLoader(to_dataset(train), batch_size=1024, shuffle=True)
X, y = next(iter(loader))
print(f"torch batch {tuple(X.shape)}  churn={y.mean():.3f}  "
      f"pos_weight={pos_weight:.2f}")
