import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

FEATURES = ["recency_days", "frequency_90d", "monetary_90d",
            "avg_basket", "return_rate", "sessions_30d",
            "tenure_days", "review_sentiment"]
TARGET = "churned_next_90d"
GOLD = "data/gold/customer_features.parquet"


class ChurnDataset(Dataset):
    def __init__(self, df, mean, std):
        x = (df[FEATURES].to_numpy("float32") - mean) / std
        self.x = torch.tensor(x, dtype=torch.float32)
        y = df[TARGET].to_numpy("float32")
        self.y = torch.tensor(y).unsqueeze(1)    # shape (N, 1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def make_loaders(path=GOLD, batch_size=512):
    gold = pd.read_parquet(path)
    parts = {s: gold[gold.split == s] for s in ["train", "val", "test"]}
    train_x = parts["train"][FEATURES].to_numpy("float32")
    mean, std = train_x.mean(0), train_x.std(0) + 1e-6   # train only!
    loaders = {}
    for split, df in parts.items():
        ds = ChurnDataset(df, mean, std)
        loaders[split] = DataLoader(ds, batch_size=batch_size,
                                    shuffle=(split == "train"))
    return loaders, mean, std


if __name__ == "__main__":
    torch.manual_seed(42)
    loaders, mean, std = make_loaders()
    for split, dl in loaders.items():
        n = len(dl.dataset)
        print(f"{split:5s} {n:>7,} customers  {len(dl):>3} batches")
    x, y = next(iter(loaders["train"]))
    print("x batch:", tuple(x.shape), x.dtype)
    print("y batch:", tuple(y.shape), "churn", round(y.mean().item(), 3))
    print("row 0:", x[0].numpy().round(2))
