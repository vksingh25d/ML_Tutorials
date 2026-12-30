"""Shared helpers for Episode 18: paths, the gold feature contract, and the churn models (PyTorch + Keras)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT.parents[2]
DATA, MODELS = ROOT / "data", ROOT / "models"
FEATURES = ["recency_days", "frequency_90d", "monetary_90d", "avg_basket",
            "return_rate", "sessions_30d", "tenure_days", "review_sentiment"]
TARGET = "churned_next_90d"
SEED = 42
MLFLOW_URI = f"sqlite:///{ROOT / 'mlflow.db'}"


def load_gold(split):
    df = pd.read_parquet(DATA / "gold" / "customer_features.parquet")
    df = df[df.split == split]
    return df[FEATURES].to_numpy(np.float32), df[TARGET].to_numpy(np.float32)


def stats(X):
    return X.mean(0), X.std(0) + 1e-6


def torch_model(mean, std, hidden=64):
    import torch
    from torch import nn

    class ChurnMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.tensor(mean))
            self.register_buffer("std", torch.tensor(std))
            self.net = nn.Sequential(nn.Linear(len(FEATURES), hidden), nn.ReLU(), nn.Dropout(0.1),
                                     nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))

        def forward(self, x):
            return torch.sigmoid(self.net((x - self.mean) / self.std)).squeeze(-1)
    torch.manual_seed(SEED)
    return ChurnMLP()


def train_torch(model, X, y, Xv, yv, lr=1e-3, epochs=6, on_epoch=None):
    import torch
    from sklearn.metrics import roc_auc_score
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCELoss()
    Xt, yt = torch.tensor(X), torch.tensor(y)
    g = torch.Generator().manual_seed(SEED)
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xt), generator=g).split(512):
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            auc = roc_auc_score(yv, model(torch.tensor(Xv)).numpy())
        if on_epoch:
            on_epoch(ep, float(loss), auc)
    return model, auc


def keras_model(X, hidden=64):
    import keras
    keras.utils.set_random_seed(SEED)
    norm = keras.layers.Normalization()
    norm.adapt(X)
    return keras.Sequential([keras.Input((len(FEATURES),)), norm,
                             keras.layers.Dense(hidden, activation="relu"), keras.layers.Dropout(0.1),
                             keras.layers.Dense(hidden // 2, activation="relu"),
                             keras.layers.Dense(1, activation="sigmoid")])


def prod_batch():
    """The newest quarter as the pipeline delivers it. Simulated market shift: a rival launched
    same-day delivery, and about half of customers now shop less often with RetailPulse."""
    df = pd.read_parquet(DATA / "gold" / "customer_features.parquet")
    df = df[df.split == "prod"].reset_index(drop=True)
    hit = np.random.default_rng(SEED).random(len(df)) < 0.5
    df.loc[hit, "frequency_90d"] = (df.loc[hit, "frequency_90d"] * 0.3).round()
    df.loc[hit, "monetary_90d"] *= 0.3
    df.loc[hit, "sessions_30d"] = (df.loc[hit, "sessions_30d"] * 0.3).round()
    df.loc[hit, "recency_days"] += 60
    return df
