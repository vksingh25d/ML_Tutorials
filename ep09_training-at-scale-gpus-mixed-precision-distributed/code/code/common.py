"""Shared helpers for Episode 9: gold.customer_features and the churn MLP (Ep 7 / Ep 8) in both frameworks."""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DATA = Path("data")
GOLD = DATA / "gold" / "customer_features.parquet"
SHARDS = DATA / "gold" / "customer_features_shards"
MODELS = DATA / "models"
FEATURES = ["recency_days", "frequency_90d", "monetary_90d", "avg_basket",
            "return_rate", "sessions_30d", "tenure_days", "review_sentiment"]
LABEL = "churned_next_90d"


def split(df):
    """Same split as Ep 7/8: 80% train, 20% validation, seed 42, scaled with train statistics."""
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(df))
    cut = int(0.8 * len(df))
    x = df[FEATURES].to_numpy(np.float32)
    y = df[LABEL].to_numpy(np.float32)
    mu, sd = x[idx[:cut]].mean(0), x[idx[:cut]].std(0) + 1e-6
    x = (x - mu) / sd
    return x[idx[:cut]], y[idx[:cut]], x[idx[cut:]], y[idx[cut:]], (mu, sd)


def load_xy(path=GOLD):
    return split(pd.read_parquet(path))


def torch_mlp(width=64):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(len(FEATURES), width), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(width, width // 2), nn.ReLU(), nn.Linear(width // 2, 1))


def keras_mlp(width=64):
    import keras
    return keras.Sequential([keras.Input((len(FEATURES),)), keras.layers.Dense(width, activation="relu"),
                             keras.layers.Dropout(0.2), keras.layers.Dense(width // 2, activation="relu"),
                             keras.layers.Dense(1, activation="sigmoid", dtype="float32")])


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return round(float(roc_auc_score(y, p)), 3)
