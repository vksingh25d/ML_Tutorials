"""Shared by every Episode 6 script: the Gold contract and its time-based splits."""
import pandas as pd

SEED = 42
TARGET = "churned_next_90d"
FEATURES = ["recency_days", "frequency_90d", "monetary_90d", "avg_basket",
            "return_rate", "sessions_30d", "tenure_days", "review_sentiment"]


def load_splits(path="data/gold/customer_features.parquet"):
    gold = pd.read_parquet(path)
    return {s: (d[FEATURES], d[TARGET]) for s, d in gold.groupby("split")}
