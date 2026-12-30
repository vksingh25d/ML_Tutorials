"""Shared by both frameworks: load one split of gold.customer_features."""
import pandas as pd

FEATURES = ["recency_days", "frequency_90d", "monetary_90d", "avg_basket",
            "return_rate", "sessions_30d", "tenure_days", "review_sentiment"]
LABEL = "churned_next_90d"
GOLD = "data/gold/customer_features.parquet"


def load_split(name):
    g = pd.read_parquet(GOLD)
    d = g[g.split == name]
    return d[FEATURES].to_numpy("float32"), d[LABEL].to_numpy("float32")
