import numpy as np
import pandas as pd

FEATURES = ["recency_days", "frequency_90d", "monetary_90d",
            "avg_basket", "return_rate", "sessions_30d",
            "tenure_days", "review_sentiment"]
SKEWED = ["frequency_90d", "monetary_90d", "avg_basket", "sessions_30d"]
GOLD = "data/gold/customer_features.parquet"


def load_splits(n_train=None):
    gold = pd.read_parquet(GOLD)
    gold[SKEWED] = np.log1p(gold[SKEWED])
    tr = gold[gold.split == "train"]
    if n_train:  # small slice, to make overfitting visible
        tr = tr.sample(n_train, random_state=42)
    mu, sd = tr[FEATURES].mean(), tr[FEATURES].std()  # train only

    def xy(df):
        X = ((df[FEATURES] - mu) / sd).to_numpy("float32")
        return X, df["churned_next_90d"].to_numpy("float32")

    va, te = gold[gold.split == "val"], gold[gold.split == "test"]
    return xy(tr), xy(va), xy(te)


if __name__ == "__main__":
    for name, (X, y) in zip(["train", "val", "test"], load_splits()):
        print(f"{name:5s} X={X.shape}  churn rate={y.mean():.1%}")
