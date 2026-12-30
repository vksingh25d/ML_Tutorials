import pandas as pd

gold = pd.read_parquet("data/gold/customer_features.parquet")
print("gold.customer_features:", gold.shape)

FEATURES = ["recency_days", "frequency_90d", "monetary_90d",
            "avg_basket", "return_rate", "sessions_30d",
            "tenure_days", "review_sentiment"]
TARGET = "churned_next_90d"

by_split = gold.groupby("split")[TARGET].agg(["size", "mean"])
print(by_split.loc[["train", "val", "test"]].round(3))

print(gold[FEATURES].describe().T[["mean", "std", "max"]].round(2))
