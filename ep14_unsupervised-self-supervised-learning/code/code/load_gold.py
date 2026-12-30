import pandas as pd
from gold_rebuild import ensure_gold  # rebuilds Episode 5 output if missing

gold = ensure_gold("data")  # gold.customer_features
print(f"Customers: {len(gold):,}  Columns: {gold.shape[1]}")

FEATS = ["recency_days", "frequency_90d", "monetary_90d", "avg_basket",
         "return_rate", "sessions_30d", "tenure_days", "review_sentiment"]
stats = gold[FEATS].agg(["mean", "std", "max"]).T.round(2)
print(stats.to_string())
# No label column is used today: churned_next_90d stays aside
