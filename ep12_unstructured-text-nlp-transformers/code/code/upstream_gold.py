"""Stand-in for Episode 5's gold.customer_features contract (recreated so this episode runs on its own)."""
import pandas as pd
tx = pd.read_parquet("data/bronze/transactions.parquet")
tx = tx[(tx.quantity > 0) & tx.unit_price.notna()].drop_duplicates()
tx["amount"] = tx.quantity * tx.unit_price
now = tx.event_ts.max()
g = tx.groupby("customer_id")
feat = pd.DataFrame({"recency_days": (now - g.event_ts.max()).dt.days, "frequency": g.order_id.nunique(),
                     "monetary": g.amount.sum().round(2)}).reset_index()
feat["review_sentiment"] = 0.0
feat.to_parquet("data/gold/customer_features.parquet")
print("gold.customer_features:", feat.shape)
