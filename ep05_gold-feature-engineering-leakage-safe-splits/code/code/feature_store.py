import pandas as pd

# 1) Register the feature view once: entity, time, TTL, owner
view = {
    "name": "gold.customer_features",
    "entity": "customer_id",
    "timestamp": "snapshot_date",
    "ttl_days": 92,
    "owner": "retailpulse-ml",
    "features": ["recency_days", "frequency_90d", "monetary_90d",
                 "avg_basket", "return_rate", "sessions_30d"],
    "static": ["review_sentiment"],  # no event time in the sample
}
store = pd.read_parquet("data/gold/customer_features.parquet",
                        columns=["customer_id", "snapshot_date",
                                 *view["features"]])
store["snapshot_date"] = pd.to_datetime(store.snapshot_date)

# 2) Point-in-time lookup: "what did we know at that moment?"
asks = pd.DataFrame({"customer_id": [1, 1, 1],
                     "asked_at": pd.to_datetime(
                         ["2023-11-15", "2024-02-10", "2024-05-20"])})
store["snapshot_date"] = store.snapshot_date.astype(asks.asked_at.dtype)
answer = pd.merge_asof(
    asks.sort_values("asked_at"), store.sort_values("snapshot_date"),
    left_on="asked_at", right_on="snapshot_date", by="customer_id",
    direction="backward",  # never look forward in time
    tolerance=pd.Timedelta(days=view["ttl_days"]))
print(answer[["customer_id", "asked_at", "snapshot_date",
              "recency_days", "frequency_90d", "monetary_90d"]]
      .round({"monetary_90d": 1}).to_string(index=False))
