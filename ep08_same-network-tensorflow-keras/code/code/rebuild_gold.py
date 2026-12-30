"""Catch-up: rebuild Silver + gold.customer_features from the Bronze sample."""
import sys
from pathlib import Path
import pandas as pd
sys.path.append("../../..")  # template root
from retailpulse.data_gen import generate
from lifecycle import add_lifecycles

bronze = generate("data/bronze", lines=2_000_000)  # seed 42
add_lifecycles(bronze)  # shared step: customers fade out, then leave
tx = pd.read_parquet(bronze / "transactions.parquet").dropna(subset=["unit_price"])
cust = pd.read_parquet(bronze / "customers.parquet").drop_duplicates("customer_id")
clicks = pd.read_json(bronze / "clickstream.json", lines=True)
clicks["ts"] = pd.to_datetime(clicks.ts, unit="s")
reviews = pd.read_json(bronze / "reviews.json", lines=True)
FX = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "INR": 0.012}
tx["amount_usd"] = tx.quantity * tx.unit_price * tx.currency.map(FX)
DAY = pd.Timedelta(days=1)


def snapshot(cutoff):
    c = pd.Timestamp(cutoff)
    past, nxt = tx[tx.event_ts < c], tx[(tx.event_ts >= c) & (tx.event_ts < c + 90 * DAY)]
    p90 = past[past.event_ts >= c - 90 * DAY]
    by = past.groupby("customer_id")
    cu = cust[cust.signup_date < c].set_index("customer_id")
    active = past[past.event_ts >= c - 365 * DAY].customer_id.unique()
    g = pd.DataFrame(index=cu.index[cu.index.isin(active)])
    g["tenure_days"] = (c - cu.signup_date).dt.days
    g["recency_days"] = (c - by.event_ts.max()).dt.days
    g["frequency_90d"] = p90.groupby("customer_id").order_id.nunique()
    g["monetary_90d"] = p90.groupby("customer_id").amount_usd.sum()
    g["avg_basket"] = past.groupby(["customer_id", "order_id"]).amount_usd.sum().groupby(level=0).mean()
    g["return_rate"] = (past.quantity < 0).groupby(past.customer_id).mean()
    s30 = clicks[(clicks.ts >= c - 30 * DAY) & (clicks.ts < c)]
    g["sessions_30d"] = s30.groupby("customer_id").session_id.nunique()
    g["review_sentiment"] = (reviews.groupby("customer_id").rating.mean() - 3) / 2
    g["recency_days"] = g.recency_days.fillna(g.tenure_days)
    g = g.fillna(0)
    g["churned_next_90d"] = (~g.index.isin(nxt.customer_id)).astype("int8")
    return g.reset_index().assign(snapshot=c)


# Time-based splits: train on the oldest snapshot, test on the newest
gold = pd.concat([snapshot("2023-12-01").assign(split="train"),
                  snapshot("2024-03-01").assign(split="val"),
                  snapshot("2024-06-01").assign(split="test")])
Path("data/gold").mkdir(parents=True, exist_ok=True)
gold.to_parquet("data/gold/customer_features.parquet", index=False)
print(gold.groupby("split", sort=False).agg(rows=("customer_id", "size"),
      churn_rate=("churned_next_90d", "mean")).round(3).to_string())
print("Columns:", ", ".join(gold.columns[:10]))
