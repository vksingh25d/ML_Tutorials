"""Recreate the upstream layers this episode starts from (Episodes 3-5), at laptop scale.

bronze.* (data_gen.py) -> silver.* (typed, deduplicated, USD, UTC) -> gold.customer_features
Three time-based snapshots: train (2023-10-01), val (2024-01-01), test (2024-04-01). Seed 42.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[3]))  # template root
from retailpulse.data_gen import generate
from lifecycle import add_lifecycles

DATA = Path("data")
FX_USD = {"USD": 1.0, "EUR": 1.09, "GBP": 1.27, "INR": 0.012}
SNAPSHOTS = {"train": "2023-10-01", "val": "2024-01-01", "test": "2024-04-01"}


def silver(bronze):
    cust = pd.read_parquet(bronze / "customers.parquet").drop_duplicates("customer_id")
    tx = pd.read_parquet(bronze / "transactions.parquet").dropna(subset=["unit_price"])
    tx["event_ts"] = pd.to_datetime(tx["event_ts"], utc=True)
    tx["is_return"] = tx["quantity"] < 0
    tx["amount_usd"] = tx["quantity"].abs() * tx["unit_price"] * tx["currency"].map(FX_USD)
    tx["currency"] = "USD"
    clicks = pd.read_json(bronze / "clickstream.json", lines=True)
    clicks["event_ts"] = pd.to_datetime(clicks.pop("ts"), unit="s", utc=True)
    reviews = pd.read_json(bronze / "reviews.json", lines=True).drop_duplicates("review_id")
    out = DATA / "silver"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in {"customers": cust, "transactions": tx, "clickstream": clicks, "reviews": reviews}.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    return cust, tx, clicks, reviews


def features(cutoff, cust, tx, clicks, reviews):
    c = pd.Timestamp(cutoff, tz="UTC")
    past = tx[tx.event_ts <= c]
    buys = past[~past.is_return]
    last90 = buys[buys.event_ts > c - pd.Timedelta(days=90)]
    g = pd.DataFrame(index=cust.loc[cust.signup_date <= cutoff, "customer_id"])
    g["recency_days"] = (c - buys.groupby("customer_id").event_ts.max()).dt.days
    g["frequency_90d"] = last90.groupby("customer_id").size()
    g["monetary_90d"] = last90.groupby("customer_id").amount_usd.sum()
    g["avg_basket"] = buys.groupby("customer_id").amount_usd.mean()
    g["return_rate"] = past.groupby("customer_id").is_return.mean()
    recent = clicks[(clicks.event_ts <= c) & (clicks.event_ts > c - pd.Timedelta(days=30))]
    g["sessions_30d"] = recent.groupby("customer_id").session_id.nunique()
    g["tenure_days"] = (pd.Timestamp(cutoff) - cust.set_index("customer_id").signup_date).dt.days
    g["review_sentiment"] = ((reviews.rating - 3) / 2).groupby(reviews.customer_id).mean()
    future = tx[(tx.event_ts > c) & (tx.event_ts <= c + pd.Timedelta(days=90)) & ~tx.is_return]
    g = g[g.recency_days <= 365].fillna(0)  # active customers only
    g["churned_next_90d"] = (~g.index.isin(future.customer_id)).astype(int)
    g["snapshot_date"] = cutoff
    return g.reset_index()


def main():
    bronze = generate(DATA / "bronze", lines=2_000_000)
    add_lifecycles(bronze)
    cust, tx, clicks, reviews = silver(bronze)
    parts = []
    for split, cutoff in SNAPSHOTS.items():
        f = features(cutoff, cust, tx, clicks, reviews)
        f["split"] = split
        parts.append(f)
    gold = pd.concat(parts, ignore_index=True)
    (DATA / "gold").mkdir(parents=True, exist_ok=True)
    gold.to_parquet(DATA / "gold" / "customer_features.parquet", index=False)
    print(gold.groupby("split").agg(rows=("customer_id", "size"), churn_rate=("churned_next_90d", "mean")))


if __name__ == "__main__":
    np.random.seed(42)
    main()
