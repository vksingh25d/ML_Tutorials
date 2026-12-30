"""Rebuild the tables this episode starts from (Episodes 3-5 recipe, laptop sample, seed 42).

bronze (data_gen.py + lifecycle.py) -> silver (deduplicated, USD, UTC) -> gold.customer_features with
leakage-safe, time-based train / val / test snapshots. Run once: python prepare_gold.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.append("../../..")  # template root
from retailpulse.data_gen import generate
from lifecycle import add_lifecycles

DATA = Path("data")
FX_TO_USD = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "INR": 0.012}
SNAPSHOTS = {"train": "2023-12-01", "val": "2024-03-01", "test": "2024-06-01"}
COLUMNS = ["customer_id", "recency_days", "frequency_90d", "monetary_90d", "avg_basket", "return_rate",
           "sessions_30d", "tenure_days", "review_sentiment", "churned_next_90d", "snapshot_date", "split"]


def build_silver():
    bronze = DATA / "bronze"
    if not (bronze / "transactions.parquet").exists():
        generate(str(bronze), lines=2_000_000)
        add_lifecycles(bronze)  # shared seeded lifecycles: activity fades, then stops
    cust = pd.read_parquet(bronze / "customers.parquet").drop_duplicates("customer_id")
    cust["signup_date"] = pd.to_datetime(cust.signup_date, utc=True)
    prod = pd.read_parquet(bronze / "products.parquet")
    tx = pd.read_parquet(bronze / "transactions.parquet").drop_duplicates()
    tx["unit_price"] = tx.unit_price.fillna(tx.sku_id.map(prod.set_index("sku_id").price))
    tx["is_return"] = tx.quantity < 0
    tx["amount_usd"] = tx.quantity * tx.unit_price * tx.currency.map(FX_TO_USD)
    tx["event_ts"] = pd.to_datetime(tx.event_ts, utc=True)
    clicks = pd.read_json(bronze / "clickstream.json", lines=True)
    clicks["event_ts"] = pd.to_datetime(clicks.ts, unit="s", utc=True)
    reviews = pd.read_json(bronze / "reviews.json", lines=True)
    silver = DATA / "silver"
    silver.mkdir(parents=True, exist_ok=True)
    for name, df in {"customers": cust, "transactions": tx, "clickstream": clicks, "reviews": reviews}.items():
        df.to_parquet(silver / f"{name}.parquet", index=False)
    return cust, tx, clicks, reviews


def snapshot(cutoff, split, cust, tx, clicks, reviews):
    t, day = pd.Timestamp(cutoff, tz="UTC"), pd.Timedelta(days=1)
    hist = tx[tx.event_ts < t]
    last90 = hist[hist.event_ts >= t - 90 * day]
    future = tx[(tx.event_ts >= t) & (tx.event_ts < t + 90 * day) & ~tx.is_return]
    g = hist.groupby("customer_id")
    f = pd.DataFrame({"recency_days": (t - g.event_ts.max()).dt.days,
                      "avg_basket": g.amount_usd.sum() / g.order_id.nunique(),
                      "return_rate": g.is_return.mean()})
    f["frequency_90d"] = last90.groupby("customer_id").order_id.nunique()
    f["monetary_90d"] = last90.groupby("customer_id").amount_usd.sum()
    recent = clicks[(clicks.event_ts >= t - 30 * day) & (clicks.event_ts < t)]
    f["sessions_30d"] = recent.groupby("customer_id").session_id.nunique()
    f["tenure_days"] = (t - cust.set_index("customer_id").signup_date).dt.days
    f["review_sentiment"] = (reviews.groupby("customer_id").rating.mean() - 3) / 2
    f = f.fillna(0)
    f = f[(f.tenure_days >= 0) & (f.recency_days <= 365)]  # active customers only
    f["churned_next_90d"] = (~f.index.isin(future.customer_id)).astype("int8")
    f["snapshot_date"], f["split"] = t.date().isoformat(), split
    return f.reset_index()[COLUMNS]


if __name__ == "__main__":
    cust, tx, clicks, reviews = build_silver()
    gold = pd.concat([snapshot(c, s, cust, tx, clicks, reviews) for s, c in SNAPSHOTS.items()], ignore_index=True)
    out = DATA / "gold"
    out.mkdir(parents=True, exist_ok=True)
    gold.round(4).to_parquet(out / "customer_features.parquet", index=False)
    print(gold.groupby("split").churned_next_90d.agg(["size", "mean"]).round(3))
