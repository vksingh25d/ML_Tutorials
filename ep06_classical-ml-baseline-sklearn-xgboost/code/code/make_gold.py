"""Rebuild gold.customer_features from Bronze (Episodes 3-5 in one script, pandas, seed 42)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.append("../../..")  # template root
from retailpulse.data_gen import generate
from lifecycle import add_lifecycles  # shared seeded churn behaviour (Episode 10 session)

FX_TO_USD = {"USD": 1.0, "GBP": 1.27, "EUR": 1.08, "INR": 0.012}
SNAPSHOTS = {"train": "2023-12-31", "val": "2024-03-31", "test": "2024-06-30"}
DAY = pd.Timedelta(days=1)
def silver(bronze):
    cust = pd.read_parquet(bronze / "customers.parquet").drop_duplicates("customer_id")
    prod = pd.read_parquet(bronze / "products.parquet").set_index("sku_id")
    tx = pd.read_parquet(bronze / "transactions.parquet").drop_duplicates()
    tx["unit_price"] = tx.unit_price.fillna(tx.sku_id.map(prod.price))
    tx["is_return"] = (tx.quantity < 0).astype(int)
    tx["amount_usd"] = tx.quantity * tx.unit_price * tx.currency.map(FX_TO_USD)
    clicks = pd.read_json(bronze / "clickstream.json", lines=True)
    clicks["event_ts"] = pd.to_datetime(clicks.ts, unit="s")
    rev = pd.read_json(bronze / "reviews.json", lines=True)
    sentiment = ((rev.rating - 3) / 2).groupby(rev.customer_id).mean()
    return cust, tx, clicks, sentiment


def snapshot(cut, cust, tx, clicks, sentiment):
    cut = pd.Timestamp(cut) + DAY  # features use events strictly before this
    past, future = tx[tx.event_ts < cut], tx[(tx.event_ts >= cut) & (tx.event_ts < cut + 90 * DAY)]
    last365, last90 = past[past.event_ts >= cut - 365 * DAY], past[past.event_ts >= cut - 90 * DAY]
    c = cust.set_index("customer_id")
    c = c[c.signup_date < cut]
    c = c[c.index.isin(last365.customer_id)]  # active in the last 12 months
    g365, g90 = last365.groupby("customer_id"), last90.groupby("customer_id")
    f = pd.DataFrame(index=c.index)
    f["recency_days"] = (cut - past.groupby("customer_id").event_ts.max()).dt.days
    f["frequency_90d"] = g90.order_id.nunique()
    f["monetary_90d"] = g90.amount_usd.sum()
    f["avg_basket"] = g365.amount_usd.sum() / g365.order_id.nunique()
    f["return_rate"] = g365.is_return.mean()
    s30 = clicks[(clicks.event_ts < cut) & (clicks.event_ts >= cut - 30 * DAY)]
    f["sessions_30d"] = s30.groupby("customer_id").session_id.nunique()
    f["tenure_days"] = (cut - c.signup_date).dt.days
    f["review_sentiment"] = sentiment
    f = f.reindex(c.index).fillna(0.0)
    f["churned_next_90d"] = (~f.index.isin(future.customer_id)).astype(int)
    return f.reset_index()


def main(out="data"):
    bronze = add_lifecycles(generate(f"{out}/bronze"))
    cust, tx, clicks, sentiment = silver(Path(bronze))
    parts = []
    for split, cut in SNAPSHOTS.items():
        f = snapshot(cut, cust, tx, clicks, sentiment)
        f["snapshot_date"], f["split"] = pd.Timestamp(cut), split
        parts.append(f)
    gold = pd.concat(parts, ignore_index=True)
    Path(f"{out}/gold").mkdir(parents=True, exist_ok=True)
    gold.to_parquet(f"{out}/gold/customer_features.parquet", index=False)
    print(f"gold.customer_features -> {len(gold):,} rows")


if __name__ == "__main__":
    main()
