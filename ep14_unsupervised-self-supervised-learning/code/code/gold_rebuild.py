"""Rebuild the Episode 4/5 handoff from the Bronze sample if it is missing:
silver.transactions and gold.customer_features (series contract, seed 42)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[3]))  # template root
from retailpulse.data_gen import generate  # noqa: E402

FX = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "INR": 0.012}
CUTOFF = pd.Timestamp("2024-07-01")  # features before, churn label in the 90 days after


def silver(root):
    b = root / "bronze"
    if not (b / "transactions.parquet").exists():
        generate(str(b), lines=2_000_000)
    s = root / "silver"
    s.mkdir(parents=True, exist_ok=True)
    tx = pd.read_parquet(b / "transactions.parquet").drop_duplicates()
    tx = tx.dropna(subset=["unit_price"]).reset_index(drop=True)
    tx["amount_usd"] = tx.quantity * tx.unit_price * tx.currency.map(FX)
    tx.insert(0, "line_id", np.arange(1, len(tx) + 1))
    tx.to_parquet(s / "transactions.parquet", index=False)
    cust = pd.read_parquet(b / "customers.parquet").drop_duplicates("customer_id")
    cust.to_parquet(s / "customers.parquet", index=False)
    pd.read_parquet(b / "products.parquet").to_parquet(s / "products.parquet", index=False)
    clicks = pd.read_json(b / "clickstream.json", lines=True)
    clicks["event_ts"] = pd.to_datetime(clicks.ts, unit="s", utc=True).dt.tz_localize(None)
    clicks.drop(columns="ts").to_parquet(s / "clickstream.parquet", index=False)
    pd.read_json(b / "reviews.json", lines=True).to_parquet(s / "reviews.parquet", index=False)
    return s


def gold(root):
    s = root / "silver"
    if not (s / "transactions.parquet").exists():
        silver(root)
    tx = pd.read_parquet(s / "transactions.parquet")
    cust = pd.read_parquet(s / "customers.parquet")
    clicks = pd.read_parquet(s / "clickstream.parquet")
    rev = pd.read_parquet(s / "reviews.parquet")
    hist = tx[tx.event_ts < CUTOFF]
    last90 = hist[hist.event_ts >= CUTOFF - pd.Timedelta(days=90)]
    future = tx[(tx.event_ts >= CUTOFF) & (tx.event_ts < CUTOFF + pd.Timedelta(days=90))]
    g = cust[["customer_id", "signup_date"]].set_index("customer_id")
    g["recency_days"] = (CUTOFF - hist.groupby("customer_id").event_ts.max()).dt.days
    g["recency_days"] = g.recency_days.fillna((CUTOFF - pd.Timestamp("2021-01-01")).days)
    g["frequency_90d"] = last90.groupby("customer_id").size()
    g["monetary_90d"] = last90.groupby("customer_id").amount_usd.sum().round(2)
    g["avg_basket"] = hist.groupby("customer_id").amount_usd.mean().round(2)
    g["return_rate"] = (hist.quantity < 0).groupby(hist.customer_id).mean().round(4)
    c30 = clicks[(clicks.event_ts < CUTOFF) & (clicks.event_ts >= CUTOFF - pd.Timedelta(days=30))]
    g["sessions_30d"] = c30.groupby("customer_id").session_id.nunique()
    g["tenure_days"] = (CUTOFF - g.signup_date).dt.days.clip(lower=0)
    g["review_sentiment"] = ((rev.rating - 3) / 2).groupby(rev.customer_id).mean().round(3)
    g["churned_next_90d"] = (~g.index.isin(future.customer_id.unique())).astype(int)
    g = g.drop(columns="signup_date").fillna(0).reset_index()
    for c in ["frequency_90d", "sessions_30d", "recency_days", "tenure_days"]:
        g[c] = g[c].astype(int)
    out = root / "gold"
    out.mkdir(parents=True, exist_ok=True)
    g.to_parquet(out / "customer_features.parquet", index=False)
    return g


def ensure_gold(root="data"):
    root = Path(root)
    f = root / "gold" / "customer_features.parquet"
    return pd.read_parquet(f) if f.exists() else gold(root)


if __name__ == "__main__":
    print(ensure_gold().describe().T.round(2))
