import sys
import numpy as np
import pandas as pd
from rp_mlops import DATA, TEMPLATE, TARGET
sys.path.append(str(TEMPLATE))
from retailpulse.data_gen import generate  # Ep 01 Bronze generator
from lifecycle import add_lifecycles          # shared customer-lifecycle step

b = DATA / "bronze"
if not (b / "transactions.parquet").exists():
    add_lifecycles(generate(b, lines=2_000_000))

# Silver (Ep 04): dedupe, drop missing prices, convert to USD
FX = {"USD": 1.0, "GBP": 1.27, "EUR": 1.08, "INR": 0.012}
tx = pd.read_parquet(b / "transactions.parquet").drop_duplicates()
tx = tx.dropna(subset=["unit_price"])
tx["usd"] = tx.quantity * tx.unit_price * tx.currency.map(FX)
cust = pd.read_parquet(b / "customers.parquet").drop_duplicates("customer_id")
rev = pd.read_json(b / "reviews.json", lines=True)
clk = pd.read_json(b / "clickstream.json", lines=True)
clk["ts"] = pd.to_datetime(clk.ts, unit="s")

# Gold (Ep 05): one leakage-safe snapshot per cutoff date
def snapshot(cut, split):
    c, d90 = pd.Timestamp(cut), pd.Timedelta(days=90)
    past, fut = tx[tx.event_ts < c], tx[(tx.event_ts >= c) & (tx.event_ts < c + d90)]
    g, r90 = past.groupby("customer_id"), past[past.event_ts >= c - d90].groupby("customer_id")
    f = pd.DataFrame({"recency_days": (c - g.event_ts.max()).dt.days,
                      "frequency_90d": r90.order_id.nunique(), "monetary_90d": r90.usd.sum(),
                      "avg_basket": g.usd.sum() / g.order_id.nunique(),
                      "return_rate": (past.quantity < 0).groupby(past.customer_id).mean()})
    s30 = clk[(clk.ts < c) & (clk.ts >= c - pd.Timedelta(days=30))]
    f["sessions_30d"] = s30.groupby("customer_id").session_id.nunique()
    f["tenure_days"] = (c - cust.set_index("customer_id").signup_date).dt.days
    f["review_sentiment"] = ((rev.rating - 3) / 2).groupby(rev.customer_id).mean()
    f = f.loc[g.size().index].fillna(0)
    f = f[f.recency_days <= 365]                     # active customers only
    f[TARGET] = (~f.index.isin(fut.customer_id)).astype(int)
    return f.assign(split=split, snapshot_date=c).reset_index()

cuts = {"train": "2023-07-08", "val": "2023-10-06", "test": "2024-01-04", "prod": "2024-04-03"}
gold = pd.concat([snapshot(c, s) for s, c in cuts.items()])
(DATA / "gold").mkdir(parents=True, exist_ok=True)
gold.to_parquet(DATA / "gold" / "customer_features.parquet", index=False)
print(gold.groupby("split", sort=False)[TARGET].agg(rows="size", churn_rate="mean").round(3))
