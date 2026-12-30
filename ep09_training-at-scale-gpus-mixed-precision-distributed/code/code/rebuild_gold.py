"""Recreate the upstream layers from the series contracts: Bronze (Ep 1/3) + shared customer lifecycles -> Silver (Ep 4) -> gold.customer_features (Ep 5)."""
import sys

import pandas as pd

sys.path.append("../../..")  # template root
from retailpulse.data_gen import generate
from common import DATA, FEATURES, GOLD, LABEL
from lifecycle import add_lifecycles

bronze = add_lifecycles(generate(DATA / "bronze", lines=2_000_000))
FX = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "INR": 0.012}

# Silver: dedupe, drop missing prices, normalise currency to USD
cust = pd.read_parquet(bronze / "customers.parquet").drop_duplicates("customer_id")
tx = pd.read_parquet(bronze / "transactions.parquet").dropna(subset=["unit_price"]).drop_duplicates()
tx["amount_usd"] = tx.quantity * tx.unit_price * tx.currency.map(FX)
rev = pd.read_json(bronze / "reviews.json", lines=True)
clk = pd.read_json(bronze / "clickstream.json", lines=True)
clk["event_ts"] = pd.to_datetime(clk.ts, unit="s", utc=True).dt.tz_localize(None)

# Gold: features up to the cutoff, label = no purchase in the next 90 days
cutoff = pd.Timestamp("2024-10-02")
d90 = pd.Timedelta(days=90)
hist, fut = tx[tx.event_ts < cutoff], tx[(tx.event_ts >= cutoff) & (tx.event_ts < cutoff + d90)]
last90 = hist[hist.event_ts >= cutoff - d90]
g = hist.groupby("customer_id")
gold = pd.DataFrame({
    "recency_days": (cutoff - g.event_ts.max()).dt.days,
    "frequency_90d": last90.groupby("customer_id").order_id.nunique(),
    "monetary_90d": last90.groupby("customer_id").amount_usd.sum(),
    "avg_basket": hist.groupby(["customer_id", "order_id"]).amount_usd.sum().groupby("customer_id").mean(),
    "return_rate": (hist.quantity < 0).groupby(hist.customer_id).mean(),
    "sessions_30d": clk[clk.event_ts >= clk.event_ts.max() - pd.Timedelta(days=30)].groupby("customer_id").session_id.nunique(),
    "tenure_days": (cutoff - cust.set_index("customer_id").signup_date).dt.days,
    "review_sentiment": ((rev.rating - 3) / 2).groupby(rev.customer_id).mean(),
})
active = hist[hist.event_ts >= cutoff - pd.Timedelta(days=365)].customer_id.unique()
gold = gold[gold.index.isin(active)].fillna(0.0)                 # active customers only
gold[LABEL] = (~gold.index.isin(fut.customer_id.unique())).astype("int8")
gold = gold.rename_axis("customer_id").reset_index()[["customer_id"] + FEATURES + [LABEL]]
GOLD.parent.mkdir(parents=True, exist_ok=True)
gold.to_parquet(GOLD, index=False)
print(f"gold.customer_features: {len(gold):,} customers, churn rate {gold[LABEL].mean():.1%}")
print(gold.head(3).round(2).to_string(index=False))
