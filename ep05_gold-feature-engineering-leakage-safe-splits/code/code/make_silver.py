"""Rebuild the Silver layer from the Bronze sample (shortcut for viewers who start at Episode 5).
Same contract as Episode 4: typed, de-duplicated, prices in USD, event_ts in UTC. Seed 42."""
import sys
from pathlib import Path

import pandas as pd

sys.path.append("../../..")  # template root
from retailpulse.data_gen import generate
from lifecycle import add_lifecycles

FX_TO_USD = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "INR": 0.012}
bronze = Path("data/bronze")
if not (bronze / "transactions.parquet").exists():
    generate(str(bronze), lines=2_000_000)
    add_lifecycles(bronze)  # shared seeded churn behaviour (once)
silver = Path("data/silver")

cust = pd.read_parquet(bronze / "customers.parquet").drop_duplicates("customer_id")
prod = pd.read_parquet(bronze / "products.parquet")
stores = pd.read_csv(bronze / "stores.csv")

tx = pd.read_parquet(bronze / "transactions.parquet").drop_duplicates()
tx["unit_price"] = tx.unit_price.fillna(tx.sku_id.map(prod.set_index("sku_id").price))
tx["is_return"] = tx.quantity < 0
tx["unit_price_usd"] = (tx.unit_price * tx.currency.map(FX_TO_USD)).round(4)
tx["line_total_usd"] = (tx.quantity * tx.unit_price_usd).round(4)
tx["event_ts"] = tx.event_ts.dt.tz_localize("UTC")
tx["currency"] = "USD"
tx = tx.drop(columns="unit_price")

clicks = pd.read_json(bronze / "clickstream.json", lines=True).drop_duplicates()
clicks["event_ts"] = pd.to_datetime(clicks.pop("ts"), unit="s", utc=True)

reviews = pd.read_json(bronze / "reviews.json", lines=True).drop_duplicates("review_id")
reviews["text"] = reviews.text.str.strip()

for name, df in [("customers", cust), ("products", prod), ("stores", stores),
                 ("transactions", tx), ("clickstream", clicks), ("reviews", reviews)]:
    (silver / name).mkdir(parents=True, exist_ok=True)
    df.to_parquet(silver / name / "part-0.parquet", index=False)
    print(f"silver.{name:<13}{len(df):>11,} rows")
