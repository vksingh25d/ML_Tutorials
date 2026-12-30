"""Rebuild what Episode 17 needs from earlier episodes (Ep 01, 04, 05, 12) using the shared contracts. Seed 42."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from retailpulse.data_gen import generate  # noqa: E402

D = Path("data")
if not (D / "bronze/products.parquet").exists():
    generate(D / "bronze")
(D / "silver").mkdir(parents=True, exist_ok=True)
(D / "gold").mkdir(parents=True, exist_ok=True)

prod = pd.read_parquet(D / "bronze/products.parquet").drop_duplicates("sku_id")
prod.to_parquet(D / "silver/products.parquet", index=False)
cust = pd.read_parquet(D / "bronze/customers.parquet").drop_duplicates("customer_id")
cust.to_parquet(D / "silver/customers.parquet", index=False)
stores = pd.read_csv(D / "bronze/stores.csv").drop_duplicates("store_id")
stores.to_parquet(D / "silver/stores.parquet", index=False)

rev = pd.read_json(D / "bronze/reviews.json", lines=True).drop_duplicates("review_id")
rev["text"] = rev.text.str.strip()
rev.to_parquet(D / "silver/reviews.parquet", index=False)
# gold.review_text (Ep 12 contract): label 1 = positive (rating >= 4)
gold_rev = rev.assign(label=(rev.rating >= 4).astype(int))[["review_id", "sku_id", "text", "rating", "label"]]
gold_rev.to_parquet(D / "gold/review_text.parquet", index=False)

# gold.store_sku_weekly (Ep 05 contract), last 8 weeks only: what the agent's stock tool reads
tx = pd.read_parquet(D / "bronze/transactions.parquet", columns=["store_id", "sku_id", "event_ts", "quantity", "unit_price"])
tx = tx[(tx.quantity > 0) & tx.unit_price.notna()]
tx = tx[tx.event_ts >= tx.event_ts.max() - pd.Timedelta(weeks=8)]
tx["week"] = tx.event_ts.dt.to_period("W").dt.start_time
wk = tx.groupby(["store_id", "sku_id", "week"], as_index=False).agg(units=("quantity", "sum"), price=("unit_price", "mean"))
wk["promo_flag"] = 0
wk["holiday_flag"] = 0
wk.to_parquet(D / "gold/store_sku_weekly.parquet", index=False)
print("silver.products", len(prod), "| gold.review_text", len(gold_rev), "| gold.store_sku_weekly", len(wk))
