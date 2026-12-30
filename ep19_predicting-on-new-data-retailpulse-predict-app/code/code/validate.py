"""Gate 1: check the new drop BEFORE any model sees it."""

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from pipeline import FX_USD

LAND = "data/landing/2025-01-07"
tx = pd.read_parquet(f"{LAND}/transactions.parquet")
contract = pq.read_schema("data/bronze/transactions.parquet").names
print(
    "Schema matches bronze contract:",
    sorted(tx.columns) == sorted(contract),
)

checks = {
    "known currency": tx.currency.isin(FX_USD),
    "customer_id present": tx.customer_id.notna(),
    "event_ts inside the week": tx.event_ts.between(
        "2025-01-01", "2025-01-08"
    ),
    "price not negative": ~(tx.unit_price < 0),
}
for name, ok in checks.items():
    print(f"  {name:<26}{(~ok).sum():>5} bad rows")
good = pd.concat(checks, axis=1).all(axis=1)

reviews = pd.read_json(f"{LAND}/reviews.json", lines=True)
images = pd.read_csv(f"{LAND}/images.csv")
sizes = {Image.open(p).size for p in images.image_path}
empty = (reviews.text.str.strip() == "").sum()
print(f"  {'reviews with empty text':<26}{empty:>5}")
print(f"  {'image sizes':<26}{str(sizes):>5}")

tx[~good].to_parquet(f"{LAND}/quarantine.parquet", index=False)
tx[good].astype({"customer_id": "int64"}).to_parquet(
    f"{LAND}/transactions_valid.parquet", index=False
)
bad = ~good
print(
    f"Passed {good.sum():,} rows | quarantined"
    f" {bad.sum():,} ({bad.mean():.1%})"
)
