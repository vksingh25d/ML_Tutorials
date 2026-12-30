import sys

import pandas as pd

sys.path.append("../../..")  # the template root, where retailpulse/ lives
from retailpulse.data_gen import generate
from rp_events import simulate_product_events

bronze = generate("data/bronze", lines=2_000_000)          # same seed-42 sample as Episode 1
customers = pd.read_parquet(f"{bronze}/customers.parquet").drop_duplicates("customer_id")
products = pd.read_parquet(f"{bronze}/products.parquet")

events = simulate_product_events(customers, products, seed=42)   # product clickstream
print(events.head(4).to_string(index=False))

# Implicit feedback: nobody rated anything, but a purchase says more than a view
events["strength"] = events.event.map({"view": 1, "add_to_cart": 3, "purchase": 5})

# Time split, never random (Episode 5): learn the past, predict the future
events["split"] = "train"
events.loc[events.event_ts >= "2024-07-01", "split"] = "val"
events.loc[events.event_ts >= "2024-10-01", "split"] = "test"

pairs = events[events.split == "train"].groupby(["customer_id", "sku_id"]).strength.sum()
cells = len(customers) * len(products)
print(f"\nevents {len(events):,} | customers {len(customers):,} | products {len(products):,}")
print("split:", events.split.value_counts().to_dict())
print(f"train customer-SKU pairs {len(pairs):,} of {cells:,} cells = {len(pairs) / cells:.2%} filled")

top = pairs.groupby("sku_id").size().sort_values(ascending=False)
print(f"top 10% of SKUs get {top.head(len(top) // 10).sum() / top.sum():.0%} of interactions")

events.to_parquet("data/gold/customer_sku_interactions.parquet", index=False)
customers.to_parquet("data/gold/customers.parquet", index=False)
products.to_parquet("data/gold/products.parquet", index=False)
