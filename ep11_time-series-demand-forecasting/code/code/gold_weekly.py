"""Rebuild gold.store_sku_weekly (the Episode 5 contract) on a laptop. Seed 42."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append("../../..")  # template root
from retailpulse.data_gen import generate
from common import GOLD, SEED, holiday_lifts

bronze = Path("data/bronze")
if not (bronze / "transactions.parquet").exists():
    generate(str(bronze))
tx = pd.read_parquet(bronze / "transactions.parquet", columns=["store_id", "sku_id"])
products = pd.read_parquet(bronze / "products.parquet")
stores = pd.read_csv(bronze / "stores.csv")
pairs = tx.store_id.nunique() * tx.sku_id.nunique()
print(f"Bronze: {len(tx):,} lines / {pairs:,} store-SKU pairs = {len(tx) / pairs:.1f} each in 4 years")

# Laptop sample is too thin per store-SKU, so simulate realistic weekly demand
rng = np.random.default_rng(SEED)
weeks = pd.date_range("2021-01-04", periods=208, freq="W-MON")
lifts = {k: v for y in range(2021, 2025) for k, v in holiday_lifts(y).items()}
holiday = np.array([lifts.get(w.date(), 1.0) for w in weeks])
peak = {"Toys": 50, "Electronics": 48, "Sports": 26, "Fashion": 14,
        "Home": 40, "Beauty": 50, "Grocery": 51, "Books": 36}
skus = products.sample(10, random_state=SEED)
rows = []
for store in np.sort(rng.choice(stores.store_id, 100, replace=False)):
    store_size = rng.lognormal(0, 0.35)
    for sku in skus.itertuples():
        t = np.arange(len(weeks))
        season = 1 + 0.3 * np.cos(2 * np.pi * (weeks.isocalendar().week.to_numpy() - peak[sku.category]) / 52)
        promo = rng.random(len(weeks)) < 0.10
        price = sku.price * 1.03 ** (t / 52) * np.where(promo, 0.8, 1.0)
        lift = np.where(promo, 0.8 ** -rng.uniform(1.2, 2.8), 1.0)
        mean = 25 * store_size * rng.lognormal(0, 0.5) * (1 + rng.normal(0.06, 0.08)) ** (t / 52)
        units = rng.poisson(mean * season * holiday * lift * rng.gamma(8, 1 / 8, len(weeks)))
        rows.append(pd.DataFrame({"store_id": store, "sku_id": sku.sku_id, "week": weeks, "units": units,
                                  "price": price.round(2), "promo_flag": promo.astype(int),
                                  "holiday_flag": (holiday > 1).astype(int)}))
gold = pd.concat(rows, ignore_index=True)
Path(GOLD).parent.mkdir(parents=True, exist_ok=True)
gold.to_parquet(GOLD, index=False)

print(f"gold.store_sku_weekly: {len(gold):,} rows, {gold.groupby(['store_id', 'sku_id']).ngroups:,} series")
print(f"Weeks: {weeks[0].date()} to {weeks[-1].date()} ({len(weeks)})")
print(gold.head(3).to_string(index=False))
print(f"Avg units/week: {gold.units.mean():.1f}   promo weeks: {gold.promo_flag.mean():.1%}")
