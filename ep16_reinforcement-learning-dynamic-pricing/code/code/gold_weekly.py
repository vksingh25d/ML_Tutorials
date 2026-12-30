import sys
import pandas as pd
sys.path.append("../../..")  # template root
from retailpulse.data_gen import generate

# Rebuild Bronze -> Silver -> Gold (episodes 3-5), seed 42
bronze = generate("data/bronze", lines=2_000_000)
tx = pd.read_parquet(bronze / "transactions.parquet")
prod = pd.read_parquet(bronze / "products.parquet")
tx = tx[(tx.quantity > 0) & tx.unit_price.notna()].drop_duplicates()

# gold.store_sku_weekly (the table episode 11 forecasts)
tx["week"] = tx.event_ts.dt.to_period("W-SUN").dt.start_time
gold = (tx.groupby(["store_id", "sku_id", "week"])
          .agg(units=("quantity", "sum"), price=("unit_price", "mean"))
          .reset_index())
gold["promo_flag"] = 0
iso = gold.week.dt.isocalendar().week
gold["holiday_flag"] = iso.isin([47, 48, 51, 52]).astype(int)

# Pricing view: Electronics, all stores, one row per week
elec = gold.merge(prod[["sku_id", "category"]], on="sku_id")
elec = elec[elec.category == "Electronics"]
weekly = (elec.groupby("week")
            .agg(units=("units", "sum"), price=("price", "mean"),
                 holiday_flag=("holiday_flag", "max"))
            .iloc[1:-1])                      # drop partial weeks
weekly.to_parquet("data/electronics_weekly.parquet")

print(f"gold.store_sku_weekly: {len(gold):,} rows")
print(f"Electronics weeks:     {len(weekly)}")
print(f"Avg units per week:    {weekly.units.mean():,.0f}")
print(f"Avg list price:        ${weekly.price.mean():.2f}")
n_prices = tx.groupby("sku_id").unit_price.nunique().max()
print(f"Prices tried per SKU:  {n_prices}  (never tested!)")
