import pandas as pd

gold = pd.read_parquet("data/gold/store_sku_weekly.parquet")
store, sku = gold.store_id.min(), gold.sku_id.iloc[0]
one = gold[(gold.store_id == store) & (gold.sku_id == sku)]
one = one.set_index("week")[["units", "promo_flag", "holiday_flag"]]

one["lag_1"] = one.units.shift(1)                  # last week
one["lag_52"] = one.units.shift(52)                # same week last year
one["avg_4"] = one.units.shift(1).rolling(4).mean()  # last 4 weeks

print(one.loc["2022-11-14":"2022-12-26"].to_string())
