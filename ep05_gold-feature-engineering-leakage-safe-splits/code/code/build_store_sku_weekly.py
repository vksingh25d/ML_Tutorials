import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from spark_session import get_spark

spark = get_spark()
read = lambda t: spark.read.parquet(f"data/silver/{t}")
tx, products = read("transactions"), read("products")

# Small lookup tables: holiday weeks and a seeded promo calendar
weeks = pd.date_range("2020-12-28", "2024-12-30", freq="W-MON")
holidays = pd.to_datetime([f"{y}-{md}" for y in range(2021, 2025)
                           for md in ("01-01", "07-04", "11-25", "12-25")])
hol_weeks = holidays.to_period("W-SUN").start_time
calendar = spark.createDataFrame(pd.DataFrame({
    "week": weeks.date, "holiday_flag": weeks.isin(hol_weeks).astype(int)}))
rng = np.random.default_rng(42)  # ~8% of category-weeks on promo
cats = sorted(r.category for r in products.select("category").distinct().collect())
promos = spark.createDataFrame(pd.DataFrame(
    [(c, w, int(rng.random() < 0.08)) for c in cats for w in weeks.date],
    columns=["category", "week", "promo_flag"]))

weekly = (tx.where(~F.col("is_return"))
          .withColumn("week", F.to_date(F.date_trunc("week", "event_ts")))
          .groupBy("store_id", "sku_id", "week")
          .agg(F.sum("quantity").alias("units"),
               F.round(F.sum("line_total_usd") / F.sum("quantity"), 2)
                .alias("price"))
          .join(F.broadcast(products.select("sku_id", "category")), "sku_id")
          .join(F.broadcast(promos), ["category", "week"])
          .join(F.broadcast(calendar), "week")
          .select("store_id", "sku_id", "week", "units", "price",
                  "promo_flag", "holiday_flag"))

weekly.write.format("delta").mode("overwrite").save("data/gold/store_sku_weekly")
weekly.toPandas().to_parquet("data/gold/store_sku_weekly.parquet")
g = spark.read.format("delta").load("data/gold/store_sku_weekly")
print(f"gold.store_sku_weekly: {g.count():,} rows, "
      f"{g.select('week').distinct().count()} weeks")
g.where("store_id = 7").orderBy("week", "sku_id").show(5)
