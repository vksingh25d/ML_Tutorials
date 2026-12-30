from spark_session import get_spark

spark = get_spark()
silver = {name: spark.read.parquet(f"data/silver/{name}")
          for name in ["customers", "transactions",
                       "clickstream", "reviews"]}

for name, df in silver.items():
    print(f"silver.{name:<13} {df.count():>10,} rows")

tx = silver["transactions"]
cols = ["customer_id", "event_ts", "quantity", "line_total_usd"]
print(tx.select(cols).limit(3).toPandas().round(2)
        .to_string(index=False))
