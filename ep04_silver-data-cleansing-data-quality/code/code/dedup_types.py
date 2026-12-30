from pyspark.sql import functions as F, Window
from common import get_spark, load_bronze, write, STAGE

spark = get_spark()
b = load_bronze(spark)

# 1. Deduplicate: exactly ONE row per business key
latest = (Window.partitionBy("customer_id")
          .orderBy(F.desc("signup_date")))
cust = (b["customers"]
        .withColumn("rn", F.row_number().over(latest))
        .filter("rn = 1").drop("rn"))
tx = b["transactions"].dropDuplicates()

# 2. Fix types: every column gets the type it deserves
cust = cust.withColumn("age", F.col("age").cast("int"))
stores = b["stores"].withColumn("store_id",
                                F.col("store_id").cast("int"))
clicks = (b["clickstream"]
          .withColumn("event_ts", F.timestamp_seconds("ts"))
          .drop("ts"))
reviews = b["reviews"].withColumn("rating",
                                  F.col("rating").cast("tinyint"))

# 3. Nulls and signs: make the meaning explicit, never guess
cust = cust.withColumn("age_missing", F.col("age").isNull())
tx = (tx.withColumn("is_return", F.col("quantity") < 0)
        .withColumn("quantity", F.abs("quantity")))

out = {"customers": cust, "products": b["products"],
       "stores": stores, "transactions": tx,
       "clickstream": clicks, "reviews": reviews}
for name, df in out.items():
    write(df, f"{STAGE}/{name}")
    print(f"{name:<13}{b[name].count():>10,} -> {df.count():>10,}")
print("returns flagged:  ", tx.filter("is_return").count())
print("age missing:      ", cust.filter("age_missing").count())
print("store_id:  string -> int")
print("clicks.ts: bigint -> timestamp")
