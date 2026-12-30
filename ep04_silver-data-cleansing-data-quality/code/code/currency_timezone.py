from pyspark.sql import functions as F
from common import get_spark, read, write, STAGE

FX_TO_USD = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "INR": 0.012}
STORE_TZ = {"US": "America/New_York", "UK": "Europe/London",
            "IN": "Asia/Kolkata", "DE": "Europe/Berlin",
            "FR": "Europe/Paris", "BR": "America/Sao_Paulo",
            "JP": "Asia/Tokyo", "CA": "America/Toronto",
            "AU": "Australia/Sydney", "MX": "America/Mexico_City"}

spark = get_spark()
fx = spark.createDataFrame([*FX_TO_USD.items()], ["currency", "fx"])
tz = spark.createDataFrame([*STORE_TZ.items()], ["country", "tz"])
stores = read(spark, f"{STAGE}/stores").join(tz, "country")
tx = read(spark, f"{STAGE}/transactions")

price, local = F.col("orig_unit_price"), F.col("local_ts")
tx = (tx.join(F.broadcast(fx), "currency", "left")
        .join(F.broadcast(stores), "store_id", "left")
        .withColumnRenamed("currency", "orig_currency")
        .withColumnRenamed("unit_price", "orig_unit_price")
        .withColumn("unit_price", F.round(price * F.col("fx"), 2))
        .withColumn("currency", F.lit("USD"))
        .withColumnRenamed("event_ts", "local_ts")
        .withColumn("event_ts", F.to_utc_timestamp(
            local.cast("timestamp"), F.col("tz"))))
write(tx, f"{STAGE}/transactions_usd")

cur = [r[0] for r in tx.select("currency").distinct().collect()]
print("currencies after:", cur)
print("no FX rate:      ", tx.filter("fx IS NULL").count())
print("no store tz:     ", tx.filter("tz IS NULL").count())
ex = (tx.filter("orig_currency = 'GBP' AND tz = 'Asia/Tokyo'")
        .orderBy("local_ts").first())
print("-- one order line, before -> after --")
print(f"price  {ex.orig_unit_price:>7.2f} GBP -> "
      f"{ex.unit_price:>7.2f} USD")
print(f"local  {ex.local_ts:%Y-%m-%d %H:%M}  ({ex.tz})")
print(f"utc    {ex.event_ts:%Y-%m-%d %H:%M}  (UTC)")
