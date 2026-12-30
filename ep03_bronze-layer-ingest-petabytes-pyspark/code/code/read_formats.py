import sys, time
sys.path.append("../../..")  # template root
from retailpulse.data_gen import generate
from lakehouse import get_spark, LANDING

generate(LANDING)  # Episode 1's sample = our landing zone
spark = get_spark()

def types(df):
    return ", ".join(f"{c} {t}" for c, t in df.dtypes)

# JSON: one clickstream event per line
t0 = time.time()
clicks = spark.read.json(f"{LANDING}/clickstream.json")
print(f"JSON clickstream   {clicks.count():>9,} rows"
      f"  ({time.time() - t0:.1f}s incl. schema inference)")
print("  inferred ->", types(clicks))

# CSV: plain text, so every column arrives as a string
stores = spark.read.option("header", True).csv(f"{LANDING}/stores.csv")
print(f"CSV stores         {stores.count():>9,} rows")
print("  no schema ->", types(stores))

# Parquet: columnar and typed, schema travels with the file
tx = spark.read.parquet(f"{LANDING}/transactions.parquet")
print(f"Parquet transactions {tx.count():>7,} rows"
      f"  in {tx.rdd.getNumPartitions()} partitions")
print("  from file ->", types(tx.select("order_id", "event_ts",
                                        "quantity", "unit_price")))
