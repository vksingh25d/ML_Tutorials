from pyspark.sql import SparkSession, functions as F
from common import GOLD, SHARDS, FEATURES, LABEL

spark = (SparkSession.builder.master("local[4]")          # a cluster in prod
         .appName("retailpulse-handoff")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

gold = spark.read.parquet(str(GOLD))                       # gold.customer_features
print("Spark rows:", f"{gold.count():,}", "| partitions:", gold.rdd.getNumPartitions())

(gold.select("customer_id", *FEATURES, F.col(LABEL).cast("float"))
     .repartition(8)                                       # 8 equal shards
     .sortWithinPartitions("customer_id")
     .write.mode("overwrite").parquet(str(SHARDS)))       # 8 training shards

files = sorted(SHARDS.glob("part-*.parquet"))
print("Shards written:", len(files))
for f in files[:3]:
    print(f"  {f.name[:10]}...  {f.stat().st_size / 1e6:.2f} MB")
spark.stop()
