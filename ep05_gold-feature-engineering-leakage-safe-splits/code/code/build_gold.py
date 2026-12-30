import pandas as pd
from functools import reduce
from pyspark.sql import functions as F
from spark_session import get_spark
from gold_features import features_at
from gold_label import attach_label

# 8 quarterly snapshots to train on, then 1 for val, 1 for test
SPLITS = {str(d.date()): "train" for d in
          pd.date_range("2022-01-01", "2023-10-01", freq="QS")}
SPLITS.update({"2024-01-01": "val", "2024-04-01": "test"})
COLS = ["customer_id", "recency_days", "frequency_90d",
        "monetary_90d", "avg_basket", "return_rate",
        "sessions_30d", "tenure_days", "review_sentiment",
        "churned_next_90d", "snapshot_date", "split"]

spark = get_spark()
read = lambda t: spark.read.parquet(f"data/silver/{t}")
tx, clicks = read("transactions"), read("clickstream")
cust, reviews = read("customers"), read("reviews")

snaps = [attach_label(features_at(tx, clicks, cust, reviews, d),
                      tx, d).withColumn("split", F.lit(s))
         for d, s in SPLITS.items()]
gold = reduce(lambda a, b: a.unionByName(b), snaps).select(COLS)

(gold.write.format("delta").mode("overwrite")
     .partitionBy("split").save("data/gold/customer_features"))
gold.toPandas().to_parquet("data/gold/customer_features.parquet")

(spark.read.format("delta").load("data/gold/customer_features")
 .groupBy("split").agg(
     F.countDistinct("snapshot_date").alias("snapshots"),
     F.count("*").alias("rows"),
     F.round(F.avg("churned_next_90d"), 3).alias("churn_rate"),
     F.min("snapshot_date").alias("first"),
     F.max("snapshot_date").alias("last"))
 .orderBy("first").show())
