from pyspark.sql import functions as F
from spark_session import get_spark


def attach_label(feats, tx, cutoff, horizon=90):
    c = F.lit(cutoff).cast("timestamp")
    end = c + F.expr(f"INTERVAL {horizon} DAYS")
    ts = F.col("event_ts")
    buyers = (tx.where((ts >= c) & (ts < end) & ~F.col("is_return"))
              .select("customer_id").distinct()
              .withColumn("bought", F.lit(1)))
    return (feats.join(buyers, "customer_id", "left")
            .withColumn("churned_next_90d",
                        F.when(F.col("bought").isNull(), 1)
                         .otherwise(0))
            .drop("bought"))


if __name__ == "__main__":
    from gold_features import features_at
    spark = get_spark()
    read = lambda t: spark.read.parquet(f"data/silver/{t}")
    tx = read("transactions")
    feats = features_at(tx, read("clickstream"), read("customers"),
                        read("reviews"), "2023-10-01")
    labeled = attach_label(feats, tx, "2023-10-01")
    print("features: 2022-10-01 .. 2023-09-30 (past)")
    print("label   : 2023-10-01 .. 2023-12-29 (future)")
    labeled.groupBy("churned_next_90d").count() \
           .orderBy("churned_next_90d").show()
