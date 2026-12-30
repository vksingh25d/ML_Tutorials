from pyspark.sql import functions as F
from spark_session import get_spark


def features_at(tx, clicks, cust, reviews, cutoff):
    c = F.lit(cutoff).cast("timestamp")
    ago = lambda days: c - F.expr(f"INTERVAL {days} DAYS")
    ts = F.col("event_ts")
    past = tx.where(ts < c)  # only rows BEFORE the cutoff

    rfm = past.where(ts >= ago(365)).groupBy("customer_id").agg(
        F.datediff(c, F.max("event_ts")).alias("recency_days"),
        F.sum("line_total_usd").alias("spend_365d"),
        F.countDistinct("order_id").alias("orders_365d"),
        F.avg(F.col("is_return").cast("int")).alias("return_rate"))
    m90 = past.where(ts >= ago(90)).groupBy("customer_id").agg(
        F.countDistinct("order_id").alias("frequency_90d"),
        F.sum("line_total_usd").alias("monetary_90d"))
    s30 = (clicks.where((ts < c) & (ts >= ago(30)))
           .groupBy("customer_id")
           .agg(F.countDistinct("session_id").alias("sessions_30d")))
    # sample reviews carry no date: a static trait, flagged in the registry
    senti = reviews.groupBy("customer_id").agg(
        F.avg((F.col("rating") - 3) / 2).alias("review_sentiment"))
    tenure = cust.select("customer_id", F.datediff(
        c, F.col("signup_date")).alias("tenure_days"))

    return (rfm.join(m90, "customer_id", "left")
            .join(s30, "customer_id", "left")
            .join(F.broadcast(senti), "customer_id", "left")
            .join(tenure, "customer_id")
            .where("tenure_days >= 0")
            .withColumn("avg_basket",
                        F.col("spend_365d") / F.col("orders_365d"))
            .fillna(0, ["frequency_90d", "monetary_90d",
                        "sessions_30d", "review_sentiment"])
            .withColumn("snapshot_date", F.to_date(c)))


if __name__ == "__main__":
    spark = get_spark()
    read = lambda t: spark.read.parquet(f"data/silver/{t}")
    feats = features_at(read("transactions"), read("clickstream"),
                        read("customers"), read("reviews"), "2023-10-01")
    cols = ["customer_id", "recency_days", "frequency_90d",
            "monetary_90d", "avg_basket", "return_rate",
            "sessions_30d", "tenure_days"]
    print(f"customers at cutoff 2023-10-01: {feats.count():,}")
    print(feats.select(cols).orderBy("customer_id").limit(5)
          .toPandas().round(2).to_string(index=False))
