from pyspark.sql import functions as F
from common import get_spark, read, write, STAGE

spark = get_spark()
tx = read(spark, f"{STAGE}/transactions_usd")
amount = F.col("quantity") * F.col("unit_price")
tx = tx.withColumn("log_amt", F.log10(amount))

# Fences PER MARKET: money is skewed -> log scale + robust IQR
q = (tx.groupBy("orig_currency").agg(
        F.percentile_approx("log_amt", [0.25, 0.75]).alias("q"),
        F.mean("log_amt").alias("mu"),
        F.stddev("log_amt").alias("sd"))
     .withColumn("iqr", F.col("q")[1] - F.col("q")[0])
     .withColumn("lo", F.col("q")[0] - 1.5 * F.col("iqr"))
     .withColumn("hi", F.col("q")[1] + 1.5 * F.col("iqr")))

log_amt = F.col("log_amt")
tx = (tx.join(F.broadcast(q), "orig_currency")
        .withColumn("is_outlier",
                    ~log_amt.between(F.col("lo"), F.col("hi")))
        .withColumn("z", (log_amt - F.col("mu")) / F.col("sd"))
        .withColumn("is_outlier_z", F.abs("z") > 3))

flags = lambda c: F.sum(F.col(c).cast("int"))
report = (tx.groupBy("orig_currency")
            .agg(flags("is_outlier").alias("iqr"),
                 flags("is_outlier_z").alias("z3"))
            .orderBy("orig_currency").collect())
print(f"{'market':<8}{'IQR flags':>11}{'z>3 flags':>11}")
for r in report:
    print(f"{r.orig_currency:<8}{r.iqr:>11,}{r.z3:>11,}")
n, total = tx.filter("is_outlier").count(), tx.count()
print(f"flagged {n:,} of {total:,} lines ({n / total:.2%})")
print("policy: FLAG with is_outlier, never delete")

helpers = ["q", "mu", "sd", "iqr", "lo", "hi", "z", "is_outlier_z"]
write(tx.drop(*helpers), f"{STAGE}/transactions_flagged")
usd = tx.filter("orig_currency = 'USD' AND log_amt IS NOT NULL")
(usd.select("log_amt", "lo", "hi").sample(0.1, seed=42)
    .toPandas().to_parquet("data/usd_log_amount_sample.parquet"))
