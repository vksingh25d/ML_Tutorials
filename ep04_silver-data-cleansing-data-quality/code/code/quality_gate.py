from pyspark.sql import functions as F
from common import (get_spark, read, write,
                    STAGE, SILVER, QUARANTINE)

spark = get_spark()
stage = lambda t: read(spark, f"{STAGE}/{t}")
known = F.lit(True).alias("sku_ok")
skus = stage("products").select("sku_id", known)
tx = (stage("transactions_flagged")
      .join(F.broadcast(skus), "sku_id", "left"))

RULES = {   # rule name -> SQL condition that marks a BAD row
    "missing_price":    "unit_price IS NULL",
    "unknown_currency": "fx IS NULL",
    "unknown_store":    "tz IS NULL",
    "unknown_sku":      "sku_ok IS NULL",
    "bad_quantity":     "quantity <= 0",
    "future_event":     "event_ts > current_timestamp()",
}
checks = [F.when(F.expr(c), F.lit(r)) for r, c in RULES.items()]
tx = tx.withColumn("dq_errors",
                   F.filter(F.array(*checks), lambda x: x.isNotNull()))

COLS = ["order_id", "customer_id", "sku_id", "store_id",
        "country", "event_ts", "local_ts", "quantity", "is_return",
        "unit_price", "currency", "orig_unit_price",
        "orig_currency", "is_outlier"]
ok = F.size("dq_errors") == 0
good = tx.filter(ok).select(COLS)
bad = (tx.filter(~ok)
         .withColumn("quarantined_at", F.current_timestamp()))
write(bad, f"{QUARANTINE}/transactions")        # never lost

failed = dict(bad.select(F.explode("dq_errors").alias("rule"))
                 .groupBy("rule").count().collect())
print(f"{'rule':<18}{'failed rows':>12}")
for rule in RULES:
    print(f"{rule:<18}{failed.get(rule, 0):>12,}")
n_good, n_bad = good.count(), bad.count()
pass_rate = n_good / (n_good + n_bad)
print(f"silver.transactions {n_good:>10,}")
print(f"quarantine          {n_bad:>10,}")
print(f"pass rate           {pass_rate:>10.2%}")
assert pass_rate > 0.99, "DQ gate failed: stop the pipeline!"

write(good, f"{SILVER}/transactions")
for t in ["customers", "products", "stores", "clickstream"]:
    write(stage(t), f"{SILVER}/{t}")
write(stage("reviews_masked"), f"{SILVER}/reviews")
print("gate: PASSED -> silver.* published")
