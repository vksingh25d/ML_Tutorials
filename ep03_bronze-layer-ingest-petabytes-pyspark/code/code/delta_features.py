from lakehouse import get_spark
from sources import SOURCES
from ingest_bronze import ingest

spark = get_spark()
T = "bronze.clickstream"

# 1. Append the late batch (with its 2 broken lines)
ingest("clickstream", SOURCES["clickstream"],
       file="clickstream_late.json", mode="append", batch="b002")

# 2. Schema enforcement: a writer with an unknown column
bad = spark.createDataFrame([(9, "PROMO10")],
                            "session_id BIGINT, coupon STRING")
try:
    bad.write.format("delta").mode("append").saveAsTable(T)
except Exception as e:
    print("Rejected:", e.getCondition())

# 3. Compact small files into bigger ones
m = spark.sql(f"OPTIMIZE {T}").first().metrics
print(f"OPTIMIZE: {m.numFilesRemoved} files -> {m.numFilesAdded}")

# 4. Every write is a commit in the transaction log
(spark.sql(f"DESCRIBE HISTORY {T}")
 .selectExpr("version", "operation", "operationParameters.mode AS mode",
             "operationMetrics.numOutputRows AS rows")
 .orderBy("version").show())

# 5. Time travel: read the table as it was
v0 = spark.read.option("versionAsOf", 0).table(T).count()
print(f"version 0: {v0:,} rows | now: {spark.table(T).count():,}")
