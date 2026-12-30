from lakehouse import get_spark, LANDING
from sources import SOURCES

spark = get_spark()
schema = SOURCES["clickstream"]["schema"]

# A late file lands with two broken lines
late = f"{LANDING}/clickstream_late.json"
with open(late, "w") as f:
    f.write('{"session_id": 7, "customer_id": 42, "event": "view",'
            ' "ts": 1712000000}\n')
    f.write('{"session_id": 8, "customer_id": 43, "event": "sea\n')
    f.write("<html>502 Bad Gateway</html>\n")

for mode in ["PERMISSIVE", "DROPMALFORMED", "FAILFAST"]:
    df = spark.read.schema(schema).option("mode", mode).json(late)
    try:
        rows = df.cache().count()
        bad = df.filter("_corrupt_record IS NOT NULL").count()
        print(f"{mode:<13} -> {rows} rows kept, {bad} flagged")
    except Exception as e:
        print(f"{mode:<13} -> job failed: {type(e).__name__}")

spark.read.schema(schema).json(late).cache() \
    .select("session_id", "event", "_corrupt_record") \
    .show(truncate=32)
