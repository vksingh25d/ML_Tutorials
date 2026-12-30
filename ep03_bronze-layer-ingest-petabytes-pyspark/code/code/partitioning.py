import os
from pyspark.sql import functions as F
from lakehouse import get_spark, LANDING

spark = get_spark()
tx = (spark.read.parquet(f"{LANDING}/transactions.parquet")
      .withColumn("event_day", F.to_date("event_ts"))
      .withColumn("event_month", F.date_format("event_ts", "yyyy-MM")))

def write(df, path, col=None):
    path = os.path.abspath(path)
    w = df.write.format("delta").mode("overwrite")
    (w.partitionBy(col) if col else w).save(path)
    d = spark.sql(f"DESCRIBE DETAIL delta.`{path}`").first()
    kb = d.sizeInBytes / d.numFiles / 1e3
    print(f"{path.split('/')[-1]:<20}{d.numFiles:>8,} files"
          f"{kb:>11,.0f} KB avg")

write(tx, "data/scratch/no_partitions")
write(tx, "data/scratch/by_day", "event_day")
write(tx, "data/scratch/by_month", "event_month")
write(tx.repartition("event_month"),
      "data/scratch/by_month_compact", "event_month")

# Partition pruning: a filter on the partition column
table = spark.read.format("delta").load("data/scratch/by_month_compact")
q = table.filter("event_month = '2024-03'")
print(f"Query March 2024 -> reads {len(q.inputFiles())} of "
      f"{len(table.inputFiles())} files, {q.count():,} rows")
