import os, time, json
from pyspark.sql import functions as F
from lakehouse import get_spark, LANDING, BRONZE
from sources import SOURCES

spark = get_spark()


def ingest(name, src, file=None, mode="overwrite", batch="b001"):
    path = f"{LANDING}/{file or src['file']}"
    reader = spark.read.format(src["fmt"]).option("header", True)
    if "schema" in src:
        reader = reader.schema(src["schema"])  # no inference pass
    df = (reader.load(path)
          .withColumn("_ingested_at", F.current_timestamp())
          .withColumn("_source_file", F.col("_metadata.file_path"))
          .withColumn("_batch_id", F.lit(batch)))
    writer = df.write.format("delta").mode(mode)
    if "partition" in src:
        df = df.withColumn("event_month", F.expr(src["partition"]))
        writer = df.repartition("event_month").write.format("delta") \
            .mode(mode).partitionBy("event_month")
    writer.save(f"{BRONZE}/{name}")
    spark.sql(f"CREATE TABLE IF NOT EXISTS bronze.{name} USING DELTA "
              f"LOCATION '{os.path.abspath(f'{BRONZE}/{name}')}'")


if __name__ == "__main__":
    print(f"{'table':<20}{'rows':>11}{'files':>7}"
          f"{'landing MB':>12}{'delta MB':>10}{'secs':>6}")
    stats = []
    for name, src in SOURCES.items():
        t0 = time.time()
        ingest(name, src)
        secs = time.time() - t0
        d = spark.sql(f"DESCRIBE DETAIL bronze.{name}").first()
        rows = spark.table(f"bronze.{name}").count()
        raw = os.path.getsize(f"{LANDING}/{src['file']}") / 1e6
        mb = d.sizeInBytes / 1e6
        stats.append(dict(table=name, rows=rows, files=d.numFiles,
                          raw_mb=raw, delta_mb=mb, secs=secs))
        print(f"{'bronze.' + name:<20}{rows:>11,}{d.numFiles:>7}"
              f"{raw:>12.1f}{mb:>10.1f}{secs:>6.1f}")
    tot = lambda k: sum(x[k] for x in stats)
    print(f"{'TOTAL (6 tables)':<20}{tot('rows'):>11,}{'':>7}"
          f"{tot('raw_mb'):>12.1f}{tot('delta_mb'):>10.1f}"
          f"{tot('secs'):>6.1f}")
    json.dump({"tables": stats}, open("data/ingest_stats.json", "w"))
