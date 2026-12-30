"""RetailPulse lakehouse: one Spark session with Delta Lake."""
from pathlib import Path
from pyspark.sql import SparkSession
from delta import configure_spark_with_delta_pip

LANDING = "data/landing"          # raw files, as they arrive
BRONZE = "data/lakehouse/bronze"  # Delta tables: bronze.<name>


def get_spark(app="retailpulse-bronze"):
    builder = (
        SparkSession.builder.appName(app)
        .master("local[*]")  # on a cluster: drop this line
        .config("spark.sql.extensions",
                "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    spark.sql("CREATE DATABASE IF NOT EXISTS bronze")
    for t in Path(BRONZE).glob("*/_delta_log"):  # register tables
        spark.sql(f"CREATE TABLE IF NOT EXISTS bronze.{t.parent.name} "
                  f"USING DELTA LOCATION '{t.parent.resolve()}'")
    return spark


if __name__ == "__main__":
    spark = get_spark()
    sc = spark.sparkContext
    print("Spark version :", spark.version)
    print("Master        :", sc.master)
    print("Cores (tasks) :", sc.defaultParallelism)
    print("Delta Lake    :", "enabled")
    print("Databases     :", [d.name for d in spark.catalog.listDatabases()])
