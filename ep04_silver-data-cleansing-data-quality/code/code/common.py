import sys
from pathlib import Path
from pyspark.sql import SparkSession
from delta import configure_spark_with_delta_pip

sys.path.append("../../..")                 # template root
from retailpulse.data_gen import generate  # Bronze, seed 42

BRONZE, STAGE = Path("data/bronze"), "data/_stage"
SILVER, QUARANTINE = "data/silver", "data/quarantine"
DELTA_EXT = "io.delta.sql.DeltaSparkSessionExtension"
DELTA_CAT = "org.apache.spark.sql.delta.catalog.DeltaCatalog"


def get_spark():
    b = (SparkSession.builder.appName("retailpulse-silver")
         .master("local[*]")              # a cluster URL at PB scale
         .config("spark.sql.session.timeZone", "UTC")
         .config("spark.sql.adaptive.enabled", "true")
         .config("spark.ui.showConsoleProgress", "false")
         .config("spark.sql.extensions", DELTA_EXT)
         .config("spark.sql.catalog.spark_catalog", DELTA_CAT))
    spark = configure_spark_with_delta_pip(b).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def read(spark, path):
    return spark.read.format("delta").load(path)


def write(df, path):
    df.write.format("delta").mode("overwrite").save(path)


def load_bronze(spark):
    if not (BRONZE / "transactions.parquet").exists():
        generate(str(BRONZE))
    rd, b = spark.read, BRONZE
    return {
        "customers": rd.parquet(f"{b}/customers.parquet"),
        "products": rd.parquet(f"{b}/products.parquet"),
        "stores": rd.option("header", True).csv(f"{b}/stores.csv"),
        "transactions": rd.parquet(f"{b}/transactions.parquet"),
        "clickstream": rd.json(f"{b}/clickstream.json"),
        "reviews": rd.json(f"{b}/reviews.json"),
    }
