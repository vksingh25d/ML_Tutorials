from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("bronze-images").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# On a cluster: .load("s3://retailpulse-raw/images/")
imgs = (spark.read.format("binaryFile")
        .option("pathGlobFilter", "*.jpg")
        .load("data/bronze/product_images"))
imgs.printSchema()

imgs = (imgs
        .withColumn("image_id", F.regexp_extract("path", r"img_\d+", 0))
        .withColumn("md5", F.md5("content")))
stats = imgs.agg(F.count("*").alias("files"),
                 F.sum("length").alias("bytes"),
                 F.countDistinct("md5").alias("unique")).first()
print(f"Files: {stats.files:,} | {stats.bytes / 1e6:.1f} MB"
      f" | unique: {stats.unique:,}")

table = imgs.select("image_id", "md5", "length", "content")
table.write.mode("overwrite").parquet("data/bronze/image_table")
print("Partitions written:", imgs.rdd.getNumPartitions())
