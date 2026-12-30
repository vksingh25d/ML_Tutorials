from pyspark.sql import functions as F
from common import get_spark, load_bronze

spark = get_spark()
bronze = load_bronze(spark)
for name, df in bronze.items():
    print(f"bronze.{name:<13}{df.count():>10,} rows")

tx = bronze["transactions"]
nulls = tx.select([F.sum(F.col(c).isNull().cast("int")).alias(c)
                   for c in tx.columns]).first()   # ONE pass
print("-- one pass over transactions --")
print("null unit_price:  ", nulls["unit_price"])
print("negative quantity:", tx.filter("quantity < 0").count())
cur = tx.select("currency").distinct().collect()
print("currencies:       ", sorted(r[0] for r in cur))
print("event_ts type:    ", dict(tx.dtypes)["event_ts"])

cust, stores = bronze["customers"], bronze["stores"]
dups = cust.count() - cust.dropDuplicates().count()
print("-- customers / stores --")
print("duplicate customers:", dups)
print("null age:           ", cust.filter("age IS NULL").count())
print("stores.store_id type:", dict(stores.dtypes)["store_id"])
