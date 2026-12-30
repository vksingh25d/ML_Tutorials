from common import get_spark, load_bronze, read, SILVER

spark = get_spark()
bronze = load_bronze(spark)
silver = {t: read(spark, f"{SILVER}/{t}") for t in bronze}


def profile(layer):
    tx, cust = layer["transactions"], layer["customers"]
    ids = cust.select("customer_id").distinct().count()
    nulls = tx.filter("unit_price IS NULL").count()
    return {
        "order lines": f"{tx.count():,}",
        "null price": f"{nulls:,}",
        "negative qty": f'{tx.filter("quantity < 0").count():,}',
        "currencies": tx.select("currency").distinct().count(),
        "dup customers": f"{cust.count() - ids:,}",
        "event_ts": dict(tx.dtypes)["event_ts"],
        "store_id": dict(layer["stores"].dtypes)["store_id"],
    }


before, after = profile(bronze), profile(silver)
print(f"{'check':<14}{'bronze':>14}{'silver':>14}")
for k in before:
    print(f"{k:<14}{before[k]:>14}{after[k]:>14}")
print("published: customers, products, stores,")
print("           transactions, clickstream, reviews")
