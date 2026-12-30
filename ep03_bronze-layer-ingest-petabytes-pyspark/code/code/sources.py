"""Ingestion contract: every RetailPulse source -> bronze.<name>."""
MONTH_TS = "date_format(event_ts, 'yyyy-MM')"
MONTH_EPOCH = "date_format(timestamp_seconds(ts), 'yyyy-MM')"

SOURCES = {
    "customers":    {"fmt": "parquet", "file": "customers.parquet"},
    "products":     {"fmt": "parquet", "file": "products.parquet"},
    "stores":       {"fmt": "csv", "file": "stores.csv",
                     "schema": "store_id INT, country STRING"},
    "transactions": {"fmt": "parquet", "file": "transactions.parquet",
                     "partition": MONTH_TS},
    "clickstream":  {"fmt": "json", "file": "clickstream.json",
                     "schema": "session_id BIGINT, customer_id BIGINT, "
                               "event STRING, ts BIGINT, "
                               "_corrupt_record STRING",
                     "partition": MONTH_EPOCH},
    "reviews":      {"fmt": "json", "file": "reviews.json",
                     "schema": "review_id BIGINT, customer_id BIGINT, "
                               "sku_id BIGINT, rating INT, text STRING"},
}
