import json, math

s = json.load(open("data/ingest_stats.json"))
t = {x["table"]: x for x in s["tables"]}

# Measured on our sample: raw landing MB -> Bronze Delta MB
json_ratio = t["clickstream"]["delta_mb"] / t["clickstream"]["raw_mb"]
pq_ratio = t["transactions"]["delta_mb"] / t["transactions"]["raw_mb"]
CORE_MB_S = 20  # planning figure: MB/s one cluster core can parse
print(f"JSON -> Delta: {json_ratio:.0%} of raw size")
print(f"Parquet -> Delta: {pq_ratio:.0%} of raw size")

# RetailPulse estate in TB (Episode 1) and how each one compresses
estate = {"clickstream (JSON)": (1200, json_ratio),
          "images (JPEG)": (520, 1.0),
          "transactions (Parquet)": (180, pq_ratio),
          "IoT sensors": (150, pq_ratio),
          "chats + reviews (JSON)": (60, json_ratio),
          "reference tables": (1, pq_ratio)}
raw_tb = sum(tb for tb, _ in estate.values())
bronze_tb = sum(tb * r for tb, r in estate.values())
print(f"Raw estate: {raw_tb / 1000:.2f} PB"
      f" -> Bronze: {bronze_tb / 1000:.2f} PB")

# File sizing: target ~1 GB files, 1 task per 128 MB split
files = bronze_tb * 1000 / 1.0
tasks = bronze_tb * 1e6 / 128
print(f"1 GB files: {files:,.0f} | 128 MB read tasks: {tasks:,.0f}")

# New data: ~4 TB/day. How many cores to ingest it in 1 hour?
cores = 4e6 / 3600 / CORE_MB_S
print(f"4 TB/day in 1 hour: {cores:,.0f} cores"
      f" = {math.ceil(cores / 16)} workers x 16 cores")
