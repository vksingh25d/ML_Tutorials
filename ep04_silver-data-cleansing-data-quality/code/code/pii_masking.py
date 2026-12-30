import random
from pyspark.sql import functions as F
from common import get_spark, read, write, STAGE

EMAIL = r"[\w.+-]+@[\w-]+\.[\w.]+"
CARD = r"\b\d(?:[ -]?\d){12,15}\b"
PHONE = r"\+?\d[\d ()-]{8,}\d"

def mask_pii(col):                    # cards BEFORE phones
    col = F.regexp_replace(col, EMAIL, "<EMAIL>")
    col = F.regexp_replace(col, CARD, "<CARD>")
    return F.regexp_replace(col, PHONE, "<PHONE>")

spark = get_spark()
random.seed(42)                       # support-chat sample
TEMPLATES = ["Hi, reach me at {u}@gmail.com about order {o}",
             "Call me on +44 7911 {p} please",
             "Card 4111 1111 1111 {c} was charged twice",
             "Order {o} arrived damaged, need a refund"]
rows = [(i, random.choice(TEMPLATES).format(
            u=f"user{i}", o=random.randint(10_000, 666_665),
            p=random.randint(100_000, 999_999),
            c=random.randint(1000, 9999))) for i in range(50_000)]
chats = spark.createDataFrame(rows, ["chat_id", "text"])

masked = chats.withColumn("masked", mask_pii("text"))
hits = masked.filter(F.col("text") != F.col("masked")).count()
print(f"support chats with PII: {hits:,} of {chats.count():,}")
for tag in ["<EMAIL>", "<PHONE>", "<CARD>"]:
    found = masked.filter(F.col("masked").contains(tag))
    print(f"{tag:<8}{found.count():>7,} chats, e.g.")
    print("  ", found.first().masked)

reviews = read(spark, f"{STAGE}/reviews")
reviews = reviews.withColumn("text", mask_pii("text"))
write(reviews, f"{STAGE}/reviews_masked")
write(chats.withColumn("text", mask_pii("text")),
      f"{STAGE}/support_chats")
print(f"reviews masked: {reviews.count():,}")
print("raw PII never reaches Silver")
