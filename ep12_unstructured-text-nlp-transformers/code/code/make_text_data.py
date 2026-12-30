import sys
import pandas as pd
sys.path.append("../../..")  # template root
from retailpulse.data_gen import generate
from text_gen import reviews, chats

bronze = generate("data/bronze", lines=2_000_000)
raw = pd.read_json(bronze / "reviews.json", lines=True)
products = pd.read_parquet(bronze / "products.parquet")

rev = reviews(raw, products)   # same ids + stars, realistic text
chat = chats(n=20_000)         # support conversations
rev.to_json(bronze / "reviews.json", orient="records", lines=True)
chat.to_json(bronze / "chats.json", orient="records", lines=True)

print(f"Reviews: {len(rev):,}   Chats: {len(chat):,}")
for r in rev.sample(4, random_state=42).itertuples():
    print(f"[{r.rating}*] {r.text}")
print("[chat]", chat.text[0])
