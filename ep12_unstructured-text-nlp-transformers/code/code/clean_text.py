import re
from pathlib import Path
import pandas as pd

rev = pd.read_json("data/bronze/reviews.json", lines=True)
chat = pd.read_json("data/bronze/chats.json", lines=True)

PII = [(r"\S+@\S+\.\w+", "[EMAIL]"), (r"\+\d[\d ]{8,}\d", "[PHONE]"),
       (r"#\d{6}", "[ORDER]"), (r"https?://\S+", "[URL]")]

def clean(t):
    t = re.sub(r"<[^>]+>", " ", t)        # strip HTML tags
    for pat, tag in PII:
        t = re.sub(pat, tag, t)            # mask personal data
    return re.sub(r"\s+", " ", t).strip()  # tidy whitespace

before = rev.text.copy()
rev = rev.drop_duplicates("review_id").dropna(subset=["text"])
rev["text"], chat["text"] = rev.text.map(clean), chat.text.map(clean)
rev["label"] = pd.cut(rev.rating, [0, 2, 3, 5], labels=[0, 1, 2]).astype(int)

Path("data/silver").mkdir(exist_ok=True); Path("data/gold").mkdir(exist_ok=True)
rev.to_parquet("data/silver/reviews.parquet"); chat.to_parquet("data/silver/chats.parquet")
rev[["review_id", "text", "rating", "label"]].to_parquet("data/gold/review_text.parquet")

i = before.str.contains("@").idxmax()
print("before:", before[i].strip()); print("after: ", rev.text[i])
print("PII masked:", int(rev.text.str.contains(r"\[EMAIL\]").sum() + chat.text.str.contains(r"\[(?:EMAIL|PHONE)\]").sum()))
print("labels (0=neg 1=neu 2=pos):", rev.label.value_counts().sort_index().to_dict())
print("gold.review_text:", rev.shape[0], "rows")
