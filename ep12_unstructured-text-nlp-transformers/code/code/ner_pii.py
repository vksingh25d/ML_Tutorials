import pandas as pd
from transformers import pipeline

chat = pd.read_parquet("data/silver/chats.parquet").sample(300, random_state=42)
ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="first")

def redact(text, ents):
    for e in sorted(ents, key=lambda e: -e["start"]):  # right to left
        if e["entity_group"] in ("PER", "LOC"):
            text = text[:e["start"]] + f"[{e['entity_group']}]" + text[e["end"]:]
    return text

ents = ner(chat.text.tolist(), batch_size=16)
i = int(chat.text.str.contains("this is").values.argmax())
print("entities:", [(e["word"], e["entity_group"], round(float(e["score"]), 2)) for e in ents[i]])
print("before:", chat.text.iloc[i])

chat["text"] = [redact(t, e) for t, e in zip(chat.text, ents)]
print("after: ", chat.text.iloc[i])
left = chat.text.str.contains("Priya|James|Maria|Ahmed|Sofia|Lucas|Aisha|Yuki").sum()
print(f"chats redacted: {len(chat)}   first names left: {left}")
