"""Fine-tuning data: product document -> RetailPulse house-style product card (seed 42)."""
import re

import pandas as pd

PROMPT = "Write a RetailPulse product card for:\n{doc}"


def card(doc):
    name = doc.split(" (SKU")[0]
    price = re.search(r"Price: (\$[\d.]+)", doc).group(1)
    feats = re.search(r"Features: (.+?)\. Customer", doc).group(1)
    rating, pos = re.search(r"rating ([\d.]+)/5, (\d+)%", doc).groups()
    return f"{name} | {price} | {rating}/5\n+ {feats.capitalize()}\n+ {pos}% of shoppers recommend it"


def pitch_examples(n_train=96, n_test=4):
    kb = pd.read_parquet("data/gold/rag_documents.parquet")
    docs = kb[kb.source == "catalog"].sample(n_train + n_test, random_state=42).text.tolist()
    pairs = [(PROMPT.format(doc=d), card(d)) for d in docs]
    return pairs[:n_train], pairs[n_train:]
