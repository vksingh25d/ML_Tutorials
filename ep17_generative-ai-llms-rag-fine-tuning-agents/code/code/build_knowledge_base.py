import numpy as np
import pandas as pd
from catalog_vocab import BRANDS, ITEMS, POLICIES

rng = np.random.default_rng(42)
products = pd.read_parquet("data/silver/products.parquet")
reviews = pd.read_parquet("data/gold/review_text.parquet")   # from Ep 12

# Review signal per SKU: average rating and % positive
sig = reviews.groupby("sku_id").agg(rating=("rating", "mean"), positive=("label", "mean"))
products = products.join(sig, on="sku_id")

def product_doc(p):
    name, feats = ITEMS[p.category][rng.integers(len(ITEMS[p.category]))]
    brand = BRANDS[rng.integers(len(BRANDS))]
    return (f"{brand} {name} (SKU {p.sku_id}). Category: {p.category}. "
            f"Price: ${p.price:.2f}. Features: {feats}. "
            f"Customer rating {p.rating:.1f}/5, {p.positive:.0%} positive reviews.")

docs = pd.DataFrame({"doc_id": "sku-" + products.sku_id.astype(str),
                     "source": "catalog", "category": products.category,
                     "price": products.price,
                     "text": [product_doc(p) for p in products.itertuples()]})
policy = pd.DataFrame({"doc_id": [f"policy-{i}" for i in range(len(POLICIES))],
                       "source": "policy", "category": "Policy", "price": np.nan,
                       "text": [f"{t}: {body}" for t, body in POLICIES]})
kb = pd.concat([docs, policy], ignore_index=True)
kb.to_parquet("data/gold/rag_documents.parquet", index=False)

print("Knowledge base:", len(kb), "documents")
print(kb.source.value_counts().to_string())
print("\nExample product document:\n" + kb.text[0])
print("\nExample policy document:\n" + kb.text.iloc[-8][:118] + "...")
