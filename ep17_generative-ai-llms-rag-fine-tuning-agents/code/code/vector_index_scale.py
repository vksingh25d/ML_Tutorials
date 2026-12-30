import time
import faiss
import numpy as np
from rp_genai import embed, knowledge_base

kb, emb = knowledge_base()
d = emb.shape[1]

exact = faiss.IndexFlatIP(d)                      # brute force: compare with every doc
exact.add(emb)
hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)   # graph index
hnsw.hnsw.efSearch = 64                          # search effort vs speed
hnsw.add(emb)

q = embed(["gift for a coffee lover", "quiet hair dryer", "lego style toys",
           "warm jumper", "noise cancelling headphones"] * 40)
for name, index in [("Exact (Flat)", exact), ("HNSW graph", hnsw)]:
    t = time.perf_counter(); _, ids = index.search(q, 5)
    ms = (time.perf_counter() - t) / len(q) * 1000
    if name.startswith("Exact"):
        truth = ids
    recall = np.mean([len(set(a) & set(b)) / 5 for a, b in zip(ids, truth)])
    print(f"{name:13s} recall@5={recall:.2f}  {ms:.3f} ms/query")

# Scale to RetailPulse: 180 M reviews + chats + 5 M products
n = 185_000_000
print(f"\nVectors at full scale: {n:,}")
print(f"float32 storage: {n * d * 4 / 1e9:,.0f} GB  ->  int8 quantized ~ {n * d / 1e9:,.0f} GB")
