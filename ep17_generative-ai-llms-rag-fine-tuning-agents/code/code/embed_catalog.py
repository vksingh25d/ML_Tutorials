import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

torch.manual_seed(42)
kb = pd.read_parquet("data/gold/rag_documents.parquet")

# A small transformer (PyTorch, 22.7M params) that turns text into 384 numbers
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")

emb = model.encode(kb.text.tolist(), batch_size=256, normalize_embeddings=True,
                   convert_to_numpy=True)
np.save("models/catalog_embeddings.npy", emb)
print("Embeddings:", emb.shape, emb.dtype)

# Meaning, not keywords: similar phrases land close together
words = ["running shoes", "trainers for jogging", "espresso machine", "refund my order"]
v = model.encode(words, normalize_embeddings=True)
sim = pd.DataFrame(v @ v.T, index=words, columns=[w[:12] for w in words])
print("\nCosine similarity:\n" + sim.round(2).to_string())
