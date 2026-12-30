"""Shared helpers for Episode 17: one embedding model for documents and questions."""
from functools import lru_cache

import numpy as np
import pandas as pd


@lru_cache
def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


def embed(texts):
    return encoder().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)


@lru_cache
def knowledge_base():
    return pd.read_parquet("data/gold/rag_documents.parquet"), np.load("models/catalog_embeddings.npy")
