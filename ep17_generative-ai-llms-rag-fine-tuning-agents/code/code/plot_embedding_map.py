import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

kb = pd.read_parquet("data/gold/rag_documents.parquet")
emb = np.load("models/catalog_embeddings.npy")
xy = PCA(n_components=2, random_state=42).fit_transform(emb)      # 384 -> 2 numbers

colors = ["#22d3ee", "#a78bfa", "#f472b6", "#34d399", "#facc15", "#fb923c", "#60a5fa", "#e2e8f0", "#f87171"]
fig, ax = plt.subplots(figsize=(11, 7), dpi=150)
for (cat, g), c in zip(kb.groupby("category"), colors):
    big = cat == "Policy"
    ax.scatter(xy[g.index, 0], xy[g.index, 1], s=160 if big else 9, c=c, alpha=1 if big else 0.55,
               marker="*" if big else "o", label=cat, edgecolors="white" if big else "none")
leg = ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, labelcolor="#f1f5f9", fontsize=12, markerscale=2)
ax.set_title("5,008 RetailPulse documents, embeddings squeezed from 384-D to 2-D (PCA)", color="#f1f5f9", fontsize=14)
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_color("#334155")
fig.savefig("template/episodes/ep17/charts/embedding_map.png", transparent=True, bbox_inches="tight")
print("Explained variance of 2 components:", PCA(2, random_state=42).fit(emb).explained_variance_ratio_.sum().round(3))
