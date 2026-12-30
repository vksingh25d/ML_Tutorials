import numpy as np
import pandas as pd
import umap
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

gold = pd.read_parquet("data/gold/customer_features.parquet")
FEATS = ["recency_days", "frequency_90d", "monetary_90d", "avg_basket",
         "return_rate", "sessions_30d", "tenure_days", "review_sentiment"]
X = StandardScaler().fit_transform(gold[FEATS])  # mean 0, std 1
print("After scaling, std:", X.std(axis=0).round(2))

pca = PCA(random_state=42).fit(X)
print("Variance per component:", pca.explained_variance_ratio_.round(2))
print("Cumulative:", np.cumsum(pca.explained_variance_ratio_).round(2))
xy = pca.transform(X)[:, :2]  # 8 columns -> 2 for plotting

emb = umap.UMAP(n_neighbors=30, random_state=42).fit_transform(X[:20_000])
print("PCA 2D:", xy.shape, " UMAP 2D:", emb.shape)
np.save("data/gold/pca_2d.npy", xy)
np.save("data/gold/umap_2d.npy", emb)
