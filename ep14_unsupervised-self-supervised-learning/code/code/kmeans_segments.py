import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

gold = pd.read_parquet("data/gold/customer_features.parquet")
FEATS = ["recency_days", "frequency_90d", "monetary_90d", "avg_basket",
         "return_rate", "sessions_30d", "tenure_days", "review_sentiment"]
X = StandardScaler().fit_transform(gold[FEATS])

for k in range(2, 8):  # try several k, keep the best-separated
    km = KMeans(k, n_init=10, random_state=42).fit(X)
    sil = silhouette_score(X, km.labels_, sample_size=10_000, random_state=42)
    print(f"k={k}  inertia={km.inertia_:>9,.0f}  silhouette={sil:.3f}")

K = 5  # highest silhouette above
gold["segment"] = KMeans(K, n_init=10, random_state=42).fit_predict(X)
SHORT = {"recency_days": "recency", "frequency_90d": "orders",
         "monetary_90d": "spend", "sessions_30d": "sessions",
         "review_sentiment": "sentiment", "churned_next_90d": "churn"}
prof = gold.groupby("segment")[list(SHORT)].mean().rename(columns=SHORT)
prof["share"] = gold.segment.value_counts(normalize=True)
print(prof.round(2).to_string())  # churn: label used only to describe
seg = gold[["customer_id", "segment"]]
seg.to_parquet("data/gold/customer_segments.parquet")  # handoff
