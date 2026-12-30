import pandas as pd
import torch
from transformers import pipeline

reviews = pd.read_parquet("data/silver/reviews.parquet")
clf = pipeline("text-classification", model="models/review_sentiment_pt", top_k=None)

scores = clf(reviews.text.tolist(), batch_size=128, truncation=True, max_length=64)
p = pd.DataFrame([{s["label"]: s["score"] for s in row} for row in scores])
reviews["sentiment"] = p["LABEL_2"] - p["LABEL_0"]      # P(pos) - P(neg), -1..+1

sent = reviews.groupby("customer_id").sentiment.mean().rename("review_sentiment")
feat = pd.read_parquet("data/gold/customer_features.parquet")  # from episode 5
feat = feat.drop(columns="review_sentiment").merge(sent, on="customer_id", how="left")
feat["review_sentiment"] = feat.review_sentiment.fillna(0.0)  # no reviews = neutral
feat.to_parquet("data/gold/customer_features.parquet")

print(f"scored {len(reviews):,} reviews  ->  {sent.size:,} customers with a score")
print(feat[["customer_id", "frequency", "monetary", "review_sentiment"]].head(4).round(3).to_string(index=False))
print("mean sentiment by star rating:", reviews.groupby("rating").sentiment.mean().round(2).to_dict())
