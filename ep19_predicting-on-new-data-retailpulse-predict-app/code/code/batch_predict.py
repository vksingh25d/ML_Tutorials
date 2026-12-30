"""Nightly batch: new week -> SAME Silver/Gold code -> scores."""

import pandas as pd
import predict_keras as tf_side
import predict_torch as pt_side
from pipeline import gold_customer_features as gold_features
from pipeline import silver_clicks, silver_customers
from pipeline import silver_transactions

S, AS_OF = "data/silver", "2025-01-07"
LAND = f"data/landing/{AS_OF}"
read, both = pd.read_parquet, lambda a, b: pd.concat([a, b])

products = read(f"{S}/products.parquet")
new_tx = read(f"{LAND}/transactions_valid.parquet")
tx = both(
    read(f"{S}/transactions.parquet"),
    silver_transactions(new_tx, products),
)
cust = both(
    read(f"{S}/customers.parquet"),
    silver_customers(read(f"{LAND}/customers.parquet")),
)
clicks = pd.read_json(f"{LAND}/clickstream.json", lines=True)
clicks = silver_clicks(clicks)
reviews = both(
    read(f"{S}/reviews.parquet"),
    pd.read_json(f"{LAND}/reviews.json", lines=True),
)
scores = reviews[["customer_id"]].assign(
    score=pt_side.review_proba(reviews.text)
)

gold = gold_features(tx, cust, clicks, scores, AS_OF)
gold["p_torch"] = pt_side.churn_proba(gold)
gold["p_keras"] = tf_side.churn_proba(gold)
gold["churn_risk"] = gold[["p_torch", "p_keras"]].mean(axis=1)
gold["risk_band"] = pd.cut(
    gold.churn_risk,
    [0, 0.4, 0.7, 1],
    labels=["low", "medium", "high"],
)
gold = gold.merge(cust[["customer_id", "country"]], on="customer_id")
gold.to_parquet("data/gold/churn_scores.parquet", index=False)

agree = ((gold.p_torch > 0.5) == (gold.p_keras > 0.5)).mean()
high = gold[gold.risk_band == "high"]
print(f"Scored {len(gold):,} active customers as of {AS_OF}")
print(f"PyTorch and Keras agree on {agree:.1%} of them")
print(gold.risk_band.value_counts().sort_index().to_string())
print(f"Avg basket of high-risk group: ${high.avg_basket.mean():,.0f}")
cols = ["customer_id", "recency_days", "p_torch", "p_keras"]
top = gold.nlargest(4, "churn_risk")[cols]
print(top.round(2).to_string(index=False))
