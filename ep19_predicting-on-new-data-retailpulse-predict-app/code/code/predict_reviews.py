"""Text: score new reviews, send unsure ones to a human."""

import pandas as pd
import predict_keras as tf_side
import predict_torch as pt_side

rev = pd.read_json("data/landing/2025-01-07/reviews.json", lines=True)
rev["p_torch"] = pt_side.review_proba(rev.text)
rev["p_keras"] = tf_side.review_proba(rev.text)
rev["p_pos"] = rev[["p_torch", "p_keras"]].mean(axis=1)
rev["sentiment"] = (rev.p_pos >= 0.5).map(
    {True: "positive", False: "negative"}
)
sure = (rev.p_pos - 0.5).abs() >= 0.3  # confident either way
rev["route"] = sure.map({True: "auto", False: "human review"})
rev.to_parquet("data/gold/review_predictions.parquet", index=False)

table = rev.groupby("text")[["p_torch", "p_keras"]].mean()
print(table.sort_values("p_torch").round(2).to_string())
print(rev.route.value_counts().to_string())
auto = rev[sure & (rev.rating != 3)]  # rating: hidden truth
acc = ((auto.p_pos >= 0.5) == (auto.rating >= 4)).mean()
print(f"Accuracy on auto-routed reviews: {acc:.1%}")
