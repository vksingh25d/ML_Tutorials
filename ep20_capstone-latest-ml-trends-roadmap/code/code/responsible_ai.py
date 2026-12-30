import json
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
import rp_pipeline as rp

g = rp.load_gold().merge(pd.read_parquet("data/silver/customers.parquet"), on="customer_id")
g["age_band"] = pd.cut(g.age, [0, 30, 50, 120], labels=["<30", "30-50", "50+"])
xtr, ytr, xte, yte = rp.split(g)
test = g.iloc[rp.split_index(len(g))]
model = rp.churn_mlp_torch()
model.load_state_dict(torch.load("models/churn_mlp_torch.pt"))
with torch.no_grad():
    test = test.assign(score=torch.sigmoid(model(torch.tensor(xte))).squeeze(1).numpy())
test = test.assign(flagged=test.score >= test.score.quantile(0.7))   # top 30% get an offer

rows = []
for col in ["loyalty_tier", "age_band"]:
    for grp, d in test.groupby(col, observed=True):
        rows.append({"group": f"{col}={grp}", "n": len(d), "auc": roc_auc_score(d[rp.LABEL], d.score),
                     "offer_rate": d.flagged.mean()})
report = pd.DataFrame(rows)
ratio = report.offer_rate.min() / report.offer_rate.max()
print(report.round(3).to_string(index=False))
print(f"Disparate-impact ratio {ratio:.2f}  ->  {'PASS' if ratio >= 0.8 else 'REVIEW'} (four-fifths rule)")

card = {"model": "churn_mlp_torch", "version": "1.0", "owner": "RetailPulse ML team",
        "intended_use": "rank customers for retention offers; human approves spend",
        "training_data": "gold.customer_features (seed 42)", "features": rp.FEATURES,
        "excluded_features": ["age", "country"], "test_auc": round(roc_auc_score(yte, test.score), 3),
        "fairness_ratio": round(ratio, 2)}
json.dump(card, open("../outputs/model_card.json", "w"), indent=2)
print("Model card written: outputs/model_card.json")
