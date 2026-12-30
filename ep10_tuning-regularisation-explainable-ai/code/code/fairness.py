import pandas as pd
import torch
from churn_data import load_splits
from train_torch import predict_proba

_, _, (Xte, yte) = load_splits()
gold = pd.read_parquet("data/gold/customer_features.parquet")
cust = pd.read_parquet("data/silver/customers.parquet")
test = gold[gold.split == "test"].merge(
    cust[["customer_id", "age", "loyalty_tier"]], how="left")
test["age_band"] = pd.cut(test.age, [0, 29, 49, 120],
                          labels=["16-29", "30-49", "50+"])
test["age_band"] = test.age_band.cat.add_categories(
    "unknown").fillna("unknown")

model = torch.load("models/churn_mlp_torch.pt", weights_only=False)
test["flagged"] = predict_proba(model, Xte) >= 0.5
test["churned"] = yte == 1


def audit(col):
    g = test.groupby(col, observed=True).apply(lambda d: pd.Series({
        "customers": int(len(d)),
        "flag_rate": d.flagged.mean(),          # selection rate
        "recall": d.flagged[d.churned].mean(),  # true positives
    }), include_groups=False)
    g["customers"] = g.customers.astype(int)
    print(g.round(3).to_string())
    di = g.flag_rate.min() / g.flag_rate.max()
    eo = g.recall.max() - g.recall.min()
    verdict = "PASS" if di >= 0.8 and eo <= 0.05 else "REVIEW"
    print(f"-> impact ratio {di:.2f}, recall gap {eo:.3f}: "
          f"{verdict}\n")
    return g


results = {c: audit(c) for c in ["age_band", "loyalty_tier"]}
pd.concat(results).to_json("results/fairness.json")
