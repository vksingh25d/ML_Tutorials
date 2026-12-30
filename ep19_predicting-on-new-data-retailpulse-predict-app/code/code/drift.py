"""Is the new week still like the training data? PSI per feature."""

import numpy as np
import pandas as pd
from pipeline import FEATURES

train = pd.read_parquet("data/gold/customer_features.parquet")
new = pd.read_parquet("data/gold/churn_scores.parquet")


def psi(a, b, bins=10):  # Population Stability Index
    q = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(np.r_[a, b], q))
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.histogram(a, edges)[0] / len(a) + 1e-4
    pb = np.histogram(b, edges)[0] / len(b) + 1e-4
    return float(((pb - pa) * np.log(pb / pa)).sum())


for f in FEATURES:
    v = psi(train[f], new[f])
    flag = (
        "DRIFT -> retrain" if v > 0.25 else "watch" if v > 0.1 else "ok"
    )
    print(f"{f:<18}{v:7.3f}  {flag}")
print(
    f"Mean churn risk now {new.churn_risk.mean():.1%}"
    f" | churn rate at training {train.churned_next_90d.mean():.1%}"
)
