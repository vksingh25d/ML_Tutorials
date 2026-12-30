"""Rebuild the Episode 6 baselines on the same gold test set (for the comparison table)."""
import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from churn_data import FEATURES, TARGET

gold = pd.read_parquet("data/gold/customer_features.parquet")
train, test = gold[gold.split == "train"], gold[gold.split == "test"]
ratio = (1 - train[TARGET].mean()) / train[TARGET].mean()
models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, scale_pos_weight=ratio, random_state=42),
}
results = {}
for name, m in models.items():
    m.fit(train[FEATURES], train[TARGET])
    p = m.predict_proba(test[FEATURES])[:, 1]
    y = test[TARGET]
    results[name] = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "f1": f1_score(y, p >= 0.5)}
    print(f"{name:20s} ROC-AUC {results[name]['roc_auc']:.4f}  PR-AUC {results[name]['pr_auc']:.4f}  F1 {results[name]['f1']:.3f}")
json.dump(results, open("models/baseline_metrics.json", "w"), indent=2)
