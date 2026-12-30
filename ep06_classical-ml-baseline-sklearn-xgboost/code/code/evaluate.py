import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from xgboost import XGBClassifier
from common import load_splits

S = load_splits()
X_te, y_te = S["test"]  # the future: never touched during training
xgb = XGBClassifier()
xgb.load_model("models/churn_baseline_xgb.json")
models = {"Dummy": DummyClassifier(strategy="most_frequent").fit(*S["train"]),
          "LogReg": joblib.load("models/churn_baseline_logreg.joblib"),
          "RandomForest": joblib.load("models/churn_baseline_rf.joblib"),
          "XGBoost": xgb}

rows = []
for name, m in models.items():
    p = m.predict_proba(X_te)[:, 1]
    y_hat = (p >= 0.5).astype(int)
    rows.append({"model": name, "accuracy": accuracy_score(y_te, y_hat),
                 "precision": precision_score(y_te, y_hat, zero_division=0),
                 "recall": recall_score(y_te, y_hat), "f1": f1_score(y_te, y_hat),
                 "roc_auc": roc_auc_score(y_te, p),
                 "pr_auc": average_precision_score(y_te, p)})
print(pd.DataFrame(rows).round(3).to_string(index=False))

tn, fp, fn, tp = confusion_matrix(y_te, xgb.predict(X_te)).ravel()
print(f"XGBoost @0.5  TP {tp:,}  FP {fp:,}  FN {fn:,}  TN {tn:,}")
