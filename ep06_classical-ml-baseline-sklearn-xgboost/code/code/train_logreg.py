import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import FEATURES, load_splits

S = load_splits()
X_tr, y_tr = S["train"]
X_va, y_va = S["val"]

dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
print(f"Dummy   accuracy {accuracy_score(y_va, dummy.predict(X_va)):.3f}")

logreg = make_pipeline(StandardScaler(), LogisticRegression(
    class_weight="balanced", max_iter=1000))
logreg.fit(X_tr, y_tr)
p_va = logreg.predict_proba(X_va)[:, 1]
print(f"LogReg  accuracy {accuracy_score(y_va, p_va >= 0.5):.3f}"
      f"  ROC-AUC {roc_auc_score(y_va, p_va):.3f}")

coef = pd.Series(logreg[-1].coef_[0], index=FEATURES)
print(coef.sort_values().round(3).to_string())
joblib.dump(logreg, "models/churn_baseline_logreg.joblib")
