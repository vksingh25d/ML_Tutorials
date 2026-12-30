import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from common import SEED, load_splits

S = load_splits()
X_tr, y_tr = S["train"]
X_va, y_va = S["val"]

rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=50,
                            class_weight="balanced", n_jobs=-1, random_state=SEED)
rf.fit(X_tr, y_tr)
print(f"RandomForest  val ROC-AUC {roc_auc_score(y_va, rf.predict_proba(X_va)[:, 1]):.3f}")

xgb = XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4,
                    subsample=0.8, colsample_bytree=0.8,
                    scale_pos_weight=(y_tr == 0).sum() / (y_tr == 1).sum(),
                    eval_metric="auc", early_stopping_rounds=100, random_state=SEED)
xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
print(f"XGBoost       val ROC-AUC {xgb.best_score:.3f}  (best tree {xgb.best_iteration})")

joblib.dump(rf, "models/churn_baseline_rf.joblib")
xgb.save_model("models/churn_baseline_xgb.json")
