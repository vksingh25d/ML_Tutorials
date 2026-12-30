import json
import numpy as np
from xgboost import XGBClassifier
from common import load_splits

OFFER_COST = 20   # retention voucher sent to a customer ($)
LOST_VALUE = 40   # margin lost when a churner leaves unnoticed ($)

def cost(y, p, t):
    contact = p >= t
    return OFFER_COST * contact.sum() + LOST_VALUE * ((~contact) & (y == 1)).sum()

S = load_splits()
xgb = XGBClassifier()
xgb.load_model("models/churn_baseline_xgb.json")
(X_va, y_va), (X_te, y_te) = S["val"], S["test"]
p_va, p_te = xgb.predict_proba(X_va)[:, 1], xgb.predict_proba(X_te)[:, 1]

grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
best = grid[np.argmin([cost(y_va.values, p_va, t) for t in grid])]  # pick on validation
print(f"Best threshold on validation: {best:.2f}")

for label, t in [("Contact nobody", 1.01), ("Contact everyone", 0.0),
                 ("Default 0.50", 0.5), (f"Tuned {best:.2f}", best)]:
    c = p_te >= t
    rec = (c & (y_te == 1)).sum() / (y_te == 1).sum()
    print(f"{label:<17} contact {c.mean():>4.0%}  recall {rec:>4.0%}"
          f"  cost ${cost(y_te.values, p_te, t) / len(y_te) * 1000:,.0f} per 1k")

json.dump({"model": "churn_baseline_xgb", "threshold": float(best)},
          open("models/baseline_threshold.json", "w"))
