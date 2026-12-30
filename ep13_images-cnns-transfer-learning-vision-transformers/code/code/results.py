"""Every model is scored the same way, on the same unseen test SKUs."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_score, recall_score, roc_auc_score


def report(name, framework, y_cat, p_cat, y_def, p_def, params, seconds):
    r = {"model": name, "framework": framework, "params": int(params), "train_min": round(seconds / 60, 1),
         "category_acc": float(np.mean(y_cat == p_cat)), "defect_auc": float(roc_auc_score(y_def, p_def)),
         "defect_recall": float(recall_score(y_def, p_def > 0.5)), "defect_precision": float(precision_score(y_def, p_def > 0.5))}
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{name}_{framework}.json".replace(" ", "_")).write_text(json.dumps(r, indent=2))
    print(f"TEST  category acc {r['category_acc']:.1%} | defect AUC {r['defect_auc']:.3f} | "
          f"recall {r['defect_recall']:.1%} | precision {r['defect_precision']:.1%}")
    return r
