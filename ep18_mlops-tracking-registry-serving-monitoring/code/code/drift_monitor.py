import json
import numpy as np
import onnxruntime as ort
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from rp_mlops import DATA, FEATURES, MODELS, TARGET, load_gold, prod_batch


def psi(ref, cur, bins=10):
    """Population Stability Index: 0 = identical, > 0.2 = significant shift."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-4
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))


ref, y_ref = load_gold("test")                    # what the champion was validated on
new = prod_batch()                                # this quarter, straight from the pipeline
cur = new[FEATURES].to_numpy(np.float32)

print(f"{'feature':<17}{'PSI':>7}{'KS p-value':>12}  status")
report = {}
for i, f in enumerate(FEATURES):
    score, p = psi(ref[:, i], cur[:, i]), ks_2samp(ref[:, i], cur[:, i]).pvalue
    report[f] = score
    status = "DRIFT" if score > 0.2 else "watch" if score > 0.1 else "ok"
    if score >= 0.01: print(f"{f:<17}{score:7.3f}{p:12.1e}  {status}")

session = ort.InferenceSession(MODELS / "churn_mlp.onnx")
auc_ref = roc_auc_score(y_ref, session.run(None, {"features": ref})[0])
auc_new = roc_auc_score(new[TARGET], session.run(None, {"features": cur})[0])
print(f"\nchampion AUC  validated: {auc_ref:.3f}   this quarter: {auc_new:.3f}")
json.dump({"psi": report, "auc_ref": auc_ref, "auc_new": auc_new},
          open(DATA / "drift_report.json", "w"), indent=1)
