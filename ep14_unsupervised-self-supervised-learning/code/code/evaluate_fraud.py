import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

df = pd.read_parquet("data/gold/fraud_features.parquet",
                     columns=["line_id", "customer_id", "pattern"])
y = (df.pattern != "normal").to_numpy()  # labels used ONLY to grade
for fw in ["torch", "keras"]:
    s = pd.read_parquet(f"data/gold/fraud_scores_{fw}.parquet").score
    df[f"score_{fw}"] = s.to_numpy()
    flag = s > np.quantile(s, 0.9995)  # analysts review top 0.05%
    prec, rec = y[flag].mean(), flag[y].mean()
    print(f"{fw:6s} AUC {roc_auc_score(y, s):.3f}  "
          f"precision {prec:.2f}  recall {rec:.2f}  flagged {flag.sum():,}")

df["is_flagged"] = df.score_torch > np.quantile(df.score_torch, 0.9995)
print(df[y].groupby("pattern").is_flagged.mean().round(2).to_string())
df.to_parquet("data/gold/fraud_scores.parquet", index=False)  # handoff
