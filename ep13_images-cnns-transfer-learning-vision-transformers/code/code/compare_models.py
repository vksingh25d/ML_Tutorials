import glob
import json

import pandas as pd

df = pd.DataFrame([json.load(open(f)) for f in glob.glob("results/*.json")])
df = df.sort_values("defect_auc", ascending=False)
show = df[["model", "framework", "params", "train_min", "category_acc", "defect_auc", "defect_recall"]]
print(show.to_string(index=False, formatters={
    "params": "{:,}".format, "category_acc": "{:.1%}".format,
    "defect_auc": "{:.3f}".format, "defect_recall": "{:.1%}".format}))
best = df.iloc[0]
print(f"\nBest damage detector: {best.model} ({best.framework}), AUC {best.defect_auc:.3f}")
