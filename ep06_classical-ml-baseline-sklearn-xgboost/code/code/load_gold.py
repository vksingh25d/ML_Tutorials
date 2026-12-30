import pandas as pd
from common import FEATURES, TARGET

gold = pd.read_parquet("data/gold/customer_features.parquet")
print(f"Rows: {len(gold):,}   Features: {len(FEATURES)}")

# One snapshot per split: train on the past, test on the future
for split in ["train", "val", "test"]:
    d = gold[gold.split == split]
    print(f"{split:<5} {d.snapshot_date.iloc[0]:%Y-%m-%d}"
          f"  rows {len(d):>6,}  churn {d[TARGET].mean():.1%}")

print(gold[FEATURES[:5] + [TARGET]].head(3).round(1).to_string(index=False))
