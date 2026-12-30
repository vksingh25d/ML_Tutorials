import numpy as np
import pandas as pd
from common import FEATURES, GOLD, KEY, LOOKBACK, add_features

gold = pd.read_parquet(GOLD).sort_values(KEY + ["week"])
weeks = np.sort(gold.week.unique())
val_start, test_start = weeks[-52], weeks[-26]   # split by TIME, never shuffle the future in

# Scaling statistics come from TRAIN weeks only -> no leakage
train = gold[gold.week < val_start].groupby(KEY)
stats = pd.DataFrame({"scale": train.units.mean(), "list_price": train.price.max()})
stats.to_parquet("data/gold/train_stats.parquet")
gold = add_features(gold, stats)

X, y, meta = [], [], []
for (store, sku), g in gold.groupby(KEY):
    v = g[FEATURES].to_numpy("float32")
    rows = np.concatenate([v[:-1, :1], v[1:, 1:]], axis=1)  # past units + known plans for week t
    for t in range(LOOKBACK, len(g)):
        X.append(rows[t - LOOKBACK:t]); y.append(v[t, 0])
        meta.append((store, sku, g.week.iloc[t], g.scale.iloc[0]))
X, y, meta = np.stack(X), np.array(y, "float32"), pd.DataFrame(meta, columns=KEY + ["week", "scale"])

split = {"train": meta.week < val_start, "val": meta.week.between(val_start, test_start, "left"),
         "test": meta.week >= test_start}
out = {}
for name, m in split.items():
    m = m.to_numpy()
    out.update({f"X_{name}": X[m], f"y_{name}": y[m], f"scale_{name}": meta.scale[m].to_numpy("float32"),
                f"store_{name}": meta.store_id[m], f"sku_{name}": meta.sku_id[m], f"week_{name}": meta.week[m]})
    print(f"{name:5s} X {X[m].shape}  y {y[m].shape}  weeks {meta.week[m].min().date()} .. {meta.week[m].max().date()}")
np.savez("data/gold/windows.npz", **out)
print("features per week:", FEATURES)
