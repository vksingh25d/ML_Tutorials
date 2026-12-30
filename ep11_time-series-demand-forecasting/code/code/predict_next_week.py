import numpy as np
import pandas as pd
import tensorflow as tf
from common import FEATURES, GOLD, KEY, LOOKBACK, add_features, holiday_flag

gold = pd.read_parquet(GOLD).sort_values(KEY + ["week"])
last = gold.week.max()
next_week = last + pd.Timedelta(weeks=1)        # a week the model has never seen

# The plan for next week: no promotion, same price, calendar tells us about holidays
plan = gold[gold.week == last].assign(week=next_week, units=0, promo_flag=0,
                                      holiday_flag=holiday_flag(next_week))
gold = add_features(pd.concat([gold, plan]), pd.read_parquet("data/gold/train_stats.parquet"))

X, keys = [], []
for (store, sku), g in gold.groupby(KEY):
    v = g[FEATURES].to_numpy("float32")[-LOOKBACK - 1:]
    X.append(np.concatenate([v[:-1, :1], v[1:, 1:]], axis=1))
    keys.append((store, sku, g.scale.iloc[0]))

model = tf.keras.models.load_model("models/demand_lstm_keras.keras")
pred = model.predict(np.stack(X), verbose=0).ravel().clip(0)
out = pd.DataFrame(keys, columns=KEY + ["scale"])
out["week"] = next_week.date()
out["forecast_units"] = (pred * out.scale).round().astype(int)
out = out.drop(columns="scale")
out.to_csv("demand_forecast_next_week.csv", index=False)

print(f"Forecast for week of {next_week.date()} (holiday week: {bool(holiday_flag(next_week))})")
print(out.head(5).to_string(index=False))
print(f"Store-SKU pairs: {len(out):,}   total units: {out.forecast_units.sum():,}")
print(f"Last week actual total: {pd.read_parquet(GOLD).query('week == @last').units.sum():,}")
