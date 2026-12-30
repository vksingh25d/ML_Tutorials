import pandas as pd
import tensorflow as tf

FEATS = ["recency_days", "frequency_90d", "monetary_90d", "avg_basket",
         "return_rate", "sessions_30d", "tenure_days", "review_sentiment"]
gold = pd.read_parquet("data/gold/customer_features.parquet")
train = gold[gold.split == "train"]
norm = tf.keras.layers.Normalization()
norm.adapt(train[FEATS].values.astype("float32"))  # fit on TRAIN only


def to_dataset(df):
    X = df[FEATS].values.astype("float32")
    y = df.churned_next_90d.values.astype("float32")
    return tf.data.Dataset.from_tensor_slices((X, y))


neg, pos = train.churned_next_90d.value_counts().sort_index()
class_weight = {0: 1.0, 1: neg / pos}  # up-weight the rare class
# model.fit(ds, class_weight=class_weight)
ds = (to_dataset(train).shuffle(10_000, seed=42)
      .batch(1024).prefetch(tf.data.AUTOTUNE))
X, y = next(iter(ds))
print(f"tf batch {tuple(X.shape)}  churn={y.numpy().mean():.3f}  "
      f"class_weight[1]={class_weight[1]:.2f}")
