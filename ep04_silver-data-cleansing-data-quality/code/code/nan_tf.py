import pandas as pd, tensorflow as tf
from deltalake import DeltaTable

bronze = pd.read_parquet("data/bronze/transactions.parquet")
silver = DeltaTable("data/silver/transactions").to_pandas()
cols = ["quantity", "unit_price"]

w = tf.Variable(tf.zeros(2))
for name, df in [("bronze", bronze), ("silver", silver)]:
    x = tf.constant(df[cols].to_numpy()[:100_000],
                    dtype=tf.float32)
    y = x[:, 0] * x[:, 1]                 # target: line amount
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean((tf.linalg.matvec(x, w) - y) ** 2)
    g = tape.gradient(loss, w).numpy().tolist()
    grad = [round(v, 1) for v in g]
    print(f"{name}: loss={float(loss):.1f}  grad={grad}")
