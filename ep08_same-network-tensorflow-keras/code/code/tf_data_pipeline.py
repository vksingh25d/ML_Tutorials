import tensorflow as tf
from common import FEATURES, load_split

Xtr, ytr = load_split("train")
print("Train:", Xtr.shape, "churn rate", round(float(ytr.mean()), 3))

# Slice -> shuffle -> batch -> prefetch
ds = tf.data.Dataset.from_tensor_slices((Xtr, ytr))
ds = ds.shuffle(buffer_size=len(Xtr), seed=42)
ds = ds.batch(512)
ds = ds.prefetch(tf.data.AUTOTUNE)

print("Batches per epoch:", ds.cardinality().numpy())
xb, yb = next(iter(ds))
print("One batch:", xb.shape, yb.shape, xb.dtype.name)
print("First row:")
for name, v in zip(FEATURES, xb[0].numpy()):
    print(f"  {name:<17}{v:>9.2f}")
