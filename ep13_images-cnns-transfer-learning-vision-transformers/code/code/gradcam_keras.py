import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from data_tf import load

model = keras.models.load_model(
    "models/product_vision_keras.keras")
conv = model.get_layer("top_activation").output   # last conv maps
out = model.get_layer("defect").output
grad_model = keras.Model(model.inputs, [conv, out])

gold = pd.read_parquet("data/gold/product_images.parquet")
dmg = gold[(gold.split == "test") & (gold.defect_flag == 1)]
df = dmg.groupby("category").head(1).iloc[:6]      # 6 damaged
x = tf.stack([load(p, 96) for p in df.image_path])

with tf.GradientTape() as tape:             # record forward pass
    maps, defect = grad_model(x)
grads = tape.gradient(defect, maps)
weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
cam = tf.nn.relu(tf.reduce_sum(weights * maps, axis=-1))
cam = tf.image.resize(cam[..., None], (96, 96))[..., 0]
cam = cam / tf.reduce_max(cam, axis=(1, 2), keepdims=True)

np.save("results/gradcam_keras.npy", cam.numpy())
print("heatmaps:", tuple(cam.shape))
probs = defect.numpy().ravel()
for iid, cat, p in zip(df.image_id, df.category, probs):
    print(f"{iid}  {cat:<11}  P(damaged) {p:.2f}")
