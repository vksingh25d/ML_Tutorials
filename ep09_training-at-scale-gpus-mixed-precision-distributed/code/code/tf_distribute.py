import tensorflow as tf
import keras
from common import load_xy, keras_mlp, auc, MODELS

cpu = tf.config.list_physical_devices("CPU")[0]
tf.config.set_logical_device_configuration(       # 1 CPU -> 4 "devices"
    cpu, [tf.config.LogicalDeviceConfiguration()] * 4)

strategy = tf.distribute.MirroredStrategy(
    [d.name for d in tf.config.list_logical_devices("CPU")])
print("Replicas in sync:", strategy.num_replicas_in_sync)

keras.utils.set_random_seed(42)
xtr, ytr, xva, yva, _ = load_xy()
with strategy.scope():                            # variables mirrored
    model = keras_mlp(width=512)
    model.compile(optimizer=keras.optimizers.AdamW(1e-3 * 2),
                  loss="binary_crossentropy")

global_batch = 1024 * strategy.num_replicas_in_sync
ds = (tf.data.Dataset.from_tensor_slices((xtr, ytr))
      .shuffle(100_000, seed=42).batch(global_batch).prefetch(tf.data.AUTOTUNE))
hist = model.fit(ds, epochs=3, verbose=0)
print("Loss per epoch:", [round(l, 3) for l in hist.history["loss"]])
print("Val AUC:", auc(yva, model.predict(xva, verbose=0)))
model.save(MODELS / "churn_mlp_keras.keras")
print("Saved", MODELS / "churn_mlp_keras.keras")
