import json, time
import keras
import tensorflow as tf
from common import load_split
keras.utils.set_random_seed(42)

# 1. Data: Normalization layer + tf.data pipeline
Xtr, ytr = load_split("train")
Xva, yva = load_split("val")
norm = keras.layers.Normalization()
norm.adapt(Xtr)
def make_ds(X, y, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(len(X), seed=42)
    return ds.batch(512).prefetch(tf.data.AUTOTUNE)
train_ds, val_ds = make_ds(Xtr, ytr, True), make_ds(Xva, yva)

# 2. Model: Functional API
inputs = keras.Input(shape=(8,), name="features")
x = norm(inputs)
x = keras.layers.Dense(64, activation="relu")(x)
x = keras.layers.Dropout(0.2)(x)
x = keras.layers.Dense(32, activation="relu")(x)
x = keras.layers.Dropout(0.2)(x)
outputs = keras.layers.Dense(1, activation="sigmoid")(x)
model = keras.Model(inputs, outputs, name="churn_mlp")

# 3. Loss + optimizer: compile()
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy",
              metrics=[keras.metrics.AUC(name="auc")])

# 4. Train: fit() + callbacks do the loop for you
log = keras.callbacks.LambdaCallback(on_epoch_end=lambda e, l: print(
    f"epoch {e + 1:2d}  loss {l['loss']:.4f}  val_auc {l['val_auc']:.4f}"))
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_auc", mode="max",
        patience=5, restore_best_weights=True),
    keras.callbacks.ModelCheckpoint("models/churn_mlp_keras.keras",
        monitor="val_auc", mode="max", save_best_only=True),
    keras.callbacks.TensorBoard(log_dir="logs/keras"),
    log,
]
t0 = time.time()
history = model.fit(train_ds, validation_data=val_ds, epochs=30,
                    callbacks=callbacks, verbose=0)

# 5. Save
secs = time.time() - t0
print(f"best val_auc {max(history.history['val_auc']):.4f}  ({secs:.0f}s)")
json.dump({"val_auc": history.history["val_auc"], "secs": secs},
          open("models/hist_keras.json", "w"))
