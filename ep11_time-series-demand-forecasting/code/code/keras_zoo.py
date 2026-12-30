import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers
from common import SEED, load_split, mape, wape

X_train, y_train, _ = load_split("train")
X_test, y_test, s_test = load_split("test")

def gru():
    inp = layers.Input((52, 6))
    return Model(inp, layers.Dense(1)(layers.GRU(64)(inp)))

def tcn():
    x = inp = layers.Input((52, 6))
    for d in [1, 2, 4, 8, 16]:          # causal = only look at the past
        x = layers.Conv1D(32, 3, padding="causal", dilation_rate=d,
                          activation="relu")(x)
    return Model(inp, layers.Dense(1)(x[:, -1]))

def transformer():
    inp = layers.Input((52, 6))
    x = layers.Dense(32)(inp)
    for _ in range(2):                  # attention + feed-forward
        att = layers.MultiHeadAttention(4, 8, dropout=0.1)(x, x)
        x = layers.LayerNormalization()(x + att)
        ff = layers.Dense(32)(layers.Dense(64, activation="relu")(x))
        x = layers.LayerNormalization()(x + ff)
    return Model(inp, layers.Dense(1)(x[:, -1]))

for name, build in [("gru", gru), ("tcn", tcn),
                    ("transformer", transformer)]:
    tf.keras.utils.set_random_seed(SEED)
    model, t0 = build(), time.time()
    model.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss="mae")
    model.fit(X_train, y_train, epochs=4, batch_size=256, verbose=0)
    pred = model.predict(X_test, verbose=0).ravel() * s_test
    actual = y_test * s_test
    m, w = mape(actual, pred), wape(actual, pred)
    print(f"keras {name:12s} params {model.count_params():6,d}  "
          f"MAPE {m:5.1f}%  WAPE {w:5.1f}%  ({time.time() - t0:.0f}s)")
    model.save(f"models/demand_{name}_keras.keras")
    np.save(f"models/pred_{name}_keras.npy", pred)
