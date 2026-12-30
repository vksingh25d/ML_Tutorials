import numpy as np
import tensorflow as tf
from common import SEED, load_split, mape, wape

tf.keras.utils.set_random_seed(SEED)
X_train, y_train, _ = load_split("train")
X_val, y_val, s_val = load_split("val")
X_test, y_test, s_test = load_split("test")

model = tf.keras.Sequential([
    tf.keras.Input(shape=(52, 6)),       # 52 weeks x 6 features
    tf.keras.layers.LSTM(64, return_sequences=True),
    tf.keras.layers.Dropout(0.1),
    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dense(1),            # next week (scaled)
])
model.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss="mae")
model.fit(X_train, y_train, validation_data=(X_val, y_val),
          epochs=8, batch_size=256, verbose=2)

pred = model.predict(X_test, verbose=0).ravel() * s_test
actual = y_test * s_test
m, w = mape(actual, pred), wape(actual, pred)
print(f"TEST  MAPE {m:.1f}%   WAPE {w:.1f}%")
model.save("models/demand_lstm_keras.keras")
np.save("models/pred_lstm_keras.npy", pred)
