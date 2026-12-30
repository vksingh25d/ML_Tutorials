import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers

tf.keras.utils.set_random_seed(42)
df = pd.read_parquet("data/gold/fraud_features.parquet")
FEATS = [c for c in df.columns if c.startswith("f_")]
X = df[FEATS].values  # all lines, NO labels used

model = tf.keras.Sequential([
    tf.keras.Input((5,)),
    layers.Dense(16, "relu"), layers.Dense(2),   # encoder -> code
    layers.Dense(16, "relu"), layers.Dense(5)])  # decoder -> rebuild
model.compile(optimizer="adam", loss="huber")  # robust to extremes

# input = target: the network learns to copy X through a bottleneck
model.fit(X, X, epochs=3, batch_size=1024, verbose=2)

rebuilt = model.predict(X, batch_size=8192, verbose=0)
df["score"] = ((rebuilt - X) ** 2).mean(axis=1)
model.save("models/fraud_autoencoder_keras.keras")
df[["line_id", "score"]].to_parquet("data/gold/fraud_scores_keras.parquet")
