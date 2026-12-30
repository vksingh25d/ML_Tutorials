import pandas as pd
import tensorflow as tf

tf.random.set_seed(42)
df = pd.read_parquet("data/basket.parquet")
x = tf.constant(df["items"].to_numpy(), dtype=tf.float32)
y = tf.constant(df["value"].to_numpy(), dtype=tf.float32)
mu, sd = tf.reduce_mean(x), tf.math.reduce_std(x)
x = (x - mu) / sd

w = tf.Variable(0.0)
b = tf.Variable(0.0)
opt = tf.keras.optimizers.SGD(learning_rate=0.1)

for epoch in range(61):
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean((w * x + b - y) ** 2)
    grads = tape.gradient(loss, [w, b])    # autograd
    opt.apply_gradients(zip(grads, [w, b]))
    if epoch % 20 == 0:
        print(f"epoch {epoch:2d}  loss {loss.numpy():9.1f}")

print(f"w {w.numpy():.2f}  b {b.numpy():.2f}")
print(f"$ per extra item: {(w / sd).numpy():.2f}")
