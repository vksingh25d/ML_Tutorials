import keras
import tensorflow as tf
from churn_data import FEATURES, load_splits

_, _, (Xte, yte) = load_splits()
model = keras.saving.load_model("models/churn_mlp_keras.keras")
f = lambda X: tf.squeeze(model(X, training=False), -1)


def integrated_gradients(x, baseline, steps=64):
    alphas = ((tf.range(steps, dtype=tf.float32) + 0.5)
              / steps)[:, None]
    path = baseline + alphas * (x - baseline)
    with tf.GradientTape() as tape:
        tape.watch(path)
        out = tf.reduce_sum(f(path))
    grads = tape.gradient(out, path)
    return (x - baseline) * tf.reduce_mean(grads, 0)


x = tf.constant(Xte[9886])   # the same customer
base = tf.zeros_like(x)             # the average customer
attr = integrated_gradients(x, base).numpy()

p = float(f(x[None])[0])
p0 = float(f(base[None])[0])
print(f"churn risk {p:.1%}  (average customer {p0:.1%})")
for name, z, a in sorted(zip(FEATURES, x.numpy(), attr),
                         key=lambda t: -abs(t[2])):
    print(f"{name:17s} z={z:+.2f}  IG={a:+.3f}")
print(f"sum of IG {attr.sum():+.3f} = gap {p - p0:+.3f}")
