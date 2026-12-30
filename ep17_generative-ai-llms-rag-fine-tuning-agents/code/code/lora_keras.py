import keras
import tensorflow as tf

keras.utils.set_random_seed(42)

class LoRADense(keras.layers.Layer):
    """y = W x + (alpha/r) * B A x; only A and B learn."""
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        self.base.trainable = False                  # freeze W

    def build(self, shape):
        self.base.build(shape)
        init = keras.initializers.RandomNormal(stddev=0.01)
        self.A = self.add_weight((shape[-1], self.r), init)
        self.B = self.add_weight((self.r, self.base.units), "zeros")

    def call(self, x):
        lora = x @ self.A @ self.B
        return self.base(x) + lora * self.scale

layer = LoRADense(keras.layers.Dense(1536))       # Qwen-sized
layer.build((None, 1536))
total = layer.count_params()
train = sum(int(tf.size(w)) for w in layer.trainable_weights)
print(f"Trainable: {train:,} of {total:,} ({train/total:.2%})")

# Teach the frozen layer a new low-rank "skill"
x = tf.random.normal((2048, 1536))
skill = tf.random.normal((1536, 4)) @ tf.random.normal((4, 1536))
target = layer.base(x) + x @ (skill * 0.05)
opt = keras.optimizers.Adam(1e-2)
for step in range(301):
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean((layer(x) - target) ** 2)
    grads = tape.gradient(loss, layer.trainable_weights)
    opt.apply_gradients(zip(grads, layer.trainable_weights))
    if step % 100 == 0:
        print(f"step {step:3d}  loss {float(loss):.4f}")
