import keras
import numpy as np
import tensorflow as tf

from rs_common import MODELS, N_ITEMS, evaluate, holdout, item_features, train_pairs, user_features

keras.utils.set_random_seed(42)


def tower(vocab_sizes, name, dim=32):
    x = keras.Input((len(vocab_sizes),), dtype="int32")
    h = keras.layers.Concatenate()([
        keras.layers.Embedding(n, 16, embeddings_initializer=keras.initializers.RandomNormal(stddev=1.0))(x[:, k])
        for k, n in enumerate(vocab_sizes)])   # N(0, 1) start, same as PyTorch's nn.Embedding
    h = keras.layers.Dense(64, activation="relu")(h)
    out = keras.layers.UnitNormalization()(keras.layers.Dense(dim)(h))
    return keras.Model(x, out, name=name)


UF, IF = user_features(), item_features()
user_tower = tower(UF.max(0) + 1, "user_tower")   # id, country, tier, age band
item_tower = tower(IF.max(0) + 1, "item_tower")   # sku, category, price decile


class TwoTower(keras.Model):
    """Same in-batch softmax retrieval loss that TensorFlow Recommenders' Retrieval task computes."""
    def __init__(self, user_tower, item_tower, log_q):
        super().__init__()
        self.user_tower, self.item_tower, self.log_q = user_tower, item_tower, log_q

    def call(self, inputs):
        x_user, x_item, sku = inputs
        logits = keras.ops.matmul(self.user_tower(x_user), keras.ops.transpose(self.item_tower(x_item)))
        return logits / 0.05 - keras.ops.take(self.log_q, sku)   # every other SKU in the batch is a negative


u, i = train_pairs()
order = np.random.default_rng(42).permutation(len(u))   # events are time-ordered: mix them first
u, i = u[order], i[order]
log_q = np.log(np.bincount(i, minlength=N_ITEMS) / len(i) + 1e-9).astype("float32")
model = TwoTower(user_tower, item_tower, log_q)
model.compile(optimizer=keras.optimizers.Adam(0.003),
              loss=lambda _, logits: keras.losses.sparse_categorical_crossentropy(
                  keras.ops.arange(keras.ops.shape(logits)[0]), logits, from_logits=True))


def batch_features(uu, ii):
    xu = tf.gather(UF, uu)
    xu = tf.where(tf.random.uniform((tf.shape(uu)[0], 1)) < 0.1, xu * [0, 1, 1, 1], xu)  # hide id 10%
    return (xu, tf.gather(IF, ii), ii), tf.zeros_like(uu)


ds = (tf.data.Dataset.from_tensor_slices((u, i)).shuffle(500_000, seed=42)
      .batch(2048, drop_remainder=True).map(batch_features))
model.fit(ds, epochs=4, verbose=2)

Q, C = user_tower.predict(UF, batch_size=8192, verbose=0), item_tower.predict(IF, batch_size=8192, verbose=0)
evaluate(lambda batch: Q[batch] @ C.T, "Two-tower (TensorFlow)", *holdout())

MODELS.mkdir(exist_ok=True)
user_tower.save(MODELS / "recsys_two_tower_tf_user.keras")
item_tower.save(MODELS / "recsys_two_tower_tf_item.keras")
np.savez(MODELS / "recsys_two_tower_tf_embeddings.npz", users=Q, items=C)
print("saved models/recsys_two_tower_tf_{user,item}.keras + embeddings", Q.shape, C.shape)
