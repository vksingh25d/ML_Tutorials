import keras
import tensorflow as tf

from rs_common import N_ITEMS, N_USERS, evaluate, holdout, train_pairs

keras.utils.set_random_seed(42)

u_in, pos_in, neg_in = (keras.Input((), dtype="int32") for _ in range(3))
user = keras.layers.Embedding(N_USERS, 32, embeddings_initializer=keras.initializers.RandomNormal(0, 0.1),
                              embeddings_regularizer=keras.regularizers.l2(1e-7))
item = keras.layers.Embedding(N_ITEMS, 32, embeddings_initializer=keras.initializers.RandomNormal(0, 0.1),
                              embeddings_regularizer=keras.regularizers.l2(1e-7))
gap = keras.ops.sum(user(u_in) * (item(pos_in) - item(neg_in)), axis=-1)   # picked minus random
model = keras.Model([u_in, pos_in, neg_in], gap)
model.compile(optimizer=keras.optimizers.Adam(0.005),
              loss=lambda _, g: -keras.ops.log_sigmoid(g))                   # BPR

u, i = train_pairs()
ds = (tf.data.Dataset.from_tensor_slices((u.astype("int32"), i.astype("int32")))
      .shuffle(500_000, seed=42).batch(4096)
      .map(lambda a, b: ((a, b, tf.random.uniform(tf.shape(b), 1, N_ITEMS, tf.int32)), tf.zeros_like(a))))
model.fit(ds, epochs=4, verbose=2)

U, V = user.embeddings.numpy(), item.embeddings.numpy()
evaluate(lambda batch: U[batch] @ V.T, "Matrix factorisation (TF)", *holdout())
