import numpy as np
import tensorflow as tf
import torch
import torch.nn.functional as F

rng = np.random.default_rng(42)
z1, z2 = rng.normal(size=(2, 4, 16)).astype("float32")  # 4 pairs

def info_nce_torch(a, b, t=0.2):
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    return F.cross_entropy(a @ b.T / t, torch.arange(len(a)))

def info_nce_tf(a, b, t=0.2):
    a, b = tf.math.l2_normalize(a, 1), tf.math.l2_normalize(b, 1)
    logits = tf.matmul(a, b, transpose_b=True) / t
    return tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
        tf.range(len(a)), logits, from_logits=True))

a, b = torch.tensor(z1), torch.tensor(z2)
print("PyTorch InfoNCE:", round(info_nce_torch(a, b).item(), 4))
print("TF      InfoNCE:", round(float(info_nce_tf(z1, z2)), 4))
print("Matched pair (z1 vs z1):", round(float(info_nce_tf(z1, z1)), 4))
