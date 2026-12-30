import torch
import tensorflow as tf

# 3 order lines: [quantity, unit_price]
x = torch.tensor([[2., 27.59], [4., 18.87], [1., 9.98]])
print("x:", tuple(x.shape), "  x.T:", tuple(x.T.shape))
print("reshape(1, 6):", tuple(x.reshape(1, 6).shape))

# Broadcasting: (3, 2) * (2,) -> +10% on price only
uplift = torch.tensor([1.0, 1.10])
print("Torch:", (x * uplift)[:, 1])
print("TF:   ", (tf.constant(x.numpy()) * [1.0, 1.10])[:, 1].numpy())

# Standardise each column: (x - mean) / std
z = (x - x.mean(dim=0)) / x.std(dim=0)
print("z col means:", z.mean(dim=0).abs().round(decimals=3))

# A linear model is a matrix multiply: (3,2) @ (2,1)
w, b = torch.tensor([[5.0], [1.0]]), 2.0
print("x @ w + b:", (x @ w + b).squeeze())
