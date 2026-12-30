import torch
import tensorflow as tf

# A tiny basket: [quantity, unit_price] for 3 order lines
basket = [[2, 19.99], [1, 5.49], [3, 12.00]]

t_torch = torch.tensor(basket)
t_tf = tf.constant(basket)

print("PyTorch shape:", tuple(t_torch.shape), t_torch.dtype)
print("TF shape:     ", tuple(t_tf.shape), t_tf.dtype)

# Line totals = quantity * unit_price
print("Torch totals:", t_torch[:, 0] * t_torch[:, 1])
print("TF totals:   ", (t_tf[:, 0] * t_tf[:, 1]).numpy())

totals = t_torch[:, 0] * t_torch[:, 1]
print("Basket value:", round(totals.sum().item(), 2))
