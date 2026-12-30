import torch
import tensorflow as tf

x, y = 3.0, 100.0          # a basket: 3 items, worth $100

# PyTorch: tensors remember the operations applied to them
w = torch.tensor(10.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
loss = (w * x + b - y) ** 2      # prediction 30, error -70
loss.backward()                  # walk the graph backwards
print("Torch loss", loss.item(), "dw", w.grad.item(), "db", b.grad.item())

# TensorFlow: record the operations on a GradientTape
w2, b2 = tf.Variable(10.0), tf.Variable(0.0)
with tf.GradientTape() as tape:
    loss2 = (w2 * x + b2 - y) ** 2
dw, db = tape.gradient(loss2, [w2, b2])
print("TF    loss", loss2.numpy(), "dw", dw.numpy(), "db", db.numpy())

# By hand (chain rule): dL/dw = 2*err*x, dL/db = 2*err
err = 10.0 * x + 0.0 - y
print("Hand  dw", 2 * err * x, "db", 2 * err)
