import time
import torch
import tensorflow as tf

if torch.cuda.is_available():
    device = "cuda"              # NVIDIA GPU
elif torch.backends.mps.is_available():
    device = "mps"               # Apple silicon GPU
else:
    device = "cpu"
print("PyTorch device:", device)

x = torch.randn(2000, 2000).to(device)   # move data
t0 = time.perf_counter()
y = x @ x                                 # runs there
print(f"matmul on {y.device}: {(time.perf_counter() - t0) * 1000:.0f} ms")

print("TF sees:", [d.device_type for d in tf.config.list_physical_devices()])
with tf.device("/CPU:0"):                 # optional: pin a device
    z = tf.random.normal((2000, 2000)) @ tf.random.normal((2000, 2000))
print("TF ran on:", z.device.split("/")[-1])
