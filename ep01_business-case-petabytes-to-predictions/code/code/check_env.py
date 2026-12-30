import platform
import torch
import tensorflow as tf

print("Python     ", platform.python_version())
print("PyTorch    ", torch.__version__)
print("TensorFlow ", tf.__version__)

print("Torch GPU? ", torch.cuda.is_available())
print("TF GPUs    ", tf.config.list_physical_devices("GPU"))
