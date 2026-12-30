import torch
import tensorflow as tf


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")   # NVIDIA GPU
    if torch.backends.mps.is_available():
        return torch.device("mps")    # Apple silicon
    return torch.device("cpu")


dev = pick_device()
print("PyTorch device:", dev, "| CPU threads:", torch.get_num_threads())
print("TF devices:    ", [d.device_type for d in tf.config.list_physical_devices()])

x = torch.randn(4096, 8)              # one batch: 4,096 customers x 8 features
model = torch.nn.Linear(8, 1).to(dev)
print("Batch on:", x.to(dev).device, "| Weights on:", next(model.parameters()).device)
