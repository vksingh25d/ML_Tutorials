import numpy as np
import pandas as pd
import tensorflow as tf
import torch
from PIL import Image

gold = pd.read_parquet("data/gold/product_images.parquet")
img = Image.open(gold.image_path[0])         # one product photo
print("PIL image:", img.size, img.mode)

arr = np.array(img)                          # height x width x colour
print("NumPy:", arr.shape, arr.dtype)
print("Pixel range:", arr.min(), "to", arr.max())
print("Top-left pixel (R, G, B):", arr[0, 0].tolist())

t = torch.from_numpy(arr).permute(2, 0, 1) / 255   # channels first
x = tf.convert_to_tensor(arr) / 255                # channels last
print("PyTorch    C,H,W:", tuple(t.shape), t.dtype)
print("TensorFlow H,W,C:", tuple(x.shape), x.dtype.name)

print(f"Numbers in one photo: {arr.size:,}")
print(f"60M photos = {60e6 * arr.size / 1e12:.1f} trillion numbers")
