import sys
import pandas as pd
import torch
import tensorflow as tf
sys.path.append("../../..")  # template root
from retailpulse.data_gen import generate

bronze = generate("data/bronze")  # same seed-42 sample as Ep 1
tx = pd.read_parquet(bronze / "transactions.parquet")
arr = tx[["quantity", "unit_price"]].to_numpy()
print("NumPy: ", arr.shape, arr.dtype)

t = torch.from_numpy(arr)        # shares memory, no copy
g = tf.convert_to_tensor(arr)    # TensorFlow makes a copy
print("Torch: ", tuple(t.shape), t.dtype)
print("TF:    ", tuple(g.shape), g.dtype.name)

print("ndim:", t[0, 1].ndim, t[:, 0].ndim, t.ndim)
x = t.float()                    # float64 -> float32
print("MB:", arr.nbytes / 1e6, "->", x.nbytes / 1e6)
