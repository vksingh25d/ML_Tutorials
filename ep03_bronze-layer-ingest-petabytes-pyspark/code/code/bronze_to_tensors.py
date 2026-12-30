import torch
import tensorflow as tf
from lakehouse import get_spark

spark = get_spark()
pdf = (spark.table("bronze.transactions")
       .select("quantity", "unit_price").toPandas())
x = pdf.to_numpy(dtype="float32")  # 2M rows x 2 columns

t_torch = torch.from_numpy(x)
t_tf = tf.constant(x)
print("Tensor shape:", tuple(t_torch.shape))

print("PyTorch mean price:", t_torch[:, 1].mean().item())
print("TF mean price:     ", tf.reduce_mean(t_tf[:, 1]).numpy())

print("NaN prices:  ", int(torch.isnan(t_torch[:, 1]).sum()))
print("Negative qty:", int((t_torch[:, 0] < 0).sum()))
