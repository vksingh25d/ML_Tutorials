import numpy as np
import pandas as pd

df = pd.read_parquet("data/basket.parquet")
x, y = df["items"].to_numpy(float), df["value"].to_numpy(float)
mu, sd = x.mean(), x.std()
x = (x - mu) / sd                 # standardise the feature

w, b, lr = 0.0, 0.0, 0.1          # start from zero
for epoch in range(61):
    pred = w * x + b              # 1. predict
    err = pred - y
    loss = (err ** 2).mean()      # 2. loss (MSE)
    dw = 2 * (err * x).mean()     # 3. gradients (by hand)
    db = 2 * err.mean()
    w, b = w - lr * dw, b - lr * db   # 4. step downhill
    if epoch % 10 == 0:
        print(f"epoch {epoch:2d}  loss {loss:9.1f}  w {w:6.2f}  b {b:6.2f}")

print(f"$ per extra item: {w / sd:.2f}")
