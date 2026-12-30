import pandas as pd
import torch

torch.manual_seed(42)
df = pd.read_parquet("data/basket.parquet")
x = torch.tensor(df["items"].to_numpy(), dtype=torch.float32)
y = torch.tensor(df["value"].to_numpy(), dtype=torch.float32)
mu, sd = x.mean(), x.std(correction=0)
x = (x - mu) / sd

w = torch.zeros(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
opt = torch.optim.SGD([w, b], lr=0.1)

for epoch in range(61):
    loss = ((w * x + b - y) ** 2).mean()   # predict + loss
    opt.zero_grad()                        # clear old grads
    loss.backward()                        # autograd
    opt.step()                             # w -= lr * w.grad
    if epoch % 20 == 0:
        print(f"epoch {epoch:2d}  loss {loss.item():9.1f}")

print(f"w {w.item():.2f}  b {b.item():.2f}")
print(f"$ per extra item: {(w / sd).item():.2f}")
