import time
import torch
import rp_pipeline as rp

model = rp.churn_mlp_torch()
model.load_state_dict(torch.load("models/churn_mlp_torch.pt"))
model.eval()
x = torch.tensor(rp.split(rp.load_gold())[0])      # 80k real Gold customers

def bench(fn, runs=50):
    t = time.perf_counter()
    for _ in range(runs):
        fn(x)
    return (time.perf_counter() - t) / runs * 1000

with torch.no_grad():
    fast = torch.compile(model)                    # PyTorch 2: one line
    t0 = time.perf_counter()
    fast(x)                                        # first call compiles
    print(f"first call (compile) {time.perf_counter() - t0:5.1f} s")
    eager_ms, fast_ms = bench(model), bench(fast)
    same = torch.allclose(model(x), fast(x), atol=1e-5)
print(f"eager     {eager_ms:6.2f} ms per {len(x):,} customers")
print(f"compiled  {fast_ms:6.2f} ms per {len(x):,} customers")
print(f"speed-up  {eager_ms / fast_ms:.2f}x   same predictions: {same}")
