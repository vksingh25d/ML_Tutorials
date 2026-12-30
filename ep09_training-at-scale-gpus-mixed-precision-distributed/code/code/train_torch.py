import sys, time
import torch
from common import load_xy, torch_mlp, auc

mode = sys.argv[1]                      # fp32 | amp | compile
torch.manual_seed(42)
xtr, ytr, xva, yva, _ = load_xy()
xtr, ytr = torch.tensor(xtr), torch.tensor(ytr)
model = torch_mlp(width=512)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = torch.nn.BCEWithLogitsLoss()
step_model = torch.compile(model) if mode == "compile" else model
dtype = torch.bfloat16 if mode == "amp" else torch.float32

for epoch in range(4):                  # epoch 0 = warm-up (compiles)
    if epoch == 1:
        start = time.perf_counter()
    for i in range(0, len(xtr), 1024):
        xb, yb = xtr[i:i + 1024], ytr[i:i + 1024]
        with torch.autocast("cpu", dtype=dtype, enabled=mode == "amp"):
            loss = loss_fn(step_model(xb).squeeze(1), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
secs = (time.perf_counter() - start) / 3

model.eval()
with torch.no_grad():
    p = torch.sigmoid(model(torch.tensor(xva))).squeeze(1)
print(f"torch {mode:8} {secs:5.2f} s/epoch  val AUC {auc(yva, p)}")
