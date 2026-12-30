import torch
from common import load_xy, torch_mlp, MODELS

CKPT = MODELS / "churn_ckpt.pt"
torch.manual_seed(42)
xtr, ytr, *_ = load_xy()
xtr, ytr = torch.tensor(xtr), torch.tensor(ytr)
model = torch_mlp()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)


def run(epochs, crash_at=None):
    start = 0
    if CKPT.exists():                          # resume if we can
        ck = torch.load(CKPT)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["epoch"] + 1
        print(f"Resumed from checkpoint, epoch {start}")
    for epoch in range(start, epochs):
        if epoch == crash_at:
            raise RuntimeError(f"spot instance lost at epoch {epoch}")
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(xtr).squeeze(1), ytr)
        opt.zero_grad(); loss.backward(); opt.step()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "epoch": epoch}, CKPT)     # save every epoch
        print(f"epoch {epoch}  loss {loss.item():.4f}  saved")


CKPT.unlink(missing_ok=True)
try:
    run(5, crash_at=3)
except RuntimeError as e:
    print("CRASH:", e)
run(5)
