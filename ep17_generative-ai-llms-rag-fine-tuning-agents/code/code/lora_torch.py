import torch
import torch.nn as nn

torch.manual_seed(42)

class LoRALinear(nn.Module):
    """y = W x + (alpha/r) * B A x; only A and B learn."""
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)       # freeze W
        d_in, d_out = base.in_features, base.out_features
        self.A = nn.Parameter(torch.randn(r, d_in) * 0.01)
        self.B = nn.Parameter(torch.zeros(d_out, r))
        self.scale = alpha / r

    def forward(self, x):
        lora = x @ self.A.T @ self.B.T
        return self.base(x) + lora * self.scale

layer = LoRALinear(nn.Linear(1536, 1536))         # Qwen-sized
ps = list(layer.parameters())
total = sum(p.numel() for p in ps)
train = sum(p.numel() for p in ps if p.requires_grad)
print(f"Trainable: {train:,} of {total:,} ({train/total:.2%})")

# Teach the frozen layer a new low-rank "skill"
x = torch.randn(2048, 1536)
skill = torch.randn(1536, 4) @ torch.randn(4, 1536) * 0.05
target = layer.base(x) + x @ skill
opt = torch.optim.Adam([layer.A, layer.B], lr=1e-2)
for step in range(301):
    loss = nn.functional.mse_loss(layer(x), target)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}  loss {loss.item():.4f}")
