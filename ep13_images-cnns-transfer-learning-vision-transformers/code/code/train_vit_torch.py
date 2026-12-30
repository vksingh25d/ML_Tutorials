import torch

from data_torch import loaders
from models_torch import TinyViT
from torch_loop import fit, test_report

torch.manual_seed(42)
model = TinyViT()
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
train, val, test = loaders(size=96)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
secs = fit(model, opt, train, val, epochs=10)
test_report(model, test, "ViT from scratch", secs)
torch.save(model.state_dict(), "models/vit_torch.pt")
