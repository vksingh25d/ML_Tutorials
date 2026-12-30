import torch

from data_torch import loaders
from models_torch import ProductCNN
from torch_loop import fit, test_report

torch.manual_seed(42)
model = ProductCNN()
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
train, val, test = loaders(size=96)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
secs = fit(model, opt, train, val, epochs=8)
test_report(model, test, "CNN from scratch", secs)
torch.save(model.state_dict(), "models/cnn_torch.pt")
