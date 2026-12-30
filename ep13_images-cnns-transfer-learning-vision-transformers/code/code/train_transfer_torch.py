import torch

from data_torch import loaders
from models_torch import ProductResNet
from torch_loop import fit, test_report

torch.manual_seed(42)
model = ProductResNet()            # ImageNet + new heads
train, val, test = loaders(size=96)

# Stage 1: freeze the backbone, train only the two new heads
for p in model.backbone.parameters():
    p.requires_grad = False
heads = [*model.category.parameters(), *model.defect.parameters()]
opt = torch.optim.AdamW(heads, lr=1e-3)
secs = fit(model, opt, train, val, epochs=1)

# Stage 2: unfreeze the last block, fine-tune gently
for p in model.backbone.layer4.parameters():
    p.requires_grad = True
trainable = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(trainable, lr=1e-4)  # 10x smaller
secs += fit(model, opt, train, val, epochs=2, start=2)

test_report(model, test, "ResNet-18 transfer", secs)
torch.save(model.state_dict(), "models/product_vision_torch.pt")
