import torch
from torch import nn


class ChurnMLP(nn.Module):
    """8 customer features -> 64 -> 32 -> 1 churn score."""

    def __init__(self, n_features=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),  # layer 1: 8 -> 64
            nn.ReLU(),
            nn.Linear(64, 32),          # layer 2: 64 -> 32
            nn.ReLU(),
            nn.Linear(32, 1),           # output: 1 logit
        )

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    torch.manual_seed(42)
    model = ChurnMLP()
    print(model)
    n = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n:,}")
    x = torch.randn(3, 8)  # 3 fake customers
    with torch.no_grad():
        logits = model(x)
    print("logits:", logits.squeeze(1).round(decimals=3))
    probs = torch.sigmoid(logits)            # score -> 0..1
    print("probs: ", probs.squeeze(1).round(decimals=3))
