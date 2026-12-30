import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def block(c_in, c_out):      # conv, normalise, activate, shrink
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1),
                         nn.BatchNorm2d(c_out), nn.ReLU(),
                         nn.MaxPool2d(2))


class ProductCNN(nn.Module):
    def __init__(self, n_cat=8):
        super().__init__()
        self.features = nn.Sequential(block(3, 16), block(16, 32),
                                      block(32, 64), block(64, 128))
        self.pool = nn.AdaptiveMaxPool2d(1)  # strongest signal
        self.category = nn.Linear(128, n_cat)  # head 1: product
        self.defect = nn.Linear(128, 1)        # head 2: damaged?

    def forward(self, x):
        h = self.pool(self.features(x)).flatten(1)
        return self.category(h), self.defect(h).squeeze(1)


class ProductResNet(nn.Module):
    def __init__(self, n_cat=8, pretrained=True):
        super().__init__()
        w = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=w)  # ImageNet weights
        self.backbone.fc = nn.Identity()     # drop old head
        self.category = nn.Linear(512, n_cat)
        self.defect = nn.Linear(512, 1)

    def forward(self, x):
        h = self.backbone(x)
        return self.category(h), self.defect(h).squeeze(1)


class TinyViT(nn.Module):
    def __init__(self, size=96, patch=16, dim=128, depth=4):
        super().__init__()
        n = (size // patch) ** 2           # 6 x 6 = 36 patches
        self.patchify = nn.Conv2d(3, dim, patch, stride=patch)
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            dim, nhead=4, dim_feedforward=dim * 2, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.category = nn.Linear(dim, 8)
        self.defect = nn.Linear(dim, 1)

    def forward(self, x):
        x = self.patchify(x)                  # cut + embed patches
        x = x.flatten(2).transpose(1, 2)      # (batch, 36, dim)
        x = x + self.pos                      # + position
        h = self.norm(self.encoder(x)).mean(1)  # attend, pool
        return self.category(h), self.defect(h).squeeze(1)
