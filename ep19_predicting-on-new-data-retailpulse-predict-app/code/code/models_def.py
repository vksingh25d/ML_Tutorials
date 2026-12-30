"""PyTorch networks from episodes 7, 12 and 13 (Keras twins are built in upstream.py)."""
import re

import torch
from torch import nn


class ChurnMLP(nn.Module):
    def __init__(self, n_in=8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class SentimentBag(nn.Module):
    def __init__(self, vocab_size, dim=16):
        super().__init__()
        self.emb = nn.EmbeddingBag(vocab_size, dim, mode="mean", padding_idx=0)
        self.out = nn.Linear(dim, 1)

    def forward(self, ids, offsets):
        return self.out(self.emb(ids, offsets)).squeeze(-1)


class DefectCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool2d(1),
            nn.Flatten(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def tokens(text):
    return re.findall(r"[a-z']+", str(text).lower())


def encode(texts, vocab):
    ids, offsets = [], []
    for t in texts:
        offsets.append(len(ids))
        ids.extend(vocab.get(w, 0) for w in tokens(t)) if tokens(t) else ids.append(0)
    return torch.tensor(ids), torch.tensor(offsets)
