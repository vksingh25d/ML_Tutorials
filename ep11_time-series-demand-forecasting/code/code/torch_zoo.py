import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from common import SEED, load_split, mape, wape

X_train, y_train, _ = load_split("train")
X_test, y_test, s_test = load_split("test")

class DemandGRU(nn.Module):              # an LSTM with fewer gates
    def __init__(self, f=6, h=64):
        super().__init__()
        self.rnn = nn.GRU(f, h, batch_first=True)
        self.head = nn.Linear(h, 1)
    def forward(self, x):
        return self.head(self.rnn(x)[0][:, -1]).squeeze(-1)

class DemandTCN(nn.Module):              # causal, dilated convolutions
    def __init__(self, f=6, ch=32):
        super().__init__()
        layers = []
        for i, d in enumerate([1, 2, 4, 8, 16]):
            c_in = f if i == 0 else ch
            layers += [nn.ConstantPad1d((2 * d, 0), 0.0),  # past only
                       nn.Conv1d(c_in, ch, 3, dilation=d), nn.ReLU()]
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(ch, 1)
    def forward(self, x):                # (batch, features, weeks)
        h = self.net(x.transpose(1, 2))
        return self.head(h[:, :, -1]).squeeze(-1)

class DemandTransformer(nn.Module):      # self-attention over 52 weeks
    def __init__(self, f=6, d=32):
        super().__init__()
        self.inp, self.head = nn.Linear(f, d), nn.Linear(d, 1)
        enc = nn.TransformerEncoderLayer(d, 4, 64, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=2)
    def forward(self, x):
        return self.head(self.enc(self.inp(x))[:, -1]).squeeze(-1)

def train(model, epochs=4):
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    data = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    loader = DataLoader(data, batch_size=256, shuffle=True)
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            nn.functional.l1_loss(model(xb), yb).backward()
            opt.step()
    with torch.no_grad():
        return model.eval()(torch.tensor(X_test)).numpy() * s_test

for name, cls in [("gru", DemandGRU), ("tcn", DemandTCN),
                  ("transformer", DemandTransformer)]:
    torch.manual_seed(SEED)
    model, t0 = cls(), time.time()
    pred = train(model)
    n = sum(p.numel() for p in model.parameters())
    actual = y_test * s_test
    m, w = mape(actual, pred), wape(actual, pred)
    print(f"torch {name:12s} params {n:6,d}  MAPE {m:5.1f}%  "
          f"WAPE {w:5.1f}%  ({time.time() - t0:.0f}s)")
    torch.save(model.state_dict(), f"models/demand_{name}_torch.pt")
    np.save(f"models/pred_{name}_torch.npy", pred)
