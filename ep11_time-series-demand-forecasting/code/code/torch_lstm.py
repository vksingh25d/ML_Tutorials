import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from common import SEED, load_split, mape, wape

torch.manual_seed(SEED)
X_train, y_train, _ = load_split("train")
X_val, y_val, s_val = load_split("val")
X_test, y_test, s_test = load_split("test")

class DemandLSTM(nn.Module):
    def __init__(self, n_features=6, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2,
                            batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                # x: (batch, 52, 6)
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)  # next week (scaled)

model = DemandLSTM()
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
loss_fn = nn.L1Loss()                    # absolute error, like WAPE
data = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
loader = DataLoader(data, batch_size=256, shuffle=True)

for epoch in range(1, 9):
    model.train()
    for xb, yb in loader:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        p_val = model(torch.tensor(X_val)).numpy()
    w = wape(y_val * s_val, p_val * s_val)
    msg = f"epoch {epoch}  train L1 {loss.item():.3f}"
    print(f"{msg}  val WAPE {w:.1f}%")

with torch.no_grad():
    pred = model(torch.tensor(X_test)).numpy() * s_test
actual = y_test * s_test
m, w = mape(actual, pred), wape(actual, pred)
print(f"TEST  MAPE {m:.1f}%   WAPE {w:.1f}%")
torch.save(model.state_dict(), "models/demand_lstm_torch.pt")
np.save("models/pred_lstm_torch.npy", pred)
