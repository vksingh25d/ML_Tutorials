import torch
from sklearn.metrics import roc_auc_score
from common import load_splits

torch.manual_seed(42)
S = load_splits()
(X_tr, y_tr), (X_va, y_va) = S["train"], S["val"]
mu, sd = X_tr.mean(), X_tr.std()
X = torch.tensor(((X_tr - mu) / sd).values, dtype=torch.float32)
y = torch.tensor(y_tr.values, dtype=torch.float32)

model = torch.nn.Linear(8, 1)        # logistic regression = 1 neuron
loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=(y == 0).sum() / y.sum())
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for epoch in range(300):
    opt.zero_grad()
    loss = loss_fn(model(X).squeeze(1), y)
    loss.backward()
    opt.step()

Xv = torch.tensor(((X_va - mu) / sd).values, dtype=torch.float32)
p = torch.sigmoid(model(Xv)).squeeze(1).detach().numpy()
auc = roc_auc_score(y_va, p)
print(f"PyTorch logistic regression  val ROC-AUC {auc:.3f}")
