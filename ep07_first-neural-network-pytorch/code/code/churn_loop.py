import torch
from sklearn.metrics import roc_auc_score


def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()                     # training mode
    total = 0.0
    for x, y in loader:               # one mini-batch at a time
        logits = model(x)             # 1. forward pass
        loss = loss_fn(logits, y)     # 2. how wrong are we?
        optimizer.zero_grad()         # 3. clear old gradients
        loss.backward()               # 4. backpropagation
        optimizer.step()              # 5. update the weights
        total += loss.item() * len(y)
    return total / len(loader.dataset)


@torch.no_grad()                      # no gradients when evaluating
def evaluate(model, loader, loss_fn):
    model.eval()                      # evaluation mode
    total, probs, ys = 0.0, [], []
    for x, y in loader:
        logits = model(x)
        total += loss_fn(logits, y).item() * len(y)
        probs.append(torch.sigmoid(logits))
        ys.append(y)
    p, y = torch.cat(probs).numpy(), torch.cat(ys).numpy()
    return total / len(loader.dataset), roc_auc_score(y, p), p, y
