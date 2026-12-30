import json
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from churn_data import load_splits

(Xtr, ytr), (Xva, yva), _ = load_splits(n_train=4000)
Xtr, ytr = torch.tensor(Xtr), torch.tensor(ytr)
Xva, yva = torch.tensor(Xva), torch.tensor(yva)


def make_model(dropout=0.0, bn=False, width=256):
    layers, d = [], Xtr.shape[1]
    for _ in range(3):
        layers.append(nn.Linear(d, width))
        if bn:
            layers.append(nn.BatchNorm1d(width))
        layers += [nn.ReLU(), nn.Dropout(dropout)]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, 1))


def train(dropout=0.0, bn=False, wd=0.0, epochs=200,
          patience=None, cosine=False):
    torch.manual_seed(42)
    model = make_model(dropout, bn)
    opt = torch.optim.AdamW(model.parameters(),
                            lr=1e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs) if cosine else None
    loss_fn = nn.BCEWithLogitsLoss()
    best, wait, hist = 1e9, 0, []
    for epoch in range(epochs):
        model.train()
        for i in torch.randperm(len(Xtr)).split(256):
            opt.zero_grad()
            logits = model(Xtr[i]).squeeze(1)
            loss_fn(logits, ytr[i]).backward()
            opt.step()
        if sched:
            sched.step()
        model.eval()
        with torch.no_grad():
            ptr = model(Xtr).squeeze(1)
            pva = model(Xva).squeeze(1)
        vl = loss_fn(pva, yva).item()
        hist.append([loss_fn(ptr, ytr).item(), vl])
        if vl < best:  # early stopping: keep the best
            best, wait = vl, 0
            state = {k: v.clone()
                     for k, v in model.state_dict().items()}
        elif patience and (wait := wait + 1) >= patience:
            break
    if patience:
        model.load_state_dict(state)
    with torch.no_grad():
        auc_tr = roc_auc_score(ytr, model(Xtr).squeeze(1))
        auc_va = roc_auc_score(yva, model(Xva).squeeze(1))
    return auc_tr, auc_va, len(hist), hist


if __name__ == "__main__":
    runs = {
        "none":          dict(),
        "dropout 0.3":   dict(dropout=0.3),
        "weight decay":  dict(wd=0.1),
        "batch norm":    dict(bn=True),
        "all + early stop": dict(dropout=0.3, wd=0.1, bn=True,
                                 patience=20, cosine=True),
    }
    print(f"{'regulariser':17s} train  val   gap  epochs")
    curves = {}
    for name, kw in runs.items():
        tr, va, n, hist = train(**kw)
        curves[name] = hist
        print(f"{name:17s} {tr:.3f} {va:.3f} {tr - va:.3f} {n:5d}")
    json.dump(curves, open("results/reg_curves_torch.json", "w"))
