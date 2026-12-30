"""Shared PyTorch helpers for the churn MLP (used by tuning, SHAP and IG)."""
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score


def make_mlp(n_in, width=64, depth=2, dropout=0.0, bn=False):
    layers, d = [], n_in
    for _ in range(depth):
        layers.append(nn.Linear(d, width))
        if bn:
            layers.append(nn.BatchNorm1d(width))
        layers += [nn.ReLU(), nn.Dropout(dropout)]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, 1))


def fit(cfg, Xtr, ytr, Xva, yva, epochs=10, batch=512,
        patience=3, trial=None):
    """Train with AdamW + cosine LR + early stopping; return (model, best val AUC)."""
    torch.manual_seed(42)
    Xtr, ytr, Xva = map(torch.as_tensor, (Xtr, ytr, Xva))
    model = make_mlp(Xtr.shape[1], cfg["width"], cfg["depth"],
                     cfg["dropout"], cfg.get("bn", False))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    best, wait, state = 0.0, 0, None
    for epoch in range(epochs):
        model.train()
        for i in torch.randperm(len(Xtr)).split(batch):
            opt.zero_grad()
            loss_fn(model(Xtr[i]).squeeze(1), ytr[i]).backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            auc = roc_auc_score(yva, model(Xva).squeeze(1))
        if trial is not None:  # Optuna pruning: stop hopeless trials early
            import optuna
            trial.report(auc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if auc > best:
            best, wait = auc, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        elif (wait := wait + 1) >= patience:
            break
    model.load_state_dict(state)
    model.eval()
    return model, best


def predict_proba(model, X):
    with torch.no_grad():
        X = torch.as_tensor(X, dtype=torch.float32)
        return torch.sigmoid(model(X).squeeze(1)).numpy()
