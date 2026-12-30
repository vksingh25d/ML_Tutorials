import json
import optuna
import torch
from sklearn.metrics import roc_auc_score
from churn_data import load_splits
from train_torch import fit, predict_proba

(Xtr, ytr), (Xva, yva), (Xte, yte) = load_splits()


def objective(t):
    cfg = dict(
        width=t.suggest_categorical("width", [64, 128, 256]),
        depth=t.suggest_int("depth", 1, 3),
        dropout=t.suggest_float("dropout", 0.0, 0.5),
        bn=t.suggest_categorical("bn", [False, True]),
        lr=t.suggest_float("lr", 1e-4, 1e-2, log=True),
        weight_decay=t.suggest_float(
            "weight_decay", 1e-5, 1e-1, log=True),
    )
    _, auc = fit(cfg, Xtr, ytr, Xva, yva, epochs=8, trial=t)
    return auc


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
    pruner=optuna.pruners.MedianPruner(n_warmup_steps=2))
study.optimize(objective, n_trials=30)

pruned = sum(t.state.name == "PRUNED" for t in study.trials)
print(f"trials: {len(study.trials)}   pruned early: {pruned}")
print(f"best val AUC: {study.best_value:.4f}")
for k, v in study.best_params.items():
    print(f"  {k:13s} {v:.4g}" if isinstance(v, float)
          else f"  {k:13s} {v}")

model, _ = fit(study.best_params, Xtr, ytr, Xva, yva, epochs=20)
torch.save(model, "models/churn_mlp_torch.pt")
auc = roc_auc_score(yte, predict_proba(model, Xte))
print(f"tuned PyTorch test AUC: {auc:.4f}")
json.dump([[t.number, t.state.name, t.value or 0.0]
           for t in study.trials],
          open("results/optuna_trials.json", "w"))
