import time

import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from results import report


def run_epoch(model, loader, opt=None):
    model.train(opt is not None)       # train mode only to learn
    out, total = [[], [], [], []], 0.0
    with torch.set_grad_enabled(opt is not None):
        for x, y_cat, y_def in loader:
            cat, dfc = model(x)           # two heads: category + defect
            loss = F.cross_entropy(cat, y_cat)           # which product?
            loss += F.binary_cross_entropy_with_logits(  # damaged?
                dfc, y_def.float())
            if opt:
                opt.zero_grad()
                loss.backward()           # autograd: gradients
                opt.step()                # nudge every weight
            total += loss.item() * len(x)
            preds = (y_cat, cat.argmax(1), y_def, dfc.sigmoid())
            for lst, v in zip(out, preds):
                lst.append(v.detach())
    arrays = (torch.cat(v).numpy() for v in out)
    return total / len(loader.dataset), *arrays


def fit(model, opt, train, val, epochs, start=1):
    t0 = time.time()
    for ep in range(start, start + epochs):
        tr_loss = run_epoch(model, train, opt)[0]
        va_loss, yc, pc, yd, pd = run_epoch(model, val)
        acc, auc = (yc == pc).mean(), roc_auc_score(yd, pd)
        print(f"epoch {ep:2d}  loss {tr_loss:.3f}/{va_loss:.3f}  "
              f"val cat {acc:.1%}  defect AUC {auc:.3f}", flush=True)
    return time.time() - t0


def test_report(model, test, name, seconds):
    _, yc, pc, yd, pd = run_epoch(model, test)
    params = sum(p.numel() for p in model.parameters())
    return report(name, "PyTorch", yc, pc, yd, pd, params, seconds)
