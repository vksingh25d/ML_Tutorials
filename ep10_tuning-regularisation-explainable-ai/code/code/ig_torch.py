import torch
from churn_data import FEATURES, load_splits

_, _, (Xte, yte) = load_splits()
model = torch.load("models/churn_mlp_torch.pt",
                   weights_only=False).eval()
f = lambda X: torch.sigmoid(model(X)).squeeze(-1)


def integrated_gradients(x, baseline, steps=64):
    alphas = ((torch.arange(steps) + 0.5) / steps)[:, None]
    path = baseline + alphas * (x - baseline)
    path.requires_grad_(True)
    grads, = torch.autograd.grad(f(path).sum(), path)
    return (x - baseline) * grads.mean(0)


x = torch.tensor(Xte[9886])  # high risk, and did churn
base = torch.zeros_like(x)          # the average customer
attr = integrated_gradients(x, base)

with torch.no_grad():
    p, p0 = f(x[None]).item(), f(base[None]).item()
print(f"churn risk {p:.1%}  (average customer {p0:.1%})")
for name, z, a in sorted(zip(FEATURES, x, attr),
                         key=lambda t: -abs(t[2])):
    print(f"{name:17s} z={z:+.2f}  IG={a:+.3f}")
print(f"sum of IG {attr.sum():+.3f} = gap {p - p0:+.3f}")
