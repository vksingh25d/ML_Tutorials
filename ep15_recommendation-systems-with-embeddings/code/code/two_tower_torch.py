import numpy as np
import torch
import torch.nn.functional as F

from rs_common import MODELS, N_ITEMS, evaluate, holdout, item_features, train_pairs, user_features

torch.manual_seed(42)


class Tower(torch.nn.Module):
    """Embeds each feature, concatenates, squeezes through an MLP to one 32-d unit vector."""
    def __init__(self, vocab_sizes, dim=32):
        super().__init__()
        self.embs = torch.nn.ModuleList(torch.nn.Embedding(n, 16) for n in vocab_sizes)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(16 * len(vocab_sizes), 64),
                                       torch.nn.ReLU(), torch.nn.Linear(64, dim))

    def forward(self, x):
        h = torch.cat([emb(x[:, k]) for k, emb in enumerate(self.embs)], dim=-1)
        return F.normalize(self.mlp(h), dim=-1)


UF, IF = torch.as_tensor(user_features()), torch.as_tensor(item_features())
user_tower = Tower([int(c) + 1 for c in UF.max(0).values])   # id, country, tier, age band
item_tower = Tower([int(c) + 1 for c in IF.max(0).values])   # sku, category, price decile

u, i = map(torch.as_tensor, train_pairs())
log_q = torch.log(torch.bincount(i, minlength=N_ITEMS).float() / len(i) + 1e-9)  # how often a SKU shows up
params = list(user_tower.parameters()) + list(item_tower.parameters())
opt = torch.optim.Adam(params, lr=0.003)

for epoch in range(4):
    for b in torch.randperm(len(u)).split(2048):
        x_user = UF[u[b]].clone()
        x_user[torch.rand(len(b)) < 0.1, 0] = 0           # hide the id 10% of the time: learn new shoppers
        q, c = user_tower(x_user), item_tower(IF[i[b]])
        logits = q @ c.T / 0.05 - log_q[i[b]]              # every other SKU in the batch is a negative
        loss = F.cross_entropy(logits, torch.arange(len(b)))
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"epoch {epoch + 1}  in-batch softmax loss {loss.item():.3f}")

with torch.no_grad():
    user_tower.eval(), item_tower.eval()
    Q, C = user_tower(UF).numpy(), item_tower(IF).numpy()
evaluate(lambda batch: Q[batch] @ C.T, "Two-tower (PyTorch)", *holdout())

MODELS.mkdir(exist_ok=True)
torch.save({"user_tower": user_tower.state_dict(), "item_tower": item_tower.state_dict()},
           MODELS / "recsys_two_tower_torch.pt")
np.savez(MODELS / "recsys_two_tower_torch_embeddings.npz", users=Q, items=C)
print("saved models/recsys_two_tower_torch.pt + embeddings", Q.shape, C.shape)
