import torch
import torch.nn.functional as F

from rs_common import N_ITEMS, N_USERS, evaluate, holdout, train_pairs

torch.manual_seed(42)


class MatrixFactorization(torch.nn.Module):
    def __init__(self, n_users, n_items, dim=32):
        super().__init__()
        self.user = torch.nn.Embedding(n_users, dim)   # one learned vector per shopper
        self.item = torch.nn.Embedding(n_items, dim)   # one learned vector per SKU
        torch.nn.init.normal_(self.user.weight, std=0.1)
        torch.nn.init.normal_(self.item.weight, std=0.1)

    def forward(self, u, i):
        return (self.user(u) * self.item(i)).sum(-1)    # dot product = affinity score


u, i = map(torch.as_tensor, train_pairs())
model = MatrixFactorization(N_USERS, N_ITEMS)
opt = torch.optim.Adam(model.parameters(), lr=0.005)

for epoch in range(4):
    for b in torch.randperm(len(u)).split(4096):
        neg = torch.randint(1, N_ITEMS, (len(b),))                  # a random SKU they did not pick
        gap = model(u[b], i[b]) - model(u[b], neg)
        loss = -F.logsigmoid(gap).mean()                            # BPR: picked > random
        loss = loss + 1e-5 * (model.user(u[b]).pow(2).sum() + model.item(i[b]).pow(2).sum()) / len(b)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"epoch {epoch + 1}  BPR loss {loss.item():.3f}")

U, V = model.user.weight.detach().numpy(), model.item.weight.detach().numpy()
evaluate(lambda batch: U[batch] @ V.T, "Matrix factorisation (PT)", *holdout())
