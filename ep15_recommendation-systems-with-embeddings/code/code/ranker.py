import keras
import numpy as np
import torch

from metrics import recall_ndcg
from rs_common import GOLD, MODELS

train, test = (np.load(GOLD / f"rank_{s}.npz", allow_pickle=True) for s in ("train", "test"))
mu, sd = train["X"].reshape(-1, 5).mean(0), train["X"].reshape(-1, 5).std(0)
X, y = (train["X"].reshape(-1, 5) - mu) / sd, train["y"].reshape(-1)       # one row per (shopper, SKU)
X_test = (test["X"] - mu) / sd


def report(name, scores):
    order = np.argsort(-scores, axis=1)
    recs = np.take_along_axis(test["cand"], order, 1)                      # re-order the 50 candidates
    r, n = recall_ndcg(recs, test["targets"], k=10)
    print(f"{name:<28} Recall@10 {r:.3f}   NDCG@10 {n:.3f}")


report("Retrieval only (top-10)", -np.arange(50)[None, :].repeat(len(X_test), 0).astype(float))

# PyTorch ranker: 5 features -> probability this shopper engages with this SKU
torch.manual_seed(42)
ranker = torch.nn.Sequential(torch.nn.Linear(5, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
opt = torch.optim.Adam(ranker.parameters(), lr=0.003)
Xt, yt = torch.as_tensor(X), torch.as_tensor(y)
for epoch in range(3):
    for b in torch.randperm(len(Xt)).split(1024):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(ranker(Xt[b]).squeeze(-1), yt[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    report("+ Ranker (PyTorch)", ranker(torch.as_tensor(X_test)).squeeze(-1).numpy())
torch.save(ranker.state_dict(), MODELS / "recsys_ranker_torch.pt")

# TensorFlow / Keras ranker: same network, same data
keras.utils.set_random_seed(42)
k_ranker = keras.Sequential([keras.Input((5,)), keras.layers.Dense(32, activation="relu"), keras.layers.Dense(1)])
k_ranker.compile(optimizer=keras.optimizers.Adam(0.003), loss=keras.losses.BinaryCrossentropy(from_logits=True))
k_ranker.fit(X, y, batch_size=1024, epochs=3, verbose=0)
report("+ Ranker (TensorFlow)", k_ranker.predict(X_test.reshape(-1, 5), batch_size=8192, verbose=0)
       .reshape(X_test.shape[:2]))
k_ranker.save(MODELS / "recsys_ranker_tf.keras")
np.savez(MODELS / "recsys_ranker_scaler.npz", mean=mu, std=sd)
