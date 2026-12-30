"""Stage 1 -> stage 2: take the two-tower's top-50 candidates per shopper and describe each with features."""
import numpy as np
import pandas as pd

from rs_common import (CATEGORIES, GOLD, MODELS, N_ITEMS, N_USERS, TEST_START, VAL_START, events,
                       holdout, item_features, products, top_k)

emb = np.load(MODELS / "recsys_two_tower_torch_embeddings.npz")
Q, C = emb["users"], emb["items"]
cat = item_features()[:, 1]
log_price = np.zeros(N_ITEMS)
log_price[products.sku_id] = np.log(products.price)
FEATURES = ["two_tower_score", "sku_popularity", "category_share", "category_share_90d", "price_gap"]


def category_share(h):
    m = np.zeros((N_USERS, len(CATEGORIES) + 1))
    np.add.at(m, (h.customer_id.to_numpy(), cat[h.sku_id.to_numpy()]), 1)
    return m / np.maximum(m.sum(1, keepdims=True), 1)


def build(start, end, k=50):
    users, targets, seen = holdout(start, end)
    cand = np.vstack([top_k(Q[users[b:b + 2000]] @ C.T, users[b:b + 2000], seen, k)
                      for b in range(0, len(users), 2000)])
    hist = events[events.event_ts < start]
    recent = hist[hist.event_ts >= start - pd.Timedelta(days=90)]
    pop = np.log1p(np.bincount(hist.sku_id, minlength=N_ITEMS))
    spend = hist.assign(lp=log_price[hist.sku_id]).groupby("customer_id").lp.mean()
    user_price = np.full(N_USERS, spend.mean())
    user_price[spend.index] = spend
    uu = np.repeat(users[:, None], k, 1)
    X = np.stack([(Q[users][:, None, :] * C[cand]).sum(-1), pop[cand],
                  category_share(hist)[uu, cat[cand]], category_share(recent)[uu, cat[cand]],
                  np.abs(log_price[cand] - user_price[uu])], -1).astype("float32")
    y = np.array([[c in t for c in row] for row, t in zip(cand, targets)], dtype="float32")
    return dict(users=users, cand=cand, X=X, y=y, targets=np.array(targets, dtype=object))


if __name__ == "__main__":
    for name, (start, end) in {"train": (VAL_START, TEST_START), "test": (TEST_START, None)}.items():
        d = build(start, end)
        np.savez(GOLD / f"rank_{name}.npz", **d)
        found = np.mean([d["y"][r].sum() / len(t) for r, t in enumerate(d["targets"])])
        print(f"{name}: {d['X'].shape[0]:,} shoppers x {d['X'].shape[1]} candidates x {d['X'].shape[2]} features"
              f" | positives {d['y'].mean():.2%} | Recall@50 of retrieval {found:.3f}")
    print("features:", ", ".join(FEATURES))
