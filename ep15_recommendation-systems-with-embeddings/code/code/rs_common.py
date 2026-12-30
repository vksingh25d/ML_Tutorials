"""Shared plumbing for Episode 15: load the gold interactions, build ID/feature tables, score offline."""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from metrics import recall_ndcg  # noqa: F401  (re-exported)

GOLD = Path(__file__).parent / "data" / "gold"
MODELS = Path(__file__).parent / "models"
VAL_START, TEST_START = pd.Timestamp("2024-07-01"), pd.Timestamp("2024-10-01")

events = pd.read_parquet(GOLD / "customer_sku_interactions.parquet")
customers = pd.read_parquet(GOLD / "customers.parquet").sort_values("customer_id")
products = pd.read_parquet(GOLD / "products.parquet").sort_values("sku_id")
N_USERS, N_ITEMS = int(customers.customer_id.max()) + 1, int(products.sku_id.max()) + 1  # id 0 = "unknown"


def codes(values, vocab):
    return np.searchsorted(vocab, values) + 1  # 0 is kept for "unknown"


COUNTRIES, TIERS = np.sort(customers.country.unique()), np.array(["gold", "none", "silver"])
CATEGORIES = np.sort(products.category.unique())
PRICE_EDGES = np.quantile(products.price, np.linspace(0, 1, 11)[1:-1])


def user_features():
    """[N_USERS, 4] = customer id, country, loyalty tier, age band; row 0 = brand-new shopper."""
    f = np.zeros((N_USERS, 4), dtype=np.int64)
    c = customers
    f[c.customer_id, 0] = c.customer_id
    f[c.customer_id, 1] = codes(c.country, COUNTRIES)
    f[c.customer_id, 2] = codes(c.loyalty_tier, TIERS)
    f[c.customer_id, 3] = np.nan_to_num((c.age.to_numpy() - 10) // 10, nan=-1).clip(-1, 7) + 1
    return f


def item_features():
    """[N_ITEMS, 3] = sku id, category, price decile."""
    f = np.zeros((N_ITEMS, 3), dtype=np.int64)
    p = products
    f[p.sku_id, 0] = p.sku_id
    f[p.sku_id, 1] = codes(p.category, CATEGORIES)
    f[p.sku_id, 2] = np.searchsorted(PRICE_EDGES, p.price) + 1
    return f


def train_pairs(until=VAL_START):
    """One row per event before `until`, repeated by strength: a purchase counts 5x a view."""
    e = events[events.event_ts < until]
    u, i = e.customer_id.to_numpy(), e.sku_id.to_numpy()
    reps = e.strength.to_numpy()
    return np.repeat(u, reps), np.repeat(i, reps)


def seen_matrix(until):
    e = events[events.event_ts < until][["customer_id", "sku_id"]].drop_duplicates()
    return sp.csr_matrix((np.ones(len(e)), (e.customer_id, e.sku_id)), shape=(N_USERS, N_ITEMS))


def holdout(start=TEST_START, end=None, n=20_000, seed=42):
    """Shoppers active in [start, end) and the SKUs they touched for the FIRST time in that window."""
    seen = seen_matrix(start)
    e = events[(events.event_ts >= start) & ((events.event_ts < end) if end is not None else True)]
    e = e[["customer_id", "sku_id"]].drop_duplicates()
    e = e[np.asarray(seen[e.customer_id, e.sku_id]).ravel() == 0]
    users = np.sort(np.random.default_rng(seed).choice(e.customer_id.unique(), n, replace=False))
    targets = e[e.customer_id.isin(users)].groupby("customer_id").sku_id.apply(set)
    return users, [targets[u] for u in users], seen


def top_k(scores, users, seen, k):
    scores = scores.copy()
    scores[:, 0] = -np.inf
    s = seen[users]
    scores[np.repeat(np.arange(len(users)), np.diff(s.indptr)), s.indices] = -np.inf  # never re-recommend history
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.take_along_axis(scores, top, 1).argsort(1)[:, ::-1]
    return np.take_along_axis(top, order, 1)


def evaluate(score_fn, name, users, targets, seen, k=10, batch=2_000):
    recs = np.vstack([top_k(score_fn(users[b:b + batch]), users[b:b + batch], seen, k)
                      for b in range(0, len(users), batch)])
    r, n = recall_ndcg(recs, targets, k)
    print(f"{name:<28} Recall@{k} {r:.3f}   NDCG@{k} {n:.3f}")
    return r, n
