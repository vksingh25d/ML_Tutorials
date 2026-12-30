"""Product clickstream simulator: who viewed, carted and bought which SKU, and when. Seed 42.

Each shopper has category tastes (partly from their country), a price comfort zone and a
personal style; 40% of shoppers pick up a new interest part-way through. Popular SKUs get
more traffic. That hidden structure is what the recommenders have to rediscover.
"""
import numpy as np
import pandas as pd

START, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2025-01-01")


def simulate_product_events(customers, products, mean_events=24, seed=42):
    rng = np.random.default_rng(seed)
    cust = customers.sort_values("customer_id").reset_index(drop=True)
    cats = np.sort(products.category.unique())
    item_cat = products.category.map({c: k for k, c in enumerate(cats)}).to_numpy()
    item_logp = np.log(products.price.to_numpy())
    n_u, n_i, n_c = len(cust), len(products), len(cats)

    countries = np.sort(cust.country.unique())
    country_bias = rng.dirichlet(np.full(n_c, 2.0), len(countries))
    country_of = cust.country.map({c: k for k, c in enumerate(countries)}).to_numpy()
    taste = 0.7 * rng.dirichlet(np.full(n_c, 0.4), n_u) + 0.3 * country_bias[country_of]
    new_cat = rng.integers(0, n_c, n_u)
    drifted = 0.4 * taste + 0.6 * np.eye(n_c)[new_cat]
    shifts = rng.random(n_u) < 0.4

    tier = cust.loyalty_tier.map({"none": 0, "silver": 1, "gold": 2}).to_numpy()
    price_pref = 3.0 + 0.4 * tier + rng.normal(0, 0.4, n_u)
    popularity = rng.normal(0, 1.0, n_i)
    user_style, item_style = rng.normal(0, 1, (n_u, 6)), rng.normal(0, 0.6, (n_i, 6))

    first = np.maximum(cust.signup_date.to_numpy(), START.to_datetime64()).astype("datetime64[s]").astype(np.int64)
    last = END.to_datetime64().astype("datetime64[s]").astype(np.int64)
    shift_at = first + rng.random(n_u) * (last - first) * 0.9
    n_events = 1 + rng.poisson(rng.gamma(2.0, mean_events / 2 * (1 + 0.3 * tier)))

    frames = []
    for lo in range(0, n_u, 2000):
        hi = min(lo + 2000, n_u)
        base = 0.8 * popularity - 0.5 * (item_logp - price_pref[lo:hi, None]) ** 2 \
            + 0.35 * user_style[lo:hi] @ item_style.T
        users = np.repeat(np.arange(lo, hi), n_events[lo:hi])
        ts = first[users] + rng.random(len(users)) * (last - first[users])
        after = shifts[users] & (ts >= shift_at[users])
        sku = np.empty(len(users), dtype=np.int64)
        for phase, t in ((False, taste), (True, drifted)):
            score = base + 2.0 * np.log(t[lo:hi][:, item_cat])
            p = np.exp(score - score.max(1, keepdims=True))
            cdf = np.cumsum(p / p.sum(1, keepdims=True), 1)
            cdf[:, -1] = 1.0
            rows = users[after == phase] - lo
            flat = (cdf + np.arange(hi - lo)[:, None]).ravel()
            sku[after == phase] = np.searchsorted(flat, rows + rng.random(len(rows))) - rows * n_i
        frames.append(pd.DataFrame({"customer_id": cust.customer_id.to_numpy()[users],
                                    "sku_id": products.sku_id.to_numpy()[np.minimum(sku, n_i - 1)],
                                    "event": rng.choice(["view", "add_to_cart", "purchase"], len(users), p=[0.7, 0.2, 0.1]),
                                    "event_ts": pd.to_datetime(ts.astype(np.int64), unit="s")}))
    return pd.concat(frames, ignore_index=True).sort_values("event_ts", ignore_index=True)
