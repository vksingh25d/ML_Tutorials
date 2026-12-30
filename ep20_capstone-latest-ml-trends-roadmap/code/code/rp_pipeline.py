"""RetailPulse pipeline helpers: replays Episodes 3-8 on the laptop sample (same contracts, seed 42)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[3]))  # template root
from retailpulse.data_gen import generate  # noqa: E402

SEED = 42
FX_TO_USD = {"USD": 1.0, "GBP": 1.27, "EUR": 1.08, "INR": 0.012}
FEATURES = ["recency_days", "frequency_90d", "monetary_90d", "avg_basket", "return_rate",
            "sessions_30d", "tenure_days", "review_sentiment"]
LABEL = "churned_next_90d"
DATA = Path("data")
MODELS = Path("models")


def bronze(lines=2_000_000):
    out = DATA / "bronze"
    if not (out / "transactions.parquet").exists():
        generate(out, lines=lines, seed=SEED)
    return {"customers": pd.read_parquet(out / "customers.parquet"),
            "products": pd.read_parquet(out / "products.parquet"),
            "transactions": pd.read_parquet(out / "transactions.parquet"),
            "reviews": pd.read_json(out / "reviews.json", lines=True),
            "clickstream": pd.read_json(out / "clickstream.json", lines=True)}


def silver(b):
    cust = b["customers"].drop_duplicates("customer_id").copy()
    cust["age"] = cust["age"].fillna(cust["age"].median())
    tx = b["transactions"].drop_duplicates().copy()
    price = b["products"].set_index("sku_id")["price"]
    tx["unit_price"] = tx["unit_price"].fillna(tx["sku_id"].map(price))
    tx["is_return"] = tx["quantity"] < 0
    tx["quantity"] = tx["quantity"].abs()
    tx["amount_usd"] = tx["quantity"] * tx["unit_price"] * tx["currency"].map(FX_TO_USD)
    tx["currency"] = "USD"
    tx["event_ts"] = pd.to_datetime(tx["event_ts"]).dt.tz_localize("UTC")
    clk = b["clickstream"].drop_duplicates().copy()
    clk["event_ts"] = pd.to_datetime(clk["ts"], unit="s", utc=True)
    s = {"customers": cust, "transactions": tx, "reviews": b["reviews"].drop_duplicates("review_id"), "clickstream": clk}
    out = DATA / "silver"
    out.mkdir(parents=True, exist_ok=True)
    for k, v in s.items():
        v.to_parquet(out / f"{k}.parquet", index=False)
    return s


def gold(s):
    tx, cust = s["transactions"], s["customers"].set_index("customer_id")
    cutoff = tx["event_ts"].max() - pd.Timedelta(days=90)
    hist, fut = tx[tx.event_ts < cutoff], tx[tx.event_ts >= cutoff]
    last90 = hist[hist.event_ts >= cutoff - pd.Timedelta(days=90)]
    g = hist.groupby("customer_id")
    f = pd.DataFrame({"recency_days": (cutoff - g.event_ts.max()).dt.days,
                      "avg_basket": g.amount_usd.sum() / g.order_id.nunique(),
                      "return_rate": g.is_return.mean()})
    f["frequency_90d"] = last90.groupby("customer_id").order_id.nunique()
    f["monetary_90d"] = last90.groupby("customer_id").amount_usd.sum()
    clk = s["clickstream"]
    clk_end = min(cutoff, clk.event_ts.max())
    f["sessions_30d"] = clk[clk.event_ts >= clk_end - pd.Timedelta(days=30)].groupby("customer_id").session_id.nunique()
    f["tenure_days"] = (cutoff.tz_localize(None) - cust["signup_date"].reindex(f.index)).dt.days
    f["review_sentiment"] = ((s["reviews"].rating - 3) / 2).groupby(s["reviews"].customer_id).mean()
    f = f.fillna(0.0)
    f[LABEL] = (~f.index.isin(fut.customer_id.unique())).astype(int)
    f = f.reset_index()[["customer_id"] + FEATURES + [LABEL]]
    (DATA / "gold").mkdir(parents=True, exist_ok=True)
    f.to_parquet(DATA / "gold" / "customer_features.parquet", index=False)
    return f


def split_index(n_rows, test=0.2, train=False):
    idx = np.random.default_rng(SEED).permutation(n_rows)
    n = int(n_rows * test)
    return idx[n:] if train else idx[:n]


def split(f, test=0.2):
    tr, te = f.iloc[split_index(len(f), test, train=True)], f.iloc[split_index(len(f), test)]
    mu, sd = tr[FEATURES].mean(), tr[FEATURES].std() + 1e-9
    xs = lambda d: ((d[FEATURES] - mu) / sd).to_numpy("float32")  # noqa: E731
    return xs(tr), tr[LABEL].to_numpy("float32"), xs(te), te[LABEL].to_numpy("float32")


def load_gold():
    return pd.read_parquet(DATA / "gold" / "customer_features.parquet")


def churn_mlp_torch(n_in=len(FEATURES)):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))


def train_torch(f, epochs=8):
    import torch
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(SEED)
    xtr, ytr, xte, yte = split(f)
    model = churn_mlp_torch()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    X, Y = torch.tensor(xtr), torch.tensor(ytr)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 1024):
            b = perm[i:i + 1024]
            opt.zero_grad()
            loss_fn(model(X[b]).squeeze(1), Y[b]).backward()
            opt.step()
    MODELS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS / "churn_mlp_torch.pt")
    with torch.no_grad():
        return roc_auc_score(yte, model(torch.tensor(xte)).squeeze(1).numpy())


def churn_mlp_keras(n_in=len(FEATURES)):
    import keras
    return keras.Sequential([keras.Input((n_in,)), keras.layers.Dense(64, activation="relu"),
                             keras.layers.Dense(32, activation="relu"), keras.layers.Dense(1, activation="sigmoid")])


def train_keras(f, epochs=8):
    import keras
    from sklearn.metrics import roc_auc_score
    keras.utils.set_random_seed(SEED)
    xtr, ytr, xte, yte = split(f)
    model = churn_mlp_keras()
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    model.fit(xtr, ytr, batch_size=1024, epochs=epochs, verbose=0)
    MODELS.mkdir(exist_ok=True)
    model.save(MODELS / "churn_mlp_keras.keras")
    return roc_auc_score(yte, model.predict(xte, verbose=0).ravel())
