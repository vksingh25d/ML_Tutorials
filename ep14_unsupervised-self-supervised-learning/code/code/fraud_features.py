import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
tx = pd.read_parquet("data/silver/transactions.parquet")
tx["pattern"] = "normal"
# No fraud labels exist, so we plant 1,000 known-bad lines to measure recall
KINDS = ["resale", "price_cut", "card_test", "takeover"]
idx = tx.sample(1000, random_state=42).index
tx.loc[idx, "pattern"] = np.repeat(KINDS, 250)
b, p, c, a = (tx.pattern == k for k in KINDS)
tx.loc[b, "quantity"] *= rng.integers(15, 40, 250)  # bulk resale volumes
tx.loc[p, "unit_price"] *= rng.uniform(0.03, 0.1, 250)  # price override
tx.loc[c, "customer_id"] = np.repeat(rng.integers(1, 100_000, 25), 10)
tx.loc[c, "event_ts"] = pd.Timestamp("2024-03-09 03:00")  # 10 in 1 hour
tx.loc[a, "unit_price"] *= rng.uniform(8, 15, 250)  # far above habit

cat = pd.read_parquet("data/silver/products.parquet").set_index("sku_id")
tx["amount"] = tx.quantity * tx.unit_price
list_price = cat.price.loc[tx.sku_id].to_numpy()
hour = tx.event_ts.dt.floor("h")
per_hour = tx.groupby(["customer_id", hour]).line_id.transform("size")
f = pd.DataFrame({
    "f_log_amount": np.sign(tx.amount) * np.log1p(tx.amount.abs()),
    "f_quantity": tx.quantity,
    "f_price_vs_catalog": np.log(tx.unit_price / list_price),
    "f_lines_same_hour": per_hour,
})
lam = f.f_log_amount.groupby(tx.customer_id)
f["f_amount_vs_habit"] = (f.f_log_amount - lam.transform("median"))
X = StandardScaler().fit_transform(f)
out = pd.DataFrame(X, columns=f.columns).astype("float32")
keep = ["line_id", "customer_id", "pattern"]
out[keep] = tx[keep]
out.to_parquet("data/gold/fraud_features.parquet", index=False)
print(f"Lines: {len(out):,}  planted: {(out.pattern != 'normal').sum():,}")
print(f"Features per line: {f.shape[1]}  (scaled to mean 0, std 1)")
print(f.groupby(tx.pattern).mean().T[["normal"] + KINDS].round(1).to_string())
