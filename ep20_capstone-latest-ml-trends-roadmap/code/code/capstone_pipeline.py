import rp_pipeline as rp

# Episode 3: Bronze, raw data exactly as it arrived
b = rp.bronze(lines=2_000_000)
print(f"Bronze  transactions {len(b['transactions']):>9,}  customers {len(b['customers']):>7,}")

# Episode 4: Silver, cleansed, deduplicated, USD, UTC
s = rp.silver(b)
print(f"Silver  transactions {len(s['transactions']):>9,}  customers {len(s['customers']):>7,}")

# Episode 5: Gold, one row of features per customer + label
g = rp.gold(s)
print(f"Gold    customer_features {g.shape[0]:,} rows x {g.shape[1]} cols")
print(f"        churn rate {g.churned_next_90d.mean():.1%}")

# Episodes 7 and 8: the same churn network in both frameworks
print(f"PyTorch MLP   test ROC-AUC {rp.train_torch(g):.3f}")
print(f"Keras MLP     test ROC-AUC {rp.train_keras(g):.3f}")
