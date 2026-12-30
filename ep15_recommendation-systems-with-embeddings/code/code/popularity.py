import numpy as np

from rs_common import N_ITEMS, evaluate, holdout, train_pairs

u, i = train_pairs()                        # everything before 1 Jul 2024
users, targets, seen = holdout()            # 20,000 shoppers, their NEW SKUs in Q4 2024
print(f"test shoppers {len(users):,} | avg new SKUs each {np.mean([len(t) for t in targets]):.1f}")

counts = np.bincount(i, minlength=N_ITEMS).astype(float)   # baseline: best-sellers for everyone
evaluate(lambda batch: np.tile(counts, (len(batch), 1)), "Popularity (best-sellers)", users, targets, seen)
rng = np.random.default_rng(42)
evaluate(lambda batch: rng.random((len(batch), N_ITEMS)), "Random", users, targets, seen)
