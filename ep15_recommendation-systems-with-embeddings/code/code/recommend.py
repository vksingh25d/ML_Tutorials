import keras
import numpy as np

from rs_common import COUNTRIES, MODELS, TEST_START, TIERS, codes, events, holdout, products

emb = np.load(MODELS / "recsys_two_tower_tf_embeddings.npz")     # handed off from two_tower_keras.py
Q, C = emb["users"], emb["items"]
sku = products.set_index("sku_id")


def show(title, skus, bought=()):
    print(title)
    for s in skus:
        print(f"  SKU {s:>4}  {sku.category[s]:<12} ${sku.price[s]:>7.2f}" + ("   <- engaged in Q4" if s in bought else ""))


def top_picks(q, exclude=(), n=5):
    scores = q @ C.T
    scores[[0, *exclude]] = -np.inf                                 # never re-show what they had
    return np.argsort(-scores)[:n]


# 1. A returning shopper: history up to 30 Sep 2024, then compare with what they really did in Q4
users, targets, seen = holdout()
cid, picks, future = next((u, p, t) for u, t in zip(users, targets)
                          if len(p := top_picks(Q[u], seen[u].indices)) and set(p) & t)
history = events[(events.customer_id == cid) & (events.event_ts < TEST_START)]
show(f"Customer {cid} - last 5 of {len(history)} interactions:", history.sku_id.tail(5))
show("Top 5 picks (two-tower, TensorFlow):", picks, bought=future)

# 2. A brand-new shopper: no id, no history - only country, loyalty tier and age band
user_tower = keras.models.load_model(MODELS / "recsys_two_tower_tf_user.keras")
new = np.array([[0, codes(["JP"], COUNTRIES)[0], codes(["gold"], TIERS)[0], 3]])   # Japan, gold, 30s
show("\nNew gold-tier shopper in Japan (cold start):", top_picks(user_tower.predict(new, verbose=0)[0]))

# 3. "Similar items": nearest neighbours in item-embedding space
anchor = int(picks[0])
show(f"\nSKUs closest to SKU {anchor}:", top_picks(C[anchor], exclude=[anchor]))
