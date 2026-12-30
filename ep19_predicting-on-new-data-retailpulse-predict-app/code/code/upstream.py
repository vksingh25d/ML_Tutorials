"""Rebuild what episodes 2-18 hand to us, from the shared contracts (seed 42)."""
import json
import sys
from pathlib import Path

import keras
import tensorflow as tf
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.append("../../..")
from retailpulse.data_gen import generate
from lifecycle import add_lifecycles
from pipeline import (FEATURES, add_churn_label, gold_customer_features,
                      silver_clicks, silver_customers, silver_transactions)
from models_def import ChurnMLP, DefectCNN, SentimentBag, encode, tokens
from product_images import draw_product

torch.manual_seed(42)
keras.utils.set_random_seed(42)
D, M = Path("data"), Path("models")
for p in (D / "silver", D / "gold/images", M):
    p.mkdir(parents=True, exist_ok=True)
AS_OF = "2024-06-30"
bce = torch.nn.BCEWithLogitsLoss()


def fit_torch(model, batches, epochs, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for args, y in batches():
            opt.zero_grad()
            loss = bce(model(*args), y)
            loss.backward()
            opt.step()
    return model.eval()


# ---------- Bronze -> Silver (episodes 2-4) ----------
bronze = add_lifecycles(generate("data/bronze"))   # shared churn behaviour
products = pd.read_parquet(bronze / "products.parquet")
tx = silver_transactions(pd.read_parquet(bronze / "transactions.parquet"), products)
cust = silver_customers(pd.read_parquet(bronze / "customers.parquet"))
clicks = silver_clicks(pd.read_json(bronze / "clickstream.json", lines=True))
reviews = pd.read_json(bronze / "reviews.json", lines=True)
for name, df in [("transactions", tx), ("customers", cust), ("clickstream", clicks),
                 ("products", products), ("reviews", reviews)]:
    df.to_parquet(D / f"silver/{name}.parquet", index=False)
print(f"silver.transactions   {len(tx):>10,} rows")

# ---------- Review sentiment (episode 12) ----------
reviews["label"] = (reviews.rating >= 4).astype(int)
reviews[["review_id", "text", "rating", "label"]].to_parquet(D / "gold/review_text.parquet", index=False)
vocab = {"<pad>": 0}
for t in reviews.text.unique():
    for w in tokens(t):
        vocab.setdefault(w, len(vocab))
tr, te = train_test_split(reviews, test_size=0.2, random_state=42)


def text_batches(df=tr, bs=1024):
    for i in range(0, len(df), bs):
        chunk = df.iloc[i:i + bs]
        yield encode(chunk.text, vocab), torch.tensor(chunk.label.values, dtype=torch.float32)


sent_t = fit_torch(SentimentBag(len(vocab)), text_batches, epochs=3, lr=0.05)
with torch.no_grad():
    acc_st = ((sent_t(*encode(te.text, vocab)) > 0).int().numpy() == te.label.values).mean()
torch.save({"state_dict": sent_t.state_dict(), "vocab": vocab}, M / "review_sentiment_torch.pt")

vec = keras.layers.TextVectorization(vocabulary=list(vocab)[1:])   # same words as torch
sent_k = keras.Sequential([keras.Input(shape=(1,), dtype="string"), vec,
                           keras.layers.Embedding(vec.vocabulary_size(), 16, mask_zero=True),
                           keras.layers.GlobalAveragePooling1D(), keras.layers.Dense(1, activation="sigmoid")])
sent_k.compile("adam", "binary_crossentropy", metrics=["accuracy"])
sent_k.fit(tf.constant(tr.text.tolist())[:, None], tr.label.values, epochs=3, batch_size=256, verbose=0)
acc_sk = sent_k.evaluate(tf.constant(te.text.tolist())[:, None], te.label.values, verbose=0)[1]
sent_k.save(M / "review_sentiment_keras.keras")
print(f"review_sentiment acc   torch {acc_st:.3f} | keras {acc_sk:.3f}")

with torch.no_grad():
    scores = torch.sigmoid(sent_t(*encode(reviews.text, vocab))).numpy()
review_scores = pd.DataFrame({"customer_id": reviews.customer_id, "score": scores})
review_scores.to_parquet(D / "gold/review_scores.parquet", index=False)

# ---------- Gold customer features + churn models (episodes 5-7) ----------
gold = add_churn_label(gold_customer_features(tx, cust, clicks, review_scores, AS_OF), tx, AS_OF)
gold.to_parquet(D / "gold/customer_features.parquet", index=False)
print(f"gold.customer_features {len(gold):>9,} rows  churn {gold.churned_next_90d.mean():.1%}")
X = gold[FEATURES].to_numpy("float32")
y = gold.churned_next_90d.to_numpy("float32")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
mean, std = Xtr.mean(0), Xtr.std(0) + 1e-6


def tab_batches(bs=512):
    idx = np.random.default_rng(42).permutation(len(Xtr))
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        yield (torch.tensor((Xtr[b] - mean) / std),), torch.tensor(ytr[b])


churn_t = fit_torch(ChurnMLP(len(FEATURES)), tab_batches, epochs=10, lr=1e-3)
with torch.no_grad():
    auc_t = roc_auc_score(yte, churn_t(torch.tensor((Xte - mean) / std)).numpy())
torch.save({"state_dict": churn_t.state_dict(), "mean": mean, "std": std, "features": FEATURES},
           M / "churn_mlp_torch.pt")

norm = keras.layers.Normalization()
norm.adapt(Xtr)
churn_k = keras.Sequential([keras.Input(shape=(len(FEATURES),)), norm,
                            keras.layers.Dense(64, activation="relu"), keras.layers.Dropout(0.2),
                            keras.layers.Dense(32, activation="relu"), keras.layers.Dense(1, activation="sigmoid")])
churn_k.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy")
churn_k.fit(Xtr, ytr, epochs=10, batch_size=512, verbose=0)
auc_k = roc_auc_score(yte, churn_k.predict(Xte, verbose=0).ravel())
churn_k.save(M / "churn_mlp_keras.keras")
print(f"churn_mlp AUC          torch {auc_t:.3f} | keras {auc_k:.3f}")

# ---------- Product images + defect vision models (episode 13) ----------
rng = np.random.default_rng(42)
imgs = products[products.sku_id <= 4000].copy()
imgs["defect_flag"] = (rng.random(len(imgs)) < 0.5).astype(int)
imgs["image_path"] = [f"data/gold/images/sku_{s}.png" for s in imgs.sku_id]
arr = []
for r in imgs.itertuples():
    im = draw_product(rng, r.category, r.defect_flag)
    im.save(r.image_path)
    arr.append(np.asarray(im, dtype="float32") / 255)
imgs[["sku_id", "image_path", "category", "defect_flag"]].to_parquet(D / "gold/product_images.parquet", index=False)
Xi, yi = np.stack(arr), imgs.defect_flag.to_numpy("float32")
Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(Xi, yi, test_size=0.2, random_state=42, stratify=yi)


def img_batches(bs=64):
    idx = np.random.default_rng(42).permutation(len(Xi_tr))
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        yield (torch.tensor(Xi_tr[b]).permute(0, 3, 1, 2),), torch.tensor(yi_tr[b])


vis_t = fit_torch(DefectCNN(), img_batches, epochs=12, lr=2e-3)
with torch.no_grad():
    acc_vt = ((vis_t(torch.tensor(Xi_te).permute(0, 3, 1, 2)) > 0).numpy() == yi_te).mean()
torch.save({"state_dict": vis_t.state_dict()}, M / "product_vision_torch.pt")

L = keras.layers
vis_k = keras.Sequential([keras.Input(shape=(64, 64, 3)),
                          L.Conv2D(16, 3, padding="same", activation="relu"), L.MaxPooling2D(),
                          L.Conv2D(32, 3, padding="same", activation="relu"), L.MaxPooling2D(),
                          L.Conv2D(64, 3, padding="same", activation="relu"), L.GlobalMaxPooling2D(),
                          L.Dense(1, activation="sigmoid")])
vis_k.compile(keras.optimizers.Adam(2e-3), "binary_crossentropy", metrics=["accuracy"])
vis_k.fit(Xi_tr, yi_tr, epochs=12, batch_size=64, verbose=0)
acc_vk = vis_k.evaluate(Xi_te, yi_te, verbose=0)[1]
vis_k.save(M / "product_vision_keras.keras")
print(f"product_vision acc     torch {acc_vt:.3f} | keras {acc_vk:.3f}")

registry = {"churn_mlp": {"version": 3, "stage": "Production", "trained_as_of": AS_OF,
                          "auc": {"torch": round(float(auc_t), 3), "keras": round(float(auc_k), 3)}},
            "review_sentiment": {"version": 2, "stage": "Production",
                                 "accuracy": {"torch": round(float(acc_st), 3), "keras": round(float(acc_sk), 3)}},
            "product_vision": {"version": 2, "stage": "Production",
                               "accuracy": {"torch": round(float(acc_vt), 3), "keras": round(float(acc_vk), 3)}}}
(M / "registry.json").write_text(json.dumps(registry, indent=2))
print("models/:", ", ".join(sorted(p.name for p in M.iterdir())))
