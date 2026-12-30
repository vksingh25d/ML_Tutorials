"""Recreate the Episode 7/8 baseline churn MLPs (64-32, Adam 1e-3, no regularisation)."""
import keras
import torch
from sklearn.metrics import roc_auc_score
from churn_data import load_splits
from train_torch import fit, predict_proba

(Xtr, ytr), (Xva, yva), (Xte, yte) = load_splits()
cfg = dict(width=64, depth=2, dropout=0.0, lr=1e-3, weight_decay=0.0)

model, _ = fit(cfg, Xtr, ytr, Xva, yva, epochs=10)
torch.save(model, "models/baseline/churn_mlp_torch.pt")
print(f"PyTorch baseline  val AUC {roc_auc_score(yva, predict_proba(model, Xva)):.4f}"
      f"  test AUC {roc_auc_score(yte, predict_proba(model, Xte)):.4f}")

keras.utils.set_random_seed(42)
km = keras.Sequential([keras.Input((Xtr.shape[1],)),
                       keras.layers.Dense(64, activation="relu"),
                       keras.layers.Dense(32, activation="relu"),
                       keras.layers.Dense(1, activation="sigmoid")])
km.compile("adam", "binary_crossentropy")
km.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=10, batch_size=512, verbose=0,
       callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
km.save("models/baseline/churn_mlp_keras.keras")
print(f"Keras   baseline  val AUC {roc_auc_score(yva, km.predict(Xva, verbose=0)):.4f}"
      f"  test AUC {roc_auc_score(yte, km.predict(Xte, verbose=0)):.4f}")
