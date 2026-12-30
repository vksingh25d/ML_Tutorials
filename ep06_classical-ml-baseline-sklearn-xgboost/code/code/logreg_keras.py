import keras
from sklearn.metrics import roc_auc_score
from common import load_splits

keras.utils.set_random_seed(42)
S = load_splits()
(X_tr, y_tr), (X_va, y_va) = S["train"], S["val"]
norm = keras.layers.Normalization()
norm.adapt(X_tr.values)

model = keras.Sequential([keras.Input(shape=(8,)), norm,
                          keras.layers.Dense(1, activation="sigmoid")])
model.compile(optimizer=keras.optimizers.Adam(0.05),
              loss="binary_crossentropy")
pos_w = (y_tr == 0).sum() / (y_tr == 1).sum()
model.fit(X_tr.values, y_tr.values, epochs=20, batch_size=1024,
          class_weight={0: 1.0, 1: pos_w}, verbose=0)

p = model.predict(X_va.values, verbose=0).ravel()
auc = roc_auc_score(y_va, p)
print(f"Keras logistic regression    val ROC-AUC {auc:.3f}")
