import keras
import keras_tuner as kt
from sklearn.metrics import roc_auc_score
from churn_data import load_splits

(Xtr, ytr), (Xva, yva), (Xte, yte) = load_splits()


def build_model(hp):
    model = keras.Sequential([keras.Input((Xtr.shape[1],))])
    for _ in range(hp.Int("depth", 1, 3)):
        model.add(keras.layers.Dense(
            hp.Choice("width", [64, 128, 256]), activation="relu"))
        if hp.Boolean("bn"):
            model.add(keras.layers.BatchNormalization())
        model.add(keras.layers.Dropout(
            hp.Float("dropout", 0.0, 0.5)))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    opt = keras.optimizers.AdamW(
        hp.Float("lr", 1e-4, 1e-2, sampling="log"),
        weight_decay=hp.Float("weight_decay", 1e-5, 1e-1,
                              sampling="log"))
    model.compile(opt, "binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc")])
    return model


tuner = kt.Hyperband(
    build_model, kt.Objective("val_auc", "max"),
    max_epochs=9, factor=3, seed=42, overwrite=True,
    directory="results", project_name="keras_tuner")
tuner.search(Xtr, ytr, validation_data=(Xva, yva),
             batch_size=512, verbose=0)

best = tuner.get_best_hyperparameters(1)[0]
print(f"trials: {len(tuner.oracle.trials)}")
for k, v in best.values.items():
    if not k.startswith("tuner/"):
        print(f"  {k:13s} {v:.4g}" if isinstance(v, float)
              else f"  {k:13s} {v}")

keras.utils.set_random_seed(42)
model = tuner.hypermodel.build(best)
stop = keras.callbacks.EarlyStopping(
    "val_auc", mode="max", patience=3, restore_best_weights=True)
model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=20,
          batch_size=512, callbacks=[stop], verbose=0)
model.save("models/churn_mlp_keras.keras")
auc = roc_auc_score(yte, model.predict(Xte, verbose=0))
print(f"tuned Keras test AUC: {auc:.4f}")
