import json
import keras
from keras import layers
from sklearn.metrics import roc_auc_score
from churn_data import load_splits

(Xtr, ytr), (Xva, yva), _ = load_splits(n_train=4000)


def make_model(dropout=0.0, bn=False, width=256):
    inp = keras.Input(shape=(Xtr.shape[1],))
    x = inp
    for _ in range(3):
        x = layers.Dense(width)(x)
        if bn:
            x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Dropout(dropout)(x)
    return keras.Model(inp, layers.Dense(1)(x))


def train(dropout=0.0, bn=False, wd=0.0, epochs=200,
          patience=None, cosine=False):
    keras.utils.set_random_seed(42)
    model = make_model(dropout, bn)
    steps = epochs * -(-len(Xtr) // 256)
    lr = keras.optimizers.schedules.CosineDecay(
        1e-3, steps) if cosine else 1e-3
    model.compile(
        optimizer=keras.optimizers.AdamW(
            lr, weight_decay=wd),
        loss=keras.losses.BinaryCrossentropy(
            from_logits=True))
    stop = [keras.callbacks.EarlyStopping(
        patience=patience,
        restore_best_weights=True)] if patience else []
    h = model.fit(Xtr, ytr, validation_data=(Xva, yva),
                  epochs=epochs, batch_size=256,
                  callbacks=stop, verbose=0)
    auc_tr = roc_auc_score(ytr, model.predict(Xtr, verbose=0))
    auc_va = roc_auc_score(yva, model.predict(Xva, verbose=0))
    hist = list(zip(h.history["loss"],
                    h.history["val_loss"]))
    return auc_tr, auc_va, len(hist), hist


if __name__ == "__main__":
    runs = {
        "none":             dict(),
        "all + early stop": dict(dropout=0.3, wd=0.1, bn=True,
                                 patience=20, cosine=True),
    }
    print(f"{'regulariser':17s} train  val   gap  epochs")
    curves = {}
    for name, kw in runs.items():
        tr, va, n, hist = train(**kw)
        curves[name] = hist
        print(f"{name:17s} {tr:.3f} {va:.3f} {tr - va:.3f} {n:5d}")
    json.dump(curves, open("results/reg_curves_keras.json", "w"))
