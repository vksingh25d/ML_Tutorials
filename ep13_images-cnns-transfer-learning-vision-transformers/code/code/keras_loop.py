import time

import keras
import numpy as np

from results import report


def compile_multi(model, lr):
    model.compile(optimizer=keras.optimizers.AdamW(lr, weight_decay=1e-4),
                  loss={"category": keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                        "defect": "binary_crossentropy"},
                  metrics={"category": "accuracy", "defect": keras.metrics.AUC(name="auc")})


class EpochLog(keras.callbacks.Callback):
    """Prints one compact line per epoch, same format as the PyTorch loop."""
    def __init__(self):
        super().__init__()
        self.seconds, self.epoch = 0.0, 0

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.seconds += time.time() - self.t0
        self.epoch += 1
        print(f"epoch {self.epoch:2d}  loss {logs['loss']:.3f}/{logs['val_loss']:.3f}  "
              f"val cat {logs['val_category_accuracy']:.1%}  defect AUC {logs['val_defect_auc']:.3f}", flush=True)


def test_report(model, test, name, seconds):
    yc, pc, yd, pd = [], [], [], []
    for x, y in test:
        out = model(x, training=False)
        yc.append(y["category"].numpy()); pc.append(np.argmax(out["category"], 1))
        yd.append(y["defect"].numpy()); pd.append(np.asarray(out["defect"]).ravel())
    return report(name, "TensorFlow", *(np.concatenate(v) for v in (yc, pc, yd, pd)), model.count_params(), seconds)
