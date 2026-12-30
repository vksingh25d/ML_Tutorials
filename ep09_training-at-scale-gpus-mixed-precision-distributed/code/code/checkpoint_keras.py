import shutil
import keras
from common import load_xy, keras_mlp, MODELS

BACKUP = str(MODELS / "keras_backup")
shutil.rmtree(BACKUP, ignore_errors=True)
keras.utils.set_random_seed(42)
xtr, ytr, *_ = load_xy()
model = keras_mlp()
model.compile(optimizer="adamw", loss="binary_crossentropy")


class Crash(keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        if epoch == 3:
            raise RuntimeError(f"spot instance lost at epoch {epoch}")


class Log(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"epoch {epoch}  loss {logs['loss']:.4f}  saved")


backup = keras.callbacks.BackupAndRestore(BACKUP)   # auto save + resume
try:
    model.fit(xtr, ytr, epochs=5, batch_size=4096, verbose=0,
              callbacks=[backup, Log(), Crash()])
except RuntimeError as e:
    print("CRASH:", e)
print("Restarting the same fit() call...")
model.fit(xtr, ytr, epochs=5, batch_size=4096, verbose=0,
          callbacks=[backup, Log()])
