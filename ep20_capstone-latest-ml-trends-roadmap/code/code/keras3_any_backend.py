import os
import sys
import time

os.environ["KERAS_BACKEND"] = sys.argv[1]   # set BEFORE importing keras
import keras  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import rp_pipeline as rp  # noqa: E402

keras.utils.set_random_seed(42)
xtr, ytr, xte, yte = rp.split(rp.load_gold())
model = rp.churn_mlp_keras()                # the exact Episode 8 model code
model.compile(optimizer="adam", loss="binary_crossentropy")
t = time.perf_counter()
model.fit(xtr, ytr, batch_size=1024, epochs=5, verbose=0)
auc = roc_auc_score(yte, model.predict(xte, verbose=0).ravel())
print(f"backend={keras.backend.backend():<10}  "
      f"ROC-AUC {auc:.3f}  train {time.perf_counter() - t:4.1f}s")
