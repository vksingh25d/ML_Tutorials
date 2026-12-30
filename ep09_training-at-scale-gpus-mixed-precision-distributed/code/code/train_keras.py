import sys, time
import keras
from common import load_xy, keras_mlp, auc

mode = sys.argv[1]                      # fp32 | mixed | xla
keras.utils.set_random_seed(42)
if mode == "mixed":
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
xtr, ytr, xva, yva, _ = load_xy()
model = keras_mlp(width=512)
model.compile(optimizer=keras.optimizers.AdamW(1e-3),
              loss="binary_crossentropy",
              jit_compile=(mode == "xla"))

model.fit(xtr[:2048], ytr[:2048], batch_size=1024, verbose=0)  # warm-up
start = time.perf_counter()
model.fit(xtr, ytr, batch_size=1024, epochs=3, verbose=0)
secs = (time.perf_counter() - start) / 3

p = model.predict(xva, batch_size=4096, verbose=0)
print(f"keras {mode:8} {secs:5.2f} s/epoch  val AUC {auc(yva, p)}")
