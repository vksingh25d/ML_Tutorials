import keras

from data_tf import dataset
from keras_loop import EpochLog, compile_multi, test_report
from models_keras import tiny_vit

keras.utils.set_random_seed(42)
model = tiny_vit()
print(f"Parameters: {model.count_params():,}")
compile_multi(model, lr=1e-3)
train, val, test = (dataset(s, 96) for s in ("train", "val", "test"))
log = EpochLog()
model.fit(train, validation_data=val, epochs=10, verbose=0, callbacks=[log])
test_report(model, test, "ViT from scratch", log.seconds)
model.save("models/vit_keras.keras")
