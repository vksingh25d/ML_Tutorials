import keras
from keras import layers

from data_tf import dataset
from keras_loop import EpochLog, compile_multi, test_report
from models_keras import product_efficientnet

keras.utils.set_random_seed(42)
model, base = product_efficientnet(96)  # ImageNet + new heads
train, val, test = (dataset(s) for s in ("train", "val", "test"))
log = EpochLog()
fit_args = dict(validation_data=val, verbose=0, callbacks=[log])

# Stage 1: freeze the backbone, train only the two new heads
base.trainable = False
compile_multi(model, lr=1e-3)
model.fit(train, epochs=1, **fit_args)

# Stage 2: unfreeze the top 30 layers (BatchNorm stays frozen)
for layer in base.layers[-30:]:
    if not isinstance(layer, layers.BatchNormalization):
        layer.trainable = True
compile_multi(model, lr=1e-4)          # 10x smaller steps
model.fit(train, epochs=2, **fit_args)

test_report(model, test, "EfficientNet-B0 transfer", log.seconds)
model.save("models/product_vision_keras.keras")
