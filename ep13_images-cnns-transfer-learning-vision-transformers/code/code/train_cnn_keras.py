import keras

from data_tf import dataset
from keras_loop import EpochLog, test_report
from models_keras import product_cnn

keras.utils.set_random_seed(42)
model = product_cnn(96)
print(f"Parameters: {model.count_params():,}")
model.compile(
    optimizer=keras.optimizers.AdamW(2e-3, weight_decay=1e-4),
    loss={"category": keras.losses.SparseCategoricalCrossentropy(
              from_logits=True),
          "defect": "binary_crossentropy"},
    metrics={"category": "accuracy",
             "defect": keras.metrics.AUC(name="auc")})
train, val, test = (dataset(s) for s in ("train", "val", "test"))
log = EpochLog()
model.fit(train, validation_data=val, epochs=8, verbose=0,
          callbacks=[log])
test_report(model, test, "CNN from scratch", log.seconds)
model.save("models/cnn_keras.keras")
