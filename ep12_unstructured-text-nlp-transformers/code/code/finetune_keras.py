import os; os.environ["KERAS_BACKEND"] = "tensorflow"
import json
import keras, keras_hub
import pandas as pd
keras.utils.set_random_seed(42)

df = pd.read_parquet("data/gold/review_text.parquet").sample(8000, random_state=42)
train, test = df[:3000], df[6000:]   # CPU-sized: 3,000 to train, same 2,000 test
new = pd.read_csv("new_reviews.csv")

clf = keras_hub.models.DistilBertTextClassifier.from_preset(
    "hf://distilbert/distilbert-base-uncased", num_classes=3, sequence_length=32)
clf.compile(optimizer=keras.optimizers.AdamW(5e-5),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"], jit_compile=True)
clf.fit(train.text.values, train.label.values, batch_size=32, epochs=1, verbose=2)

_, acc = clf.evaluate(test.text.values, test.label.values, verbose=0)
_, new_acc = clf.evaluate(new.text.values, new.label.values, verbose=0)
print(f"test accuracy {acc:.3f}   new-phrasing accuracy {new_acc:.3f}")
clf.save("models/review_sentiment_tf.keras")
json.dump({"acc": acc, "new_acc": new_acc}, open("data/m_tf.json", "w"))
