import numpy as np
import pandas as pd
import keras_hub
from transformers import AutoTokenizer

text = pd.read_parquet("data/gold/review_text.parquet").text[3]
print("text:", text)
print("words:", text.lower().split()[:8])

# PyTorch / Hugging Face: WordPiece sub-word tokenizer
hf = AutoTokenizer.from_pretrained("distilbert-base-uncased")
enc = hf(text, truncation=True, max_length=16)
print("HF tokens:", hf.convert_ids_to_tokens(enc["input_ids"]))
print("HF ids:   ", enc["input_ids"])

# TensorFlow / KerasHub: the same vocabulary, loaded from the Hub
kh = keras_hub.models.DistilBertTokenizer.from_preset(
    "hf://distilbert/distilbert-base-uncased")
ids = np.asarray(kh(text))[:14].tolist()
print("Keras ids:", ids)
print("same vocabulary:", ids == enc["input_ids"][1:15])
