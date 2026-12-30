import io
import torch
import tensorflow as tf
import keras
from sklearn.metrics import roc_auc_score
import rp_pipeline as rp

xtr, ytr, xte, yte = rp.split(rp.load_gold())
X = torch.tensor(xte)

def kb(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return buf.tell() / 1024

# PyTorch: int8 weights for every Linear layer, no retraining
fp32 = rp.churn_mlp_torch()
fp32.load_state_dict(torch.load("models/churn_mlp_torch.pt"))
int8 = torch.ao.quantization.quantize_dynamic(fp32.eval(), {torch.nn.Linear}, dtype=torch.qint8)
with torch.no_grad():
    for name, m in [("fp32", fp32), ("int8", int8)]:
        print(f"PyTorch {name}  {kb(m):5.1f} KB  AUC {roc_auc_score(yte, m(X).squeeze(1)):.3f}")

# TensorFlow: Keras model -> TensorFlow Lite for phones and edge devices
conv = tf.lite.TFLiteConverter.from_keras_model(keras.models.load_model("models/churn_mlp_keras.keras"))
plain = conv.convert()
conv.optimizations = [tf.lite.Optimize.DEFAULT]   # int8 weights
small = conv.convert()
print(f"TFLite  float {len(plain) / 1024:5.1f} KB")
print(f"TFLite  int8  {len(small) / 1024:5.1f} KB  ({len(plain) / len(small):.1f}x smaller)")
