import time
import mlflow
import numpy as np
import onnxruntime as ort
import torch
from rp_mlops import MLFLOW_URI, MODELS, load_gold

mlflow.set_tracking_uri(MLFLOW_URI)
MODELS.mkdir(exist_ok=True)
X, _ = load_gold("test")

# PyTorch champion -> weights (.pt, for TorchServe) and ONNX (portable, any runtime)
torch_model = mlflow.pytorch.load_model("models:/churn_mlp_torch@champion")
torch.save(torch_model.state_dict(), MODELS / "churn_mlp_torch.pt")
program = torch.export.export(torch_model, (torch.tensor(X[:2]),),
                              dynamic_shapes=({0: torch.export.Dim("batch")},))
torch.onnx.export(program, f=MODELS / "churn_mlp.onnx",
                  input_names=["features"], output_names=["churn_prob"],
                  external_data=False, verbose=False)

# TensorFlow champion -> .keras file and a versioned SavedModel for TF Serving
keras_model = mlflow.keras.load_model("models:/churn_mlp_keras@champion")
keras_model.save(MODELS / "churn_mlp_keras.keras")
keras_model.export(MODELS / "tf_serving" / "churn_keras" / "1", verbose=False)

# Trust, but verify: ONNX must match PyTorch on every test row
session = ort.InferenceSession(MODELS / "churn_mlp.onnx")
with torch.no_grad():
    t0 = time.perf_counter(); p_torch = torch_model(torch.tensor(X)).numpy()
    t1 = time.perf_counter(); p_onnx = session.run(None, {"features": X})[0]
    t2 = time.perf_counter()
print(f"exported: {sorted(p.name for p in MODELS.iterdir())}")
print(f"rows scored          : {len(X):,}")
print(f"max |torch - onnx|   : {np.abs(p_torch - p_onnx).max():.2e}")
print(f"torch  latency       : {(t1 - t0) * 1e3:6.1f} ms")
print(f"onnx   latency       : {(t2 - t1) * 1e3:6.1f} ms")
