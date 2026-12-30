"""Quality gate run by CI on every pull request: a model that fails never ships."""
import numpy as np
import onnxruntime as ort
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score
from rp_mlops import MODELS, load_gold

X, y = load_gold("test")
session = ort.InferenceSession(MODELS / "churn_mlp.onnx")


def test_auc_beats_minimum():
    auc = roc_auc_score(y, session.run(None, {"features": X})[0])
    assert auc >= 0.65, f"AUC {auc:.3f} is below the 0.65 release bar"


def test_probabilities_are_valid():
    p = session.run(None, {"features": X[:1000]})[0]
    assert np.all((p >= 0) & (p <= 1)) and not np.isnan(p).any()


def test_api_contract():
    from serve_api import app
    client = TestClient(app)
    ok = {"customer_id": 1, **{f: 1.0 for f in
          ["recency_days", "frequency_90d", "monetary_90d", "avg_basket", "sessions_30d", "tenure_days"]},
          "return_rate": 0.1, "review_sentiment": 0.5}
    assert client.post("/predict", json=[ok]).status_code == 200
    assert client.post("/predict", json=[dict(ok, return_rate=7.5)]).status_code == 422
