import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel, Field


class Customer(BaseModel):          # the request contract, validated on every call
    customer_id: int
    recency_days: float = Field(ge=0)
    frequency_90d: float = Field(ge=0)
    monetary_90d: float
    avg_basket: float
    return_rate: float = Field(ge=0, le=1)
    sessions_30d: float = Field(ge=0)
    tenure_days: float = Field(ge=0)
    review_sentiment: float = Field(ge=-1, le=1)


FEATURES = list(Customer.model_fields)[1:]
session = ort.InferenceSession("models/churn_mlp.onnx")   # loaded once at start-up
app = FastAPI(title="RetailPulse Churn API", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok", "model": "churn_mlp_torch@champion", "runtime": "onnx"}


@app.post("/predict")
def predict(customers: list[Customer]):
    X = np.array([[getattr(c, f) for f in FEATURES] for c in customers], np.float32)
    probs = session.run(None, {"features": X})[0]
    return [{"customer_id": c.customer_id, "churn_prob": round(float(p), 3),
             "action": "send_retention_offer" if p > 0.5 else "no_action"}
            for c, p in zip(customers, probs)]
