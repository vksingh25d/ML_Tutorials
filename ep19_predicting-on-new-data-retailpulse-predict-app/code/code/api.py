"""Real-time API: one request in, one answer out."""

import io

import numpy as np
import pandas as pd
import predict_torch as pt_side
from fastapi import FastAPI, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

app = FastAPI(title="RetailPulse Predict API", version="1.0")


class Customer(BaseModel):  # the gold.customer_features contract
    recency_days: float = Field(ge=0)
    frequency_90d: float = Field(ge=0)
    monetary_90d: float = Field(ge=0)
    avg_basket: float = Field(ge=0)
    return_rate: float = Field(ge=0, le=1)
    sessions_30d: float = Field(ge=0)
    tenure_days: float = Field(ge=0)
    review_sentiment: float = Field(0.5, ge=0, le=1)


class Review(BaseModel):
    text: str = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok", "models": 3}


@app.post("/predict/churn")
def churn(c: Customer):
    row = pd.DataFrame([c.model_dump()])
    p = float(pt_side.churn_proba(row)[0])
    risk = "high" if p >= 0.7 else "medium" if p >= 0.4 else "low"
    return {"churn_probability": round(p, 3), "risk": risk}


@app.post("/predict/review")
def review(r: Review):
    p = float(pt_side.review_proba([r.text])[0])
    return {
        "sentiment": "positive" if p >= 0.5 else "negative",
        "confidence": round(max(p, 1 - p), 3),
        "route": "auto" if abs(p - 0.5) >= 0.3 else "human review",
    }


@app.post("/predict/image")
async def image(file: UploadFile):
    im = Image.open(io.BytesIO(await file.read())).convert("RGB")
    x = np.asarray(im.resize((64, 64)), dtype="float32")[None] / 255
    p = float(pt_side.defect_proba(x)[0])
    return {
        "defect_probability": round(p, 3),
        "action": "hold for QC" if p >= 0.5 else "publish",
    }
