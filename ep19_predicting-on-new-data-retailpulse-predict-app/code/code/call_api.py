"""Call the live API the way the website and store app will."""

import time

import httpx
import pandas as pd

LAND = "data/landing/2025-01-07"
loyal = dict(
    recency_days=6,
    frequency_90d=4,
    monetary_90d=620,
    avg_basket=95,
    return_rate=0.0,
    sessions_30d=3,
    tenure_days=1400,
    review_sentiment=0.9,
)
fading = dict(
    loyal,
    recency_days=150,
    frequency_90d=0,
    monetary_90d=0,
    sessions_30d=0,
    review_sentiment=0.1,
)

with httpx.Client(base_url="http://127.0.0.1:8000") as api:
    print("health  ", api.get("/health").json())
    print("loyal   ", api.post("/predict/churn", json=loyal).json())
    print("fading  ", api.post("/predict/churn", json=fading).json())
    print(
        "review  ",
        api.post(
            "/predict/review", json={"text": "Arrived damaged and late"}
        ).json(),
    )
    qc = pd.read_csv(f"{LAND}/_qc_truth.csv")
    sku = qc[qc.defect_qc == 1].sku_id.iloc[0]
    with open(f"{LAND}/images/sku_{sku}.png", "rb") as f:
        print(
            f"sku {sku}",
            api.post("/predict/image", files={"file": f}).json(),
        )
    bad = api.post("/predict/churn", json=dict(loyal, recency_days=-5))
    print("bad input", bad.status_code, bad.json()["detail"][0]["msg"])

    ms = []
    for _ in range(200):
        t = time.perf_counter()
        api.post("/predict/churn", json=loyal)
        ms.append((time.perf_counter() - t) * 1000)
    ms.sort()
    print(f"200 calls: p50 {ms[100]:.1f} ms | p95 {ms[190]:.1f} ms")
