"""A brand-new week lands (Jan 1-7, 2025): data no model has ever seen."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from product_images import CATS, draw_product

rng = np.random.default_rng(42)
LAND = Path("data/landing/2025-01-07")
(LAND / "images").mkdir(parents=True, exist_ok=True)
start = pd.Timestamp("2025-01-01")
products = pd.read_parquet("data/silver/products.parquet")
hist = pd.read_parquet(
    "data/silver/transactions.parquet",
    columns=["customer_id", "event_ts"],
)
active = hist[
    hist.event_ts >= "2024-07-01"
].customer_id.unique()  # still buying

# 1) Structured: new customers + one week of transactions
new_cust = pd.DataFrame(
    {
        "customer_id": np.arange(100_001, 101_501),
        "country": rng.choice(
            [
                "US",
                "UK",
                "IN",
                "DE",
                "FR",
                "BR",
                "JP",
                "CA",
                "AU",
                "MX",
            ],
            1500,
        ),
        "signup_date": start
        + pd.to_timedelta(rng.integers(0, 7, 1500), unit="D"),
        "age": rng.normal(34, 11, 1500).round().clip(16, 90),
        "loyalty_tier": "none",
    }
)
n = 25_000
tx = pd.DataFrame(
    {
        "order_id": rng.integers(700_000, 708_000, n),
        "customer_id": pd.array(
            np.where(
                rng.random(n) < 0.9,
                rng.choice(active, n),
                rng.integers(100_001, 101_501, n),
            ),
            dtype="Int64",
        ),
        "sku_id": rng.integers(1, 5001, n),
        "store_id": rng.integers(1, 201, n),
        "event_ts": start
        + pd.to_timedelta(rng.integers(0, 7 * 86400, n), unit="s"),
        "quantity": rng.poisson(1.6, n) + 1,
        "currency": rng.choice(
            ["USD", "GBP", "INR", "EUR"], n, p=[0.55, 0.15, 0.15, 0.15]
        ),
    }
)
tx["unit_price"] = tx.sku_id.map(products.set_index("sku_id").price)
bad = rng.choice(n, 600, replace=False)
tx.loc[bad[:150], "quantity"] *= -1  # returns
tx.loc[bad[150:300], "unit_price"] = np.nan  # POS sent no price
tx.loc[bad[300:400], "currency"] = "JPY"  # new market, unknown currency
tx.loc[bad[400:450], "event_ts"] += pd.Timedelta(
    days=400
)  # till clock bug
tx.loc[bad[450:500], "customer_id"] = pd.NA  # guest checkout
tx = pd.concat(
    [tx, tx.sample(250, random_state=42)], ignore_index=True
)  # retry storm
new_cust.to_parquet(LAND / "customers.parquet", index=False)
tx.to_parquet(LAND / "transactions.parquet", index=False)

# 2) Clickstream: last 30 days (a new app campaign doubled traffic)
clickers = np.concatenate([active, new_cust.customer_id])
t0 = int((start - pd.Timedelta(days=23)).timestamp())
with open(LAND / "clickstream.json", "w") as f:
    for _ in range(60_000):
        f.write(
            json.dumps(
                {
                    "session_id": int(rng.integers(1e9)),
                    "customer_id": int(rng.choice(clickers)),
                    "event": str(
                        rng.choice(
                            [
                                "view",
                                "search",
                                "add_to_cart",
                                "checkout",
                            ]
                        )
                    ),
                    "ts": t0 + int(rng.integers(0, 30 * 86400)),
                }
            )
            + "\n"
        )

# 3) Unstructured text: reviews written in words the model never saw
GOOD = [
    "Love the colour, great value",
    "Great fit and fast delivery",
    "Works perfectly, would buy again",
    "Exactly what I needed, love it",
]
BAD = [
    "Arrived damaged and late",
    "Stopped charging after two days",
    "Poor stitching, very disappointed",
    "Not worth the money, returning it",
]
MIXED = [
    "Okay product, nothing special",
    "Good price but slow delivery",
]
kind = rng.choice(["good", "bad", "mixed"], 1250, p=[0.45, 0.4, 0.15])
text = [
    rng.choice({"good": GOOD, "bad": BAD, "mixed": MIXED}[k])
    for k in kind
]
rating = np.select(
    [kind == "good", kind == "bad"],
    [rng.integers(4, 6, 1250), rng.integers(1, 3, 1250)],
    3,
)
pd.DataFrame(
    {
        "review_id": np.arange(100_001, 101_251),
        "customer_id": rng.choice(clickers, 1250),
        "sku_id": rng.integers(1, 5241, 1250),
        "rating": rating,
        "text": text,
    }
).to_json(LAND / "reviews.json", orient="records", lines=True)

# 4) Unstructured images: photos of 240 newly launched products
skus = pd.DataFrame(
    {"sku_id": np.arange(5001, 5241), "category": rng.choice(CATS, 240)}
)
skus["defect_qc"] = (rng.random(240) < 0.08).astype(
    int
)  # warehouse QC truth, known next week
skus["image_path"] = [
    str(LAND / f"images/sku_{s}.png") for s in skus.sku_id
]
for r in skus.itertuples():
    draw_product(rng, r.category, r.defect_qc).save(r.image_path)
skus[["sku_id", "category", "image_path"]].to_csv(
    LAND / "images.csv", index=False
)
skus[["sku_id", "defect_qc"]].to_csv(
    LAND / "_qc_truth.csv", index=False
)

print(f"Landing drop: {LAND}")
print(f"transactions.parquet  {len(tx):>7,} rows")
print(f"customers.parquet     {len(new_cust):>7,} new customers")
print(f"clickstream.json      {60_000:>7,} events")
print(f"reviews.json          {len(text):>7,} new reviews")
print(f"images/               {len(skus):>7,} product photos")
