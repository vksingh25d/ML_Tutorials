"""RetailPulse Predict dashboard. Run: streamlit run app.py"""

import httpx
import pandas as pd
import streamlit as st

st.set_page_config("RetailPulse Predict", layout="wide")
G = "data/gold"
churn = pd.read_parquet(f"{G}/churn_scores.parquet")
reviews = pd.read_parquet(f"{G}/review_predictions.parquet")
images = pd.read_parquet(f"{G}/image_predictions.parquet")
high = churn[churn.risk_band == "high"]

st.title("RetailPulse Predict")
st.caption(
    "Week of 1-7 Jan 2025 · churn_mlp v3"
    " · review_sentiment v2 · product_vision v2"
)
k = st.columns(5)
k[0].metric("Customers scored", f"{len(churn):,}")
k[1].metric("High churn risk", f"{len(high):,}")
k[2].metric("Avg basket at risk", f"${high.avg_basket.mean():,.0f}")
k[3].metric(
    "Negative reviews", f"{(reviews.sentiment == 'negative').sum():,}"
)
k[4].metric("Photos held for QC", f"{images.flag.sum()}")

t1, t2, t3, t4 = st.tabs(
    ["Churn risk", "Reviews", "Product photos", "Live predict"]
)
with t1:
    c1, c2 = st.columns(2)
    c1.subheader("High-risk customers by country")
    c1.bar_chart(high.country.value_counts())
    c2.subheader("Top 10 to call this week")
    c2.dataframe(
        churn.nlargest(10, "churn_risk")[
            [
                "customer_id",
                "country",
                "churn_risk",
                "recency_days",
                "monetary_90d",
            ]
        ].round(2),
        hide_index=True,
    )
with t2:
    c1, c2 = st.columns(2)
    c1.subheader("Sentiment this week")
    c1.bar_chart(reviews.sentiment.value_counts())
    c2.subheader("Human review queue")
    c2.dataframe(
        reviews[reviews.route == "human review"][
            ["review_id", "text", "p_pos"]
        ]
        .round(2)
        .head(12),
        hide_index=True,
    )
with t3:
    st.subheader("Held for QC before going live")
    cols = st.columns(6)
    for i, r in enumerate(
        images[images.flag].nlargest(12, "p_defect").itertuples()
    ):
        cols[i % 6].image(
            r.image_path,
            caption=f"SKU {r.sku_id} · p={r.p_defect:.2f}",
            width=140,
        )
with t4:
    st.subheader("Ask the real-time API")
    with st.form("churn"):
        recency = st.slider("Days since last purchase", 0, 365, 30)
        orders = st.slider("Orders in the last 90 days", 0, 12, 2)
        spend = st.number_input(
            "Spend in the last 90 days ($)", 0.0, 5000.0, 250.0
        )
        ask = st.form_submit_button("Predict churn")
    if ask:
        body = churn.median(numeric_only=True)[
            [
                "avg_basket",
                "return_rate",
                "sessions_30d",
                "tenure_days",
                "review_sentiment",
            ]
        ].to_dict()
        body |= {
            "recency_days": recency,
            "frequency_90d": orders,
            "monetary_90d": spend,
        }
        st.json(
            httpx.post(
                "http://127.0.0.1:8000/predict/churn", json=body
            ).json()
        )
