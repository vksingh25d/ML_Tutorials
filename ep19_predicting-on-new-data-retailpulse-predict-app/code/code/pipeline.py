"""Silver + Gold (episodes 4-5): ONE module, train AND predict."""

import pandas as pd

FX_USD = {"USD": 1.0, "EUR": 1.09, "GBP": 1.27, "INR": 0.012}
FEATURES = [
    "recency_days",
    "frequency_90d",
    "monetary_90d",
    "avg_basket",
    "return_rate",
    "sessions_30d",
    "tenure_days",
    "review_sentiment",
]


def silver_transactions(tx, products):
    tx = tx.drop_duplicates()
    price = tx.sku_id.map(products.set_index("sku_id").price)
    tx = tx.assign(
        unit_price=tx.unit_price.fillna(price),
        is_return=tx.quantity < 0,
        quantity=tx.quantity.abs(),
        event_ts=pd.to_datetime(tx.event_ts, utc=True),
    )
    tx["amount_usd"] = (
        tx.quantity * tx.unit_price * tx.currency.map(FX_USD)
    )
    return tx


def silver_customers(cust):
    cust = cust.drop_duplicates("customer_id")
    return cust.assign(
        age=cust.age.fillna(38),
        signup_date=pd.to_datetime(cust.signup_date, utc=True),
    )


def silver_clicks(clicks):
    return clicks.assign(
        ts=pd.to_datetime(clicks.ts, unit="s", utc=True)
    )


def gold_customer_features(tx, cust, clicks, review_scores, as_of):
    as_of = pd.Timestamp(as_of, tz="UTC")
    hist = tx[tx.event_ts <= as_of]
    last90 = hist[hist.event_ts > as_of - pd.Timedelta(days=90)]
    g = hist.groupby("customer_id")
    f = pd.DataFrame(
        {
            "recency_days": (as_of - g.event_ts.max()).dt.days,
            "avg_basket": g.amount_usd.sum() / g.order_id.nunique(),
            "return_rate": g.is_return.mean(),
        }
    )
    f["frequency_90d"] = last90.groupby(
        "customer_id"
    ).order_id.nunique()
    f["monetary_90d"] = last90.groupby("customer_id").amount_usd.sum()
    c30 = clicks[
        (clicks.ts <= as_of)
        & (clicks.ts > as_of - pd.Timedelta(days=30))
    ]
    f["sessions_30d"] = c30.groupby("customer_id").session_id.nunique()
    signup = cust.set_index("customer_id").signup_date
    since = as_of - f.index.to_series().map(signup)
    f["tenure_days"] = since.dt.days.clip(lower=0)
    f["review_sentiment"] = review_scores.groupby(
        "customer_id"
    ).score.mean()
    f = f.fillna(
        {
            "frequency_90d": 0,
            "monetary_90d": 0,
            "sessions_30d": 0,
            "review_sentiment": 0.5,
            "tenure_days": 0,
        }
    )
    f = f[f.recency_days <= 365]  # active customers only
    return f.reset_index()[["customer_id"] + FEATURES]


def add_churn_label(gold, tx, as_of, days=90):
    as_of = pd.Timestamp(as_of, tz="UTC")
    nxt = tx[
        (tx.event_ts > as_of)
        & (tx.event_ts <= as_of + pd.Timedelta(days=days))
    ]
    gold["churned_next_90d"] = (
        ~gold.customer_id.isin(nxt.customer_id)
    ).astype(int)
    return gold
