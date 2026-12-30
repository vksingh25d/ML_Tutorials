"""RetailPulse customer lifecycles: give the Bronze sample real churn behaviour.

retailpulse/data_gen.py buys at a constant rate forever, so a 90-day churn label is
near-random (AUC ~0.55). This step gives each customer a seeded leave date: activity
(transactions and clickstream) fades over the 180 days before it, then stops.
Unhappy reviewers (rating <= 2) and light buyers leave sooner.

Apply once, right after generate() and before building Silver:
    python lifecycle.py data/bronze        # or: add_lifecycles(Path("data/bronze"))
Then in Gold keep active customers only (a purchase in the 365 days before the cutoff).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def add_lifecycles(bronze, seed=42):
    bronze = Path(bronze)
    rng = np.random.default_rng(seed)
    tx = pd.read_parquet(bronze / "transactions.parquet")
    clicks = pd.read_json(bronze / "clickstream.json", lines=True)
    reviews = pd.read_json(bronze / "reviews.json", lines=True)
    ids = np.arange(1, tx.customer_id.max() + 1)
    lines = tx.groupby("customer_id").size().reindex(ids, fill_value=0)
    unhappy = (reviews[reviews.rating <= 2].groupby("customer_id").size() > 0).reindex(ids, fill_value=False)
    rate = 0.18 * np.exp(0.9 * unhappy.to_numpy() - 0.06 * (lines.to_numpy() - lines.mean()))
    leave = pd.Series(pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.exponential(365 / rate), unit="D"), index=ids)

    def keep(cust, ts):
        days_left = (leave.loc[cust].to_numpy() - ts.to_numpy()) / np.timedelta64(1, "D")
        return (days_left > 180) | ((days_left > 0) & (rng.random(len(ts)) < days_left / 180))

    tx = tx[keep(tx.customer_id, tx.event_ts)]
    clicks = clicks[keep(clicks.customer_id, pd.to_datetime(clicks.ts, unit="s"))]
    tx.to_parquet(bronze / "transactions.parquet", index=False)
    clicks.to_json(bronze / "clickstream.json", orient="records", lines=True)
    return bronze


if __name__ == "__main__":
    add_lifecycles(sys.argv[1] if len(sys.argv) > 1 else "data/bronze")
