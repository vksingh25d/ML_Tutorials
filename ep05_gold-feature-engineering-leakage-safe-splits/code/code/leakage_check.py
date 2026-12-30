import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score

FEATS = ["recency_days", "frequency_90d", "monetary_90d", "avg_basket",
         "return_rate", "sessions_30d", "tenure_days", "review_sentiment"]
gold = pd.read_parquet("data/gold/customer_features.parquet")
tx = pd.read_parquet("data/silver/transactions",
                     columns=["customer_id", "event_ts", "is_return"])
buys = tx[~tx.is_return].assign(
    event_ts=tx.event_ts.dt.tz_localize(None).astype("datetime64[ns]"))

# The classic bug: the table was built 90 days later, when labels were
# ready, and "recency" was computed as of THAT day instead of the cutoff.
gold["built_on"] = (pd.to_datetime(gold.snapshot_date)
                    + pd.Timedelta(days=90)).astype("datetime64[ns]")
last = pd.merge_asof(gold.sort_values("built_on"),
                     buys.sort_values("event_ts"), by="customer_id",
                     left_on="built_on", right_on="event_ts")
gold = last.assign(recency_leaky=(last.built_on - last.event_ts).dt.days)


def auc(train, test, feats):
    model = HGB(random_state=42).fit(train[feats], train.churned_next_90d)
    return roc_auc_score(test.churned_next_90d,
                         model.predict_proba(test[feats])[:, 1])


train, test = gold[gold.split == "train"], gold[gold.split == "test"]
rand = gold.sample(frac=1, random_state=42)
cut = len(rand) * 4 // 5
leaky = [f for f in FEATS if f != "recency_days"] + ["recency_leaky"]

print(f"LEAKY  recency as of build day  AUC = "
      f"{auc(train, test, leaky):.3f}")
print(f"RANDOM row split (mixed time)   AUC = "
      f"{auc(rand.iloc[:cut], rand.iloc[cut:], FEATS):.3f}")
print(f"HONEST point-in-time + time     AUC = "
      f"{auc(train, test, FEATS):.3f}")
