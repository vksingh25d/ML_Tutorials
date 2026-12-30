import numpy as np
import pandas as pd
import torch
from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("ep14-unsupervised").getOrCreate()
FEATS = ["recency_days", "frequency_90d", "monetary_90d", "avg_basket",
         "return_rate", "sessions_30d", "tenure_days", "review_sentiment"]
# production: spark.read.table("gold.customer_features") on Delta Lake
gold = spark.read.parquet("data/gold/customer_features.parquet")
vec = VectorAssembler(inputCols=FEATS, outputCol="raw").transform(gold)
scaler = StandardScaler(inputCol="raw", outputCol="features", withMean=True)
scaled = scaler.fit(vec).transform(vec)
km = KMeans(k=5, seed=42).fit(scaled)  # distributed K-Means
pred = km.transform(scaled)
pred.groupBy("prediction").count().orderBy("prediction").show()

ae = torch.nn.Sequential(torch.nn.Linear(5, 16), torch.nn.ReLU(),
    torch.nn.Linear(16, 2), torch.nn.Linear(2, 16), torch.nn.ReLU(),
    torch.nn.Linear(16, 5))
ae.load_state_dict(torch.load("models/fraud_autoencoder_torch.pt"))

@F.pandas_udf("double")  # each executor scores its own slice of lines
def fraud_score(*cols: pd.Series) -> pd.Series:
    x = torch.tensor(np.column_stack(cols), dtype=torch.float32)
    with torch.no_grad():
        return pd.Series(((ae(x) - x) ** 2).mean(dim=1).numpy())

lines = spark.read.parquet("data/gold/fraud_features.parquet")
f_cols = [c for c in lines.columns if c.startswith("f_")]
scored = lines.withColumn("score", fraud_score(*f_cols))
scored.orderBy(F.desc("score")).select("line_id", "pattern", "score").show(5)
