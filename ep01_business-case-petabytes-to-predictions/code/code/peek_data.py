import sys
import pandas as pd
sys.path.append("../../..")  # template root
from retailpulse.data_gen import generate

bronze = generate("data/bronze", lines=2_000_000)

tx = pd.read_parquet(bronze / "transactions.parquet")
cust = pd.read_parquet(bronze / "customers.parquet")

print(f"Transactions: {len(tx):,} rows")
print(f"Customers:    {len(cust):,} rows")
print(tx.head(3).to_string(index=False))

# The dirt we will clean in Episode 4
print("Negative quantities:", (tx.quantity < 0).sum())
print("Missing prices:     ", tx.unit_price.isna().sum())
print("Duplicate customers:", cust.customer_id.duplicated().sum())
