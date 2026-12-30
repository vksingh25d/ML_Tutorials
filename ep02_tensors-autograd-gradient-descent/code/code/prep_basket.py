import pandas as pd

tx = pd.read_parquet("data/bronze/transactions.parquet")
ok = (tx.quantity > 0) & tx.unit_price.notna() & (tx.currency == "USD")
tx = tx[ok].assign(value=lambda d: d.quantity * d.unit_price)

basket = tx.groupby("order_id").agg(items=("quantity", "sum"), value=("value", "sum"))
basket = basket[basket["items"] <= 20]   # drop rare bulk orders
basket.to_parquet("data/basket.parquet")

print(f"Clean USD lines: {len(tx):,}")
print(f"Baskets:         {len(basket):,}")
print(basket.describe().loc[["mean", "std", "max"]].round(2).to_string())
print("Correlation items~value:", round(basket["items"].corr(basket["value"]), 3))
