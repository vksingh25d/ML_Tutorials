"""Recreate the upstream contracts this episode starts from (Episodes 1, 3, 4): Bronze tables, silver.products, Bronze product photos."""
import sys
from pathlib import Path

import pandas as pd

sys.path.append("../../..")  # template root
from retailpulse.data_gen import generate
from retailpulse.image_gen import generate_images

bronze = generate("data/bronze", lines=200_000)            # same seed-42 catalog as Episode 1
products = pd.read_parquet(bronze / "products.parquet").drop_duplicates("sku_id")
Path("data/silver").mkdir(parents=True, exist_ok=True)
products.to_parquet("data/silver/products.parquet", index=False)   # silver.products (Episode 4 contract)
generate_images(bronze, n_images=12_000, products=products)        # 12k photos ~ the 60M-image estate
print("SKUs:", len(products), "| photos:", len(list((bronze / "product_images").glob("*.jpg"))))
