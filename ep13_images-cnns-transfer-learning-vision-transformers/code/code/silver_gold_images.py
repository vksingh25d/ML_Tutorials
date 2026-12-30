import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

BRONZE, GOLD = Path("data/bronze"), Path("data/gold")
labels = pd.read_csv(BRONZE / "product_image_labels.csv")
products = pd.read_parquet("data/silver/products.parquet")  # Ep 4
print(f"Bronze photos:      {len(labels):>6,}")

def inspect(image_id):                     # decode every file fully
    raw = (BRONZE / "product_images" / f"{image_id}.jpg").read_bytes()
    try:
        im = Image.open(io.BytesIO(raw)); im.load()
    except OSError:
        return None, None, 0
    return hashlib.md5(raw).hexdigest(), im.mode, min(im.size)

info = labels.image_id.map(inspect).tolist()
labels[["md5", "mode", "min_side"]] = info
bad = labels.md5.isna()
tiny = labels.min_side.between(1, 63)
dup = labels.md5.notna() & labels.duplicated("md5")
nolabel = labels.defect_flag.isna()
print(f"Corrupt files:      {bad.sum():>6,}")
print(f"Tiny thumbnails:    {tiny.sum():>6,}")
print(f"Exact duplicates:   {dup.sum():>6,}")
print(f"Missing QA label:   {nolabel.sum():>6,}")
silver = labels[~(bad | tiny | dup | nolabel)].copy()
print(f"Grayscale -> RGB:   {(silver['mode'] == 'L').sum():>6,}")

(GOLD / "images").mkdir(parents=True, exist_ok=True)
for iid in silver.image_id:                # one size, one colour space
    src = BRONZE / "product_images" / f"{iid}.jpg"
    im = Image.open(src).convert("RGB")
    im = im.resize((128, 128), Image.LANCZOS)
    im.save(GOLD / "images" / f"{iid}.jpg", quality=95)

gold = silver.merge(products[["sku_id", "category"]], on="sku_id")
gold["image_path"] = "data/gold/images/" + gold.image_id + ".jpg"
gold["defect_flag"] = gold.defect_flag.astype(int)
skus = np.random.default_rng(42).permutation(gold.sku_id.unique())
cut = np.split(skus, [int(0.7 * len(skus)), int(0.85 * len(skus))])
split_of = {s: name for name, part in zip(["train", "val", "test"], cut)
            for s in part}
gold["split"] = gold.sku_id.map(split_of)      # by SKU: no leakage
cols = ["sku_id", "image_id", "image_path", "category",
        "defect_flag", "split"]
gold[cols].to_parquet(GOLD / "product_images.parquet", index=False)

n_sku = gold.sku_id.nunique()
print(f"gold.product_images {len(gold):>6,} rows, {n_sku:,} SKUs")
print(f"Defect rate:        {gold.defect_flag.mean():>6.1%}")
print(gold.split.value_counts().to_string())
