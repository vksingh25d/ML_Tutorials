"""Images: hold damaged product photos before they go live."""

import matplotlib
import numpy as np
import pandas as pd
import predict_keras as tf_side
import predict_torch as pt_side
from PIL import Image

LAND = "data/landing/2025-01-07"
imgs = pd.read_csv(f"{LAND}/images.csv")
X = np.stack(
    [
        np.asarray(Image.open(p), dtype="float32") / 255
        for p in imgs.image_path
    ]
)
imgs["p_torch"] = pt_side.defect_proba(X)
imgs["p_keras"] = tf_side.defect_proba(X)
imgs["p_defect"] = imgs[["p_torch", "p_keras"]].mean(axis=1)
imgs["flag"] = imgs.p_defect >= 0.5
imgs.to_parquet("data/gold/image_predictions.parquet", index=False)

qc = pd.read_csv(f"{LAND}/_qc_truth.csv")  # warehouse check, next week
m = imgs.merge(qc, on="sku_id")
print(f"Photos scored: {len(m)} | held for QC: {m.flag.sum()}")
print(
    f"Real defects caught: {(m.flag & (m.defect_qc == 1)).sum()}"
    f" of {m.defect_qc.sum()}"
)
print(f"False alarms: {(m.flag & (m.defect_qc == 0)).sum()}")
agree = ((m.p_torch > 0.5) == (m.p_keras > 0.5)).mean()
print(f"Frameworks agree: {agree:.1%}")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

show = pd.concat(
    [m.nlargest(6, "p_defect"), m.nsmallest(6, "p_defect")]
)
fig, axes = plt.subplots(2, 6, figsize=(15, 6), facecolor="#0b1222")
for ax, r in zip(axes.flat, show.itertuples()):
    ax.imshow(
        Image.open(r.image_path).resize((256, 256), Image.NEAREST)
    )
    color = "#ff5c7a" if r.flag else "#3ddc97"
    ax.set_title(
        f"SKU {r.sku_id}  p={r.p_defect:.2f}", color=color, fontsize=14
    )
    ax.axis("off")
fig.text(
    0.01,
    0.73,
    "HOLD",
    color="#ff5c7a",
    fontsize=18,
    rotation=90,
    weight="bold",
)
fig.text(
    0.01,
    0.25,
    "PUBLISH",
    color="#3ddc97",
    fontsize=18,
    rotation=90,
    weight="bold",
)
fig.tight_layout(rect=(0.03, 0, 1, 1))
fig.savefig(
    "../assets/image_predictions.png",
    dpi=110,
    facecolor=fig.get_facecolor(),
)
