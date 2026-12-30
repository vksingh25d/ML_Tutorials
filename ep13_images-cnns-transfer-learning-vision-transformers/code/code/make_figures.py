"""Charts and photo grids for the video (all from the real gold table and runs)."""
import sys

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
FONT = "../../../assets/fonts/Poppins-SemiBold.ttf"
BG, FG = (13, 17, 33), (241, 245, 249)


def tile(path, label, color, size=210):
    im = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    card = Image.new("RGB", (size, size + 40), BG)
    card.paste(im, (0, 0))
    d = ImageDraw.Draw(card)
    d.rectangle((0, size, size, size + 40), fill=color)
    d.text((size / 2, size + 20), label, font=ImageFont.truetype(FONT, 20), fill=(10, 10, 20), anchor="mm")
    return card


def grid(cards, cols, gap=14):
    w, h = cards[0].size
    rows = (len(cards) + cols - 1) // cols
    g = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), BG)
    for i, c in enumerate(cards):
        g.paste(c, ((i % cols) * (w + gap), (i // cols) * (h + gap)))
    return g


def samples():
    gold = pd.read_parquet("data/gold/product_images.parquet")
    lab = pd.read_csv("data/bronze/product_image_labels.csv").set_index("image_id")
    gold["defect_type"] = gold.image_id.map(lab.defect_type).fillna("")
    cards = []
    for cat in ["Electronics", "Fashion", "Home", "Beauty", "Grocery", "Sports", "Toys", "Books"]:
        ok = gold[(gold.category == cat) & (gold.defect_flag == 0) & (gold.split == "train")].iloc[0]
        cards.append(tile(ok.image_path, cat, (52, 211, 153)))
    for kind, cat in zip(["crack", "scratch", "dent", "stain", "chip", "crack", "stain", "dent"],
                         ["Electronics", "Fashion", "Home", "Beauty", "Grocery", "Sports", "Toys", "Books"]):
        bad = gold[(gold.category == cat) & (gold.defect_type == kind) & (gold.split == "train")].iloc[0]
        cards.append(tile(bad.image_path, f"DAMAGED: {kind}", (248, 113, 113)))
    grid(cards, 8).save("../assets/sample_photos.png")


def augmentations():
    import torch
    from torchvision.transforms import v2 as T
    torch.manual_seed(42)
    gold = pd.read_parquet("data/gold/product_images.parquet")
    path = gold[(gold.category == "Fashion") & (gold.defect_flag == 1)].image_path.iloc[0]
    img = Image.open(path).convert("RGB")
    aug = T.Compose([T.RandomHorizontalFlip(), T.RandomRotation(10, fill=230), T.ColorJitter(0.2, 0.2)])
    cards = [tile(path, "original", (34, 211, 238))]
    for i in range(7):
        a = aug(img)
        a.save(f"/tmp/aug_{i}.png")
        cards.append(tile(f"/tmp/aug_{i}.png", f"augmented #{i + 1}", (167, 139, 250)))
    grid(cards, 4).save("../assets/augmentations.png")


def gradcam():
    from matplotlib import colormaps
    gold = pd.read_parquet("data/gold/product_images.parquet")
    dmg = gold[(gold.split == "test") & (gold.defect_flag == 1)]
    df = dmg.groupby("category").head(1).iloc[:6]
    cams = {"PyTorch ResNet-18": np.load("results/gradcam_torch.npy"),
            "Keras EffNet-B0": np.load("results/gradcam_keras.npy")}
    jet = colormaps["jet"]
    cards = []
    for row, (label, col) in enumerate([("photo", (34, 211, 238)), ("PyTorch ResNet-18", (238, 76, 44)), ("Keras EffNet-B0", (255, 160, 0))]):
        for i, path in enumerate(df.image_path):
            im = Image.open(path).convert("RGB").resize((96, 96))
            if row:
                heat = (jet(cams[label][i])[..., :3] * 255).astype(np.uint8)
                im = Image.blend(im, Image.fromarray(heat), 0.45)
            im.save(f"/tmp/gc_{row}_{i}.png")
            cards.append(tile(f"/tmp/gc_{row}_{i}.png", label if row else df.category.iloc[i], col, size=200))
    grid(cards, 6).save("../assets/gradcam.png")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["samples", "augmentations"]:
        globals()[name]()
        print("saved", name)
