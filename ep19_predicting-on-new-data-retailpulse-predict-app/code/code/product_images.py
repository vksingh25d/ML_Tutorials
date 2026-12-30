"""Synthetic product photos (episode 13 contract: gold.product_images). 64x64 RGB, defects = scratches/cracks/dents."""
import numpy as np
from PIL import Image, ImageDraw

CATS = ["Electronics", "Fashion", "Home", "Beauty", "Grocery", "Sports", "Toys", "Books"]
COLORS = {"Electronics": (40, 44, 60), "Fashion": (200, 70, 90), "Home": (70, 140, 200), "Beauty": (230, 160, 190),
          "Grocery": (90, 170, 80), "Sports": (240, 150, 40), "Toys": (150, 90, 210), "Books": (150, 100, 60)}


def draw_product(rng, category, defect, size=64):
    bg = tuple(int(v) for v in rng.integers(215, 245, 3))
    im = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(im)
    col = tuple(int(np.clip(c + rng.integers(-25, 25), 0, 255)) for c in COLORS[category])
    cx, cy = size / 2 + rng.integers(-4, 5), size / 2 + rng.integers(-4, 5)
    r = rng.integers(16, 23)
    k = CATS.index(category)
    if k in (2, 5):
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
    elif k in (1, 6):
        d.polygon([(cx - r, cy - r / 2), (cx, cy - r), (cx + r, cy - r / 2), (cx + r * 0.7, cy + r), (cx - r * 0.7, cy + r)], fill=col)
    else:
        d.rounded_rectangle((cx - r * 0.75, cy - r, cx + r * 0.75, cy + r), radius=4, fill=col)
    if defect:
        kind = rng.integers(0, 3)
        dark = (int(rng.integers(0, 40)),) * 3 if sum(col) > 200 else (235, 235, 235)
        if kind == 0:
            for _ in range(rng.integers(1, 3)):
                a = rng.uniform(0, 2 * np.pi)
                x0, y0 = cx + rng.uniform(-r / 2, r / 2), cy + rng.uniform(-r / 2, r / 2)
                d.line((x0, y0, x0 + np.cos(a) * r, y0 + np.sin(a) * r), fill=dark, width=2)
        elif kind == 1:
            pts = [(cx + rng.uniform(-r / 2, r / 2), cy - r * 0.8)]
            for _ in range(4):
                pts.append((pts[-1][0] + rng.uniform(-5, 5), pts[-1][1] + r * 0.4))
            d.line(pts, fill=dark, width=2)
        else:
            dr = rng.integers(5, 9)
            ex, ey = cx + rng.uniform(-r / 2, r / 2), cy + rng.uniform(-r / 2, r / 2)
            d.ellipse((ex - dr, ey - dr, ex + dr, ey + dr), fill=bg)
    arr = np.asarray(im).astype(np.int16) + rng.normal(0, 4, (size, size, 3)).astype(np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
