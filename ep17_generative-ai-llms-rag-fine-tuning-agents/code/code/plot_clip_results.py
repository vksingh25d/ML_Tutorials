"""Chart for the video: CLIP text-to-image search results (from clip_search.py)."""
import matplotlib.pyplot as plt
from PIL import Image

rows = [("a photo of a sneaker", "models/clip_sneaker.png"),
        ("a photo of a handbag", "models/clip_handbag.png")]
fig, axes = plt.subplots(len(rows), 1, figsize=(14, 5.6))
for ax, (query, path) in zip(axes, rows):
    ax.imshow(Image.open(path))
    ax.set_title(f'Query: "{query}"  ->  top-6 photos', color="#e5e7eb", fontsize=17, loc="left")
    ax.axis("off")
fig.tight_layout()
fig.savefig("template/episodes/ep17/charts/clip_results.png", dpi=110, transparent=True)
print("saved charts/clip_results.png")
