import numpy as np
import torch
import keras
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

torch.manual_seed(42)
(_, _), (x, y) = keras.datasets.fashion_mnist.load_data()   # product photos (Ep 13)
classes = ["T-shirt", "trouser", "pullover", "dress", "coat",
           "sandal", "shirt", "sneaker", "bag", "ankle boot"]
idx = np.random.default_rng(42).choice(len(x), 1000, replace=False)
photos = [Image.fromarray(255 - x[i]).convert("RGB") for i in idx]   # white background
labels = y[idx]

clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")     # text + image towers
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
with torch.no_grad():
    img = clip.get_image_features(**proc(images=photos, return_tensors="pt")).pooler_output
    txt = clip.get_text_features(**proc(text=[f"a photo of a {c}" for c in classes],
                                        return_tensors="pt", padding=True)).pooler_output
img = torch.nn.functional.normalize(img, dim=-1)
txt = torch.nn.functional.normalize(txt, dim=-1)

# 1) Zero-shot: label photos with NO training, just by comparing to sentences
pred = (img @ txt.T).argmax(-1).numpy()
print(f"Zero-shot accuracy on 1,000 product photos: {(pred == labels).mean():.1%}")

# 2) Text -> image search: shoppers describe, CLIP finds the photo
for query in ["a photo of a sneaker", "a photo of a handbag"]:
    with torch.no_grad():
        q = clip.get_text_features(**proc(text=[query], return_tensors="pt")).pooler_output
    top = (img @ torch.nn.functional.normalize(q, dim=-1).T)[:, 0].topk(6).indices.numpy()
    print(f"{query!r:26s} -> top-6 labels: {[classes[labels[i]] for i in top]}")
    strip = np.hstack([np.array(photos[i].resize((112, 112))) for i in top])
    Image.fromarray(strip).save(f"models/clip_{query.split()[-1]}.png")
