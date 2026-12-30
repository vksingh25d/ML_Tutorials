import sys

import keras
import numpy as np
import pandas as pd
import torch

sys.path.append("../../..")  # template root
from retailpulse.image_gen import render_photo
from data_torch import CATEGORIES, transforms
from models_torch import ProductResNet

# 8 brand-new vendor uploads for new SKUs: never seen in training
new = pd.DataFrame({"sku_id": range(9001, 9009),
                    "listed_as": ["Electronics", "Fashion", "Home", "Books",
                                  "Grocery", "Sports", "Toys", "Books"]})
truth = [("Electronics", None), ("Fashion", "stain"), ("Home", None),
         ("Electronics", None), ("Grocery", "crack"), ("Sports", None),
         ("Toys", None), ("Books", "chip")]      # unknown to the models
photos = [render_photo(c, d, seed=2026 + i) for i, (c, d) in enumerate(truth)]

torch_model = ProductResNet(pretrained=False)
torch_model.load_state_dict(torch.load("models/product_vision_torch.pt"))
torch_model.eval()
with torch.no_grad():
    x = torch.stack([transforms(False, 96)(p) for p in photos])
    cat, defect = torch_model(x)

keras_model = keras.models.load_model("models/product_vision_keras.keras")
batch = np.stack([np.asarray(p.resize((96, 96)), "float32") for p in photos])
k_out = keras_model(batch)

new["predicted"] = [CATEGORIES[i] for i in cat.argmax(1)]
new["p_dmg_torch"] = defect.sigmoid().numpy().round(2)
new["p_dmg_keras"] = np.asarray(k_out["defect"]).ravel().round(2)
damaged = (new.p_dmg_torch + new.p_dmg_keras) / 2 > 0.5
new["action"] = np.select([damaged, new.predicted != new.listed_as],
                          ["HOLD: damaged", "FIX: wrong photo"], "publish")
print(new.to_string(index=False))
