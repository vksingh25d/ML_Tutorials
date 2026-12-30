import numpy as np
import torch
import torch.nn.functional as F

from data_torch import ProductImages
from models_torch import ProductResNet

model = ProductResNet(pretrained=False)
state = torch.load("models/product_vision_torch.pt")
model.load_state_dict(state)
model.eval()
maps = {}
def keep_maps(module, inputs, out):       # forward hook
    maps["a"] = out
model.backbone.layer4.register_forward_hook(keep_maps)

test = ProductImages("test", size=96)
dmg = test.df[test.df.defect_flag == 1]
rows = dmg.groupby("category").head(1).index[:6]   # 6 damaged
x = torch.stack([test[i][0] for i in rows])

category, defect = model(x)                     # forward pass
grads = torch.autograd.grad(defect.sum(), maps["a"])[0]
weights = grads.mean(dim=(2, 3), keepdim=True)  # per feature map
cam = F.relu((weights * maps["a"]).sum(1))      # weighted sum
cam = F.interpolate(cam[:, None], size=96, mode="bilinear")[:, 0]
cam = cam / cam.amax(dim=(1, 2), keepdim=True)  # scale to 0-1

np.save("results/gradcam_torch.npy", cam.detach().numpy())
print("heatmaps:", tuple(cam.shape))
for i, p in zip(rows, defect.sigmoid()):
    print(f"{test.df.image_id[i]}  {test.df.category[i]:<11}"
          f"  P(damaged) {p:.2f}")
