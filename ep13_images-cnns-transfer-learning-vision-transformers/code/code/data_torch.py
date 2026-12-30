import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

CATEGORIES = ["Electronics", "Fashion", "Home", "Beauty",
              "Grocery", "Sports", "Toys", "Books"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def transforms(train, size):
    aug = [T.RandomHorizontalFlip(),
           T.RandomRotation(10, fill=230),
           T.ColorJitter(0.2, 0.2)] if train else []
    return T.Compose([T.ToImage(), T.Resize(size), *aug,
                      T.ToDtype(torch.float32, scale=True),
                      T.Normalize(MEAN, STD)])   # ImageNet stats

class ProductImages(Dataset):
    def __init__(self, split, size=96):
        df = pd.read_parquet("data/gold/product_images.parquet")
        self.df = df[df.split == split].reset_index(drop=True)
        self.tf = transforms(split == "train", size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        x = self.tf(Image.open(row.image_path))
        y_cat = CATEGORIES.index(row.category)
        return x, y_cat, float(row.defect_flag)

def loaders(size=96, batch=64):
    return [DataLoader(ProductImages(s, size), batch_size=batch,
                       shuffle=s == "train", num_workers=2)
            for s in ("train", "val", "test")]

if __name__ == "__main__":
    torch.manual_seed(42)
    train, val, test = loaders()
    x, y_cat, y_def = next(iter(train))
    print("Batches:", len(train), len(val), len(test))
    print("x:", tuple(x.shape), x.dtype)
    print("y_category:", y_cat[:8].tolist())
    print("y_defect:  ", y_def[:8].tolist())
