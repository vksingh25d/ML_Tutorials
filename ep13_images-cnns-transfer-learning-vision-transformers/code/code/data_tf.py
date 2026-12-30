import keras
import pandas as pd
import tensorflow as tf
from keras import layers

CATEGORIES = ["Electronics", "Fashion", "Home", "Beauty",
              "Grocery", "Sports", "Toys", "Books"]
AUTO = tf.data.AUTOTUNE
augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.03, fill_mode="constant",
                          fill_value=230.0),
    layers.RandomBrightness(0.2, value_range=(0, 255)),
    layers.RandomContrast(0.2)])

def load(path, size):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    return tf.image.resize(img, (size, size))   # float, 0-255

def dataset(split, size=96, batch=64):
    df = pd.read_parquet("data/gold/product_images.parquet")
    df = df[df.split == split]
    y = {"category": df.category.map(CATEGORIES.index).values,
         "defect": df.defect_flag.values.astype("float32")}
    paths = df.image_path.values
    ds = tf.data.Dataset.from_tensor_slices((paths, y))
    if split == "train":
        ds = ds.shuffle(len(df), seed=42)
    ds = ds.map(lambda p, y: (load(p, size), y),
                num_parallel_calls=AUTO).batch(batch)
    if split == "train":
        ds = ds.map(lambda x, y: (augment(x, training=True), y),
                    num_parallel_calls=AUTO)
    return ds.prefetch(AUTO)

if __name__ == "__main__":
    keras.utils.set_random_seed(42)
    train, val, test = (dataset(s) for s in ("train", "val", "test"))
    x, y = next(iter(train))
    cat, dfc = y["category"].numpy(), y["defect"].numpy()
    print("Batches:", len(train), len(val), len(test))
    print("x:", tuple(x.shape), x.dtype.name)
    print("y_category:", cat[:8].tolist())
    print("y_defect:  ", dfc[:8].tolist())
