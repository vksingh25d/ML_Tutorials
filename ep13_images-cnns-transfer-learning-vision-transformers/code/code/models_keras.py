import keras
from keras import layers


def heads(h, n_cat=8):       # 1: category, 2: damaged?
    return {"category": layers.Dense(n_cat, name="category")(h),
            "defect": layers.Dense(1, activation="sigmoid",
                                   name="defect")(h)}


def block(x, filters):     # conv, normalise, activate, shrink
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return layers.MaxPooling2D()(x)


def product_cnn(size=96):
    inputs = keras.Input((size, size, 3))
    x = layers.Rescaling(1 / 255)(inputs)
    for f in (16, 32, 64, 128):
        x = block(x, f)
    h = layers.GlobalMaxPooling2D()(x)     # strongest signal
    return keras.Model(inputs, heads(h), name="product_cnn")


def product_efficientnet(size=96):
    inputs = keras.Input((size, size, 3))
    base = keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet",
        input_tensor=inputs)
    h = layers.GlobalAveragePooling2D()(base.output)
    h = layers.Dropout(0.2)(h)
    model = keras.Model(inputs, heads(h),
                        name="product_efficientnet")
    return model, base


@keras.saving.register_keras_serializable()
class AddPosition(layers.Layer):     # learned positions
    def build(self, shape):
        init = keras.initializers.RandomNormal(stddev=0.02)
        self.pos = self.add_weight(shape[1:], initializer=init)

    def call(self, x):
        return x + self.pos


def encoder_block(x, dim, n_heads=4):
    h = layers.LayerNormalization()(x)
    att = layers.MultiHeadAttention(n_heads, dim // n_heads,
                                    dropout=0.1)
    x = x + att(h, h)                            # self-attention
    h = layers.LayerNormalization()(x)
    h = layers.Dense(dim * 2, activation="gelu")(h)
    return x + layers.Dense(dim)(layers.Dropout(0.1)(h))


def tiny_vit(size=96, patch=16, dim=128, depth=4):
    inputs = keras.Input((size, size, 3))
    x = layers.Rescaling(1 / 255)(inputs)
    x = layers.Conv2D(dim, patch, strides=patch)(x)  # patches
    x = layers.Reshape(((size // patch) ** 2, dim))(x)
    x = AddPosition()(x)                               # + position
    for _ in range(depth):
        x = encoder_block(x, dim)
    x = layers.LayerNormalization()(x)
    h = layers.GlobalAveragePooling1D()(x)      # pool
    return keras.Model(inputs, heads(h), name="tiny_vit")
