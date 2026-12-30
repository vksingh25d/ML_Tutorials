import keras
from keras import layers
keras.utils.set_random_seed(42)

# Sequential API: a straight stack of layers
seq = keras.Sequential([
    keras.Input(shape=(8,)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(1, activation="sigmoid"),
], name="churn_sequential")

# Functional API: call layers on tensors, wire a graph
inputs = keras.Input(shape=(8,), name="features")
x = layers.Dense(64, activation="relu")(inputs)
x = layers.Dropout(0.2)(x)
x = layers.Dense(32, activation="relu")(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)
func = keras.Model(inputs, outputs, name="churn_functional")

func.summary(line_length=62)
print("Sequential params:", seq.count_params())
print("Functional params:", func.count_params())
