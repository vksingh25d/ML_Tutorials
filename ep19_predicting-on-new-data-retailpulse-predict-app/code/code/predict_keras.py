"""TensorFlow / Keras side: same three questions, same contract."""

import keras
import tensorflow as tf
from pipeline import FEATURES

load = keras.saving.load_model
churn = load("models/churn_mlp_keras.keras")
sent = load("models/review_sentiment_keras.keras")
vision = load("models/product_vision_keras.keras")
# Keras keeps preprocessing INSIDE the model:
# Normalization (churn) and TextVectorization (reviews)


def churn_proba(gold):
    x = gold[FEATURES].to_numpy("float32")
    return churn.predict(x, verbose=0).ravel()


def review_proba(texts):
    x = tf.constant([str(t) for t in texts])[:, None]
    return sent.predict(x, verbose=0).ravel()


def defect_proba(images):  # N x 64 x 64 x 3, values 0-1
    return vision.predict(images, verbose=0).ravel()
