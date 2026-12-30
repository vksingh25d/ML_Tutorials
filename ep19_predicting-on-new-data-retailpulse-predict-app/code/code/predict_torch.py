"""PyTorch side: load models once, score NEW rows."""

import torch
from models_def import ChurnMLP, DefectCNN, SentimentBag, encode
from pipeline import FEATURES


def _load(name):
    return torch.load(f"models/{name}.pt", weights_only=False)


ck = _load("churn_mlp_torch")
churn = ChurnMLP(len(FEATURES))
churn.load_state_dict(ck["state_dict"])
sk = _load("review_sentiment_torch")
sent = SentimentBag(len(sk["vocab"]))
sent.load_state_dict(sk["state_dict"])
vision = DefectCNN()
vision.load_state_dict(_load("product_vision_torch")["state_dict"])
for m in (churn, sent, vision):
    m.eval()  # inference mode: no dropout


@torch.no_grad()
def churn_proba(gold):
    x = gold[FEATURES].to_numpy("float32")
    x = (x - ck["mean"]) / ck["std"]  # same scaling as training
    return torch.sigmoid(churn(torch.tensor(x))).numpy()


@torch.no_grad()
def review_proba(texts):
    return torch.sigmoid(sent(*encode(texts, sk["vocab"]))).numpy()


@torch.no_grad()
def defect_proba(images):  # N x 64 x 64 x 3, values 0-1
    x = torch.tensor(images).permute(0, 3, 1, 2)
    return torch.sigmoid(vision(x)).numpy()
