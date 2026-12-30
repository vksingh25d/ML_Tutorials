import json
import torch
from torch import nn

model = None


def load(model_dir):                       # same network as Episode 7, rebuilt from weights
    state = torch.load(f"{model_dir}/churn_mlp_torch.pt")
    hidden = state["net.0.weight"].shape[0]
    net = nn.Sequential(nn.Linear(8, hidden), nn.ReLU(), nn.Dropout(0.1),
                        nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))
    net.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("net.")})
    return net.eval(), state["mean"], state["std"]


def handle(data, context):
    """TorchServe entry point: called with a batch of HTTP requests."""
    global model
    if model is None:                      # first call: load once
        model = load(context.system_properties["model_dir"])
    if data is None:
        return None
    net, mean, std = model
    bodies = [r.get("body") or r.get("data") for r in data]
    rows = [json.loads(b) if isinstance(b, (bytes, str)) else b for b in bodies]
    with torch.no_grad():
        x = torch.tensor([r["features"] for r in rows])
        probs = torch.sigmoid(net((x - mean) / std)).squeeze(-1)
    return [{"churn_prob": round(float(p), 3)} for p in probs]
