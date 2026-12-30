import numpy as np
import pandas as pd
import torch
import keras
from pricing_env import PricingEnv
from ppo_common import rollout, advantages
import ppo_torch as PT
import ppo_keras as PK

weekly = pd.read_parquet("data/electronics_weekly.parquet")
base, list_price = weekly.units.mean(), weekly.price.mean()


def train(name, act, update, max_step=1, iters=150):
    env = PricingEnv(base, list_price, n_envs=256, seed=42, max_step=max_step)
    curve = []
    for it in range(1, iters + 1):
        batch = advantages(rollout(env, act))
        update(batch)
        curve.append(batch["r"].reshape(12, -1).sum(0).mean() * env.money)
        if it in (1, 10, 25, 50, 100, 150):
            print(f"{name:8s} iter {it:3d}  revenue/season ${curve[-1]:,.0f}")
    return np.array(curve)


net_t = PT.PolicyTorch()
opt_t = torch.optim.Adam(net_t.parameters(), lr=1e-3)
curve_t = train("PyTorch", net_t.act, lambda b: PT.ppo_update(net_t, opt_t, b))
torch.save(net_t.state_dict(), "models/pricing_ppo_torch.pt")

net_k = PK.PolicyKeras()
opt_k = keras.optimizers.Adam(1e-3)
curve_k = train("Keras", net_k.act, PK.make_update(net_k, opt_k))
net_k.actor.save("models/pricing_ppo_keras.keras")

net_u = PT.PolicyTorch()                     # same PPO, no step limit
opt_u = torch.optim.Adam(net_u.parameters(), lr=1e-3)
train("NoLimit", net_u.act, lambda b: PT.ppo_update(net_u, opt_u, b), max_step=4)
torch.save(net_u.state_dict(), "models/pricing_ppo_nolimit.pt")
np.savez("data/curves.npz", torch=curve_t, keras=curve_k)
