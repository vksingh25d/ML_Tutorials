import numpy as np
import pandas as pd
import torch
import keras
from pricing_env import PricingEnv, PRICES
import ppo_torch as PT
import ppo_keras as PK

weekly = pd.read_parquet("data/electronics_weekly.parquet")
base, list_price = weekly.units.mean(), weekly.price.mean()

net_t, net_u, net_k = PT.PolicyTorch(), PT.PolicyTorch(), PK.PolicyKeras()
net_t.load_state_dict(torch.load("models/pricing_ppo_torch.pt"))
net_u.load_state_dict(torch.load("models/pricing_ppo_nolimit.pt"))
net_k.actor = keras.models.load_model("models/pricing_ppo_keras.keras")


def fixed(level):              # walk to one price, one step per week
    gap = np.abs(np.arange(5) - level)
    return lambda obs, mask: np.argmin(np.where(mask, gap, 99), 1)


def greedy(net):
    return lambda obs, mask: net.act(obs, mask, greedy=True)[0]


def play(policy, max_step=1):          # 2,000 new seasons, unseen seed
    env = PricingEnv(base, list_price, n_envs=2000, seed=7, max_step=max_step)
    obs, done, rev, levels = env.reset(), False, 0, [env.level]
    while not done:
        a = policy(obs, env.mask())
        obs, r, done = env.step(a)
        rev, levels = rev + r, levels + [a]
    jumps = (np.abs(np.diff(levels, axis=0)) > 1).sum(0).mean()
    sold = 1 - env.stock.mean() / env.stock0
    return rev.mean() * env.money, sold, jumps, np.array(levels)


rows = [("List price (today)", fixed(3)), ("Bandit price -10%", fixed(2)),
        ("PPO PyTorch", greedy(net_t)), ("PPO Keras", greedy(net_k))]
results = {name: play(p) for name, p in rows}
results["PPO no safety limit"] = play(greedy(net_u), max_step=4)
today = results["List price (today)"][0]
for name, (rev, sold, jumps, _) in results.items():
    print(f"{name:20s} ${rev:>10,.0f}  {rev / today - 1:+6.1%}  "
          f"sold {sold:4.0%}  big jumps {jumps:.2f}")

season = results["PPO PyTorch"][3][1:, 0]
print("PPO season prices:", " ".join(f"{PRICES[a]:.0%}" for a in season))
np.savez("data/eval.npz", names=list(results), season=season,
         revenue=[v[0] for v in results.values()])
