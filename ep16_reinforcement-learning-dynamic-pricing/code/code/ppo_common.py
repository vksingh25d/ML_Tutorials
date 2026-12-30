"""Framework-free PPO pieces: collect a season, then score each action."""
import numpy as np


def rollout(env, act):
    """Play one full season in every parallel env."""
    keys = ("obs", "mask", "a", "logp", "v", "r")
    buf = {k: [] for k in keys}
    obs, done = env.reset(), False
    while not done:
        mask = env.mask()
        a, logp, v = act(obs, mask)
        nxt, r, done = env.step(a)
        for k, x in zip(keys, (obs, mask, a, logp, v, r)):
            buf[k].append(x)
        obs = nxt
    return {k: np.array(x) for k, x in buf.items()}   # [weeks, envs, ...]


def advantages(b, lam=0.95):
    """GAE: how much better each action was than the critic expected."""
    r, v = b["r"], b["v"]
    adv, last = np.zeros_like(r), 0.0
    for t in reversed(range(len(r))):
        nv = v[t + 1] if t + 1 < len(r) else 0.0
        last = r[t] + nv - v[t] + lam * last
        adv[t] = last
    flat = {k: x.reshape(-1, *x.shape[2:]) for k, x in b.items()}
    flat["ret"] = (adv + v).reshape(-1).astype(np.float32)
    a = adv.reshape(-1)
    flat["adv"] = ((a - a.mean()) / (a.std() + 1e-8)).astype(np.float32)
    flat["logp"] = flat["logp"].astype(np.float32)
    return flat
