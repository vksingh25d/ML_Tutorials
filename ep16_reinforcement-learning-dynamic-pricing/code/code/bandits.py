import numpy as np
import pandas as pd
from pricing_env import PRICES, buy_prob

rng = np.random.default_rng(42)
list_price = pd.read_parquet("data/electronics_weekly.parquet").price.mean()
true_conv = 0.10 * buy_prob(PRICES)        # hidden from the agent
best = (PRICES * true_conv).max()
T, R = 100_000, 20             # shopper visits, repeated experiments


def run(choose):
    wins, pulls, rows = np.zeros((R, 5)), np.zeros((R, 5)), np.arange(R)
    regret = np.zeros(T)
    for t in range(T):
        k = choose(wins, pulls)
        wins[rows, k] += rng.random(R) < true_conv[k]   # did they buy?
        pulls[rows, k] += 1
        regret[t] = (best - PRICES[k] * true_conv[k]).mean()
    return pulls.mean(0), np.cumsum(regret) * list_price


def eps_greedy(wins, pulls, eps=0.1):
    explore = rng.random(R) < eps
    exploit = np.argmax(PRICES * wins / np.maximum(pulls, 1), 1)
    return np.where(explore, rng.integers(5, size=R), exploit)


def thompson(wins, pulls):
    belief = rng.beta(1 + wins, 1 + pulls - wins)    # plausible buy rates
    return np.argmax(PRICES * belief, 1)


curves = {}
for name, choose in [("epsilon-greedy", eps_greedy), ("Thompson", thompson)]:
    pulls, curves[name] = run(choose)
    share = " ".join(f"{p / T:4.0%}" for p in pulls)
    print(f"{name:14s} arm share [{share}]  lost ${curves[name][-1]:,.0f}")

rev = PRICES * true_conv * list_price
print("Truth $/visit:", " ".join(f"{x:.0%}=${r:.2f}" for x, r in zip(PRICES, rev)))
np.savez("data/bandit.npz", prices=PRICES, **curves)
