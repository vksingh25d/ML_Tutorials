"""RetailPulse pricing environment: one Electronics holiday season."""
import numpy as np
from scipy.stats import norm

PRICES = np.array([0.7, 0.8, 0.9, 1.0, 1.1])     # x list price
HOLIDAY = np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1])  # wks 41-52
WEEKS = len(HOLIDAY)


def buy_prob(p, mu=0.064, sigma=0.1):   # hidden willingness to pay
    return norm.sf((np.log(p) - mu) / sigma)


class PricingEnv:
    def __init__(self, base, list_price, n_envs=256, seed=42, max_step=1):
        self.base, self.n, self.max_step = base, n_envs, max_step
        self.rng = np.random.default_rng(seed)
        self.lift = np.where(HOLIDAY == 1, 1.6, 1.0)     # holiday demand
        self.stock0 = 1.25 * base * self.lift.sum()      # season buy
        self.money = self.stock0 * list_price            # stock value $
        self.resp = buy_prob(PRICES) / buy_prob(1.0)     # demand vs list

    def reset(self):
        self.week = 0
        self.stock = np.full(self.n, self.stock0)
        self.level = np.full(self.n, 3)                  # start at list
        self.shock = self.rng.lognormal(0, 0.25, self.n)  # market mood
        self.ratio = np.ones(self.n)
        return self.obs()

    def obs(self):
        w = min(self.week, WEEKS - 1)
        forecast = self.base * self.lift[w:].sum()       # episode 11
        nxt = HOLIDAY[w + 1] if w + 1 < WEEKS else 0
        return np.stack([np.full(self.n, 1 - self.week / WEEKS),
                         self.stock / self.stock0,
                         self.stock / forecast,
                         np.full(self.n, HOLIDAY[w]), np.full(self.n, nxt),
                         self.level / 4, self.ratio], 1).astype(np.float32)

    def mask(self):          # safety: allowed prices this week
        lv = np.arange(len(PRICES))
        return np.abs(lv[None] - self.level[:, None]) <= self.max_step

    def step(self, a):
        expect = self.base * self.lift[self.week] * self.resp[a]
        sold = np.minimum(self.rng.poisson(expect * self.shock), self.stock)
        self.stock = self.stock - sold
        self.ratio = sold / expect
        self.level = a
        self.week += 1
        reward = PRICES[a] * sold / self.stock0          # revenue share
        return self.obs(), reward.astype(np.float32), self.week == WEEKS
