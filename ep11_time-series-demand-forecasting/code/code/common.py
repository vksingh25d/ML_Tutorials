"""Shared settings and helpers for Episode 11 (demand forecasting)."""
import datetime as dt

import numpy as np

SEED = 42
LOOKBACK = 52          # the model sees one full year of weekly history
FEATURES = ["units", "promo_flag", "holiday_flag", "price_rel", "woy_sin", "woy_cos"]
GOLD = "data/gold/store_sku_weekly.parquet"
KEY = ["store_id", "sku_id"]
EASTER = {2021: "04-04", 2022: "04-17", 2023: "04-09", 2024: "03-31", 2025: "04-20"}


def holiday_lifts(year):
    """Week-start (Monday) -> demand lift for RetailPulse's global retail calendar."""
    def monday(d):
        return d - dt.timedelta(days=d.weekday())
    nov1 = dt.date(year, 11, 1)
    black_friday = nov1 + dt.timedelta(days=(3 - nov1.weekday()) % 7 + 21 + 1)
    days = {dt.date(year, 1, 1): 1.30, dt.date(year, 2, 14): 1.15,
            dt.date.fromisoformat(f"{year}-{EASTER[year]}"): 1.25, dt.date(year, 7, 15): 1.35,
            black_friday: 1.90, dt.date(year, 12, 18): 1.45, dt.date(year, 12, 24): 1.60}
    return {monday(d): lift for d, lift in days.items()}


def holiday_flag(week):
    d = week.date() if hasattr(week, "date") else week
    return int(d in holiday_lifts(d.year) or d in holiday_lifts(d.year + 1))


def wape(actual, pred):
    """Weighted absolute percentage error: total error / total units."""
    return float(100 * np.abs(actual - pred).sum() / actual.sum())


def mape(actual, pred):
    """Mean absolute percentage error (weeks with zero sales skipped)."""
    m = actual > 0
    return float(100 * np.mean(np.abs(actual[m] - pred[m]) / actual[m]))


def add_features(gold, stats):
    """Scale units per series and add price + season features (stats come from TRAIN weeks only)."""
    gold = gold.join(stats, on=KEY)
    gold["units"] = gold.units / gold.scale
    gold["price_rel"] = gold.price / gold.list_price
    woy = gold.week.dt.isocalendar().week.to_numpy()
    gold["woy_sin"], gold["woy_cos"] = np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52)
    return gold


def load_split(name, path="data/gold/windows.npz"):
    z = np.load(path)
    return z[f"X_{name}"], z[f"y_{name}"], z[f"scale_{name}"]
