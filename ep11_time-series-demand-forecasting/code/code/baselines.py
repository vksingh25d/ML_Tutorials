from common import load_split, mape, wape

X, y, scale = load_split("test")
actual = y * scale                          # back to real units

forecasts = {
    "naive (last week)":   X[:, -1, 0],
    "seasonal naive (52)": X[:, 0, 0],      # same week last year
    "moving avg (4 wks)":  X[:, -4:, 0].mean(axis=1),
}
print(f"{'baseline':22s} {'MAPE':>7s} {'WAPE':>7s}")
for name, f in forecasts.items():
    pred = f * scale
    print(f"{name:22s} {mape(actual, pred):6.1f}% {wape(actual, pred):6.1f}%")
