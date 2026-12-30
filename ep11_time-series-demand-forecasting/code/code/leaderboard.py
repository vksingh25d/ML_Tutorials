from pathlib import Path
import numpy as np
import pandas as pd
from common import load_split, mape, wape

X, y, scale = load_split("test")
actual = y * scale
preds = {"baseline 4-week avg": X[:, -4:, 0].mean(axis=1) * scale,
         "baseline last year": X[:, 0, 0] * scale}
for f in sorted(Path("models").glob("pred_*.npy")):
    model, fw = f.stem[5:].rsplit("_", 1)      # pred_lstm_torch
    preds[f"{fw} {model}"] = np.load(f)

board = pd.DataFrame([(n, wape(actual, p), mape(actual, p))
                      for n, p in preds.items()],
                     columns=["model", "WAPE %", "MAPE %"])
board = board.sort_values("WAPE %").round(1)
board.to_csv("models/leaderboard.csv", index=False)
print(board.to_string(index=False))
