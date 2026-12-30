import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

s = pd.read_parquet("data/usd_log_amount_sample.parquet")
lo, hi = s.lo.iloc[0], s.hi.iloc[0]
inside = s.log_amt.between(lo, hi)
bg, fg, grid = "#0d1121", "#f1f5f9", "#33416e"
plt.rcParams.update({"font.size": 15, "text.color": fg, "axes.labelcolor": fg,
                     "xtick.color": fg, "ytick.color": fg, "axes.edgecolor": grid})
fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=150)
fig.patch.set_facecolor(bg)
ax.set_facecolor(bg)
bins = np.linspace(s.log_amt.min(), s.log_amt.max(), 90)
ax.hist(s.log_amt[inside], bins, color="#22d3ee", label="kept as normal")
ax.hist(s.log_amt[~inside], bins, color="#f87171",
        label=f"flagged is_outlier ({(~inside).sum():,})")
for x, name in [(lo, "lower fence"), (hi, "upper fence")]:
    ax.axvline(x, color="#facc15", ls="--", lw=2.5)
    ax.text(x, ax.get_ylim()[1] * 0.5, f" {name}\n ${10 ** x:,.2f}", color="#facc15")
ax.set_yscale("log")
ax.set_xticks([-1, 0, 1, 2, 3], ["$0.10", "$1", "$10", "$100", "$1,000"])
ax.set_xlabel("order-line amount in USD (log scale)")
ax.set_ylabel("order lines (10% sample)")
ax.set_title("USD market: IQR fences on the log scale", fontsize=19, pad=14)
ax.grid(color=grid, alpha=0.6)
ax.legend(facecolor=bg, edgecolor=grid, loc="upper center",
          bbox_to_anchor=(0.5, -0.16), ncol=2)
fig.savefig("../assets/outlier_fences.png", facecolor=bg, bbox_inches="tight")
print(f"fences: ${10 ** lo:,.2f} .. ${10 ** hi:,.2f}; sample flagged {(~inside).sum():,}")
