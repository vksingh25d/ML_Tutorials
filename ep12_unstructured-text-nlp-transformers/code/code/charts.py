"""Charts for the video, drawn from the real metrics/data files written by the other scripts."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BG, FG, MUTED = "#070a1a", "#f1f5f9", "#94a3b8"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": FG, "axes.labelcolor": FG,
                     "xtick.color": FG, "ytick.color": FG, "axes.edgecolor": "#33416e", "font.size": 15})

m = {k: json.load(open(f"data/m_{k}.json")) for k in ["tfidf", "pt", "tf"]}
names = ["TF-IDF +\nLogReg", "DistilBERT PyTorch\n(6k train)", "DistilBERT Keras/TF\n(3k train)"]
fig, ax = plt.subplots(figsize=(12, 6.2))
x = range(3)
for off, key, col, lab in [(-0.2, "acc", "#22d3ee", "test set (familiar phrasing)"), (0.2, "new_acc", "#f472b6", "new phrasing")]:
    vals = [m[k][key] for k in m]
    bars = ax.bar([i + off for i in x], vals, 0.38, color=col, label=lab)
    ax.bar_label(bars, labels=[f"{v:.0%}" for v in vals], color=FG, fontsize=15, padding=4)
ax.set_xticks(list(x), names); ax.set_ylim(0, 1.12); ax.set_ylabel("accuracy")
ax.legend(frameon=False, loc="upper left", ncol=2); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Review sentiment: baseline vs fine-tuned Transformers", color=FG, fontsize=19, pad=14)
fig.tight_layout(); fig.savefig("../assets/model_compare.png", dpi=150)

chat = pd.read_parquet("data/silver/chat_topics.parquet")
tab = pd.crosstab(chat.topic, chat.intent)
fig, ax = plt.subplots(figsize=(12, 6.2))
ax.imshow(tab.values, cmap="magma", aspect="auto")
ax.set_xticks(range(tab.shape[1]), [c.replace("_", "\n") for c in tab.columns]); ax.set_yticks(range(tab.shape[0]), [f"topic {t}" for t in tab.index])
for (i, j), v in pd.DataFrame(tab.values).stack().items():
    ax.text(j, i, f"{v:,}", ha="center", va="center", color=FG if v < tab.values.max() * 0.6 else BG, fontsize=13)
ax.set_xlabel("true intent (hidden from the model)"); ax.set_title("Topics found by embeddings + KMeans", color=FG, fontsize=19, pad=14)
fig.tight_layout(); fig.savefig("../assets/topics_vs_intent.png", dpi=150)
print("charts written")
