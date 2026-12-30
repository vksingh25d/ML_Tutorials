import numpy as np


def recall_ndcg(recs, targets, k=10):
    """Recall@K: share of the new SKUs we found. NDCG@K: same, but hits near the top count more."""
    disc = 1 / np.log2(np.arange(2, k + 2))           # rank 1 -> 1.0, rank 2 -> 0.63, rank 10 -> 0.29
    recall, ndcg = [], []
    for row, t in zip(recs[:, :k], targets):
        hits = np.array([r in t for r in row], dtype=float)
        recall.append(hits.sum() / len(t))
        ndcg.append((hits * disc).sum() / disc[:min(len(t), k)].sum())   # divide by the perfect order
    return float(np.mean(recall)), float(np.mean(ndcg))


if __name__ == "__main__":
    bought = [{42, 7}]                                   # what the shopper really engaged with next
    early = np.array([[42, 7, 3, 9, 11]])                # both hits at the top
    late = np.array([[3, 9, 11, 42, 7]])                 # same hits, at ranks 4 and 5
    print("hits at ranks 1-2: Recall@5 %.2f  NDCG@5 %.2f" % recall_ndcg(early, bought, k=5))
    print("hits at ranks 4-5: Recall@5 %.2f  NDCG@5 %.2f" % recall_ndcg(late, bought, k=5))
