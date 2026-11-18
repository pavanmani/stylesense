"""Recommendation metrics.

All functions take
    recs:  dict customer -> ranked list of item ids (best first)
    truth: dict customer -> set of item ids actually bought in the test period
and average over the customers present in `truth`.
"""
import numpy as np


def precision_at_k(recs, truth, k=12):
    return float(np.mean([len(set(recs.get(u, [])[:k]) & t) / k for u, t in truth.items()]))


def recall_at_k(recs, truth, k=12):
    return float(np.mean([len(set(recs.get(u, [])[:k]) & t) / len(t) for u, t in truth.items()]))


def hit_rate_at_k(recs, truth, k=12):
    """Share of customers with at least one correct item in their top k."""
    return float(np.mean([bool(set(recs.get(u, [])[:k]) & t) for u, t in truth.items()]))


def apk(actual: set, predicted: list, k=12):
    """Average precision at k for one customer (the Kaggle competition's definition)."""
    if not actual:
        return 0.0
    score, hits = 0.0, 0
    for i, p in enumerate(predicted[:k]):
        if p in actual and p not in predicted[:i]:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(actual), k)


def map_at_k(recs, truth, k=12):
    return float(np.mean([apk(t, recs.get(u, []), k) for u, t in truth.items()]))


def coverage(recs, n_items, k=12):
    """Share of the catalogue that appears in at least one recommendation list."""
    shown = set()
    for r in recs.values():
        shown.update(r[:k])
    return len(shown) / n_items


def evaluate(name, recs, truth, n_items, k=12):
    return {
        "model": name,
        f"precision@{k}": precision_at_k(recs, truth, k),
        f"recall@{k}": recall_at_k(recs, truth, k),
        f"map@{k}": map_at_k(recs, truth, k),
        f"hit_rate@{k}": hit_rate_at_k(recs, truth, k),
        "coverage": coverage(recs, n_items, k),
    }


def category_consistency(neighbours: np.ndarray, labels: np.ndarray) -> float:
    """Share of each item's neighbours that have the same label (e.g. product type).

    neighbours: (n_items, k) array of neighbour row numbers, the item itself excluded.
    """
    return float((labels[neighbours] == labels[:, None]).mean())
