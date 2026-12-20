"""Query-level metrics independent of the model."""

from math import log2

import numpy as np

from schema import starts

DISCOUNT = tuple(1 / log2(i + 2) for i in range(10))


def metrics(ranked, relevant):
    """Use the complete target set, including items missed by retrieval."""
    if not relevant:
        raise ValueError("Metrics require a nonempty target set")
    if len(set(ranked)) != len(ranked):
        raise ValueError("Duplicate recommendation")
    dcg = sum(w for item, w in zip(ranked, DISCOUNT) if item in relevant)
    ideal = sum(DISCOUNT[: len(relevant)])
    return dcg / ideal, len(relevant.intersection(ranked[:100])) / len(relevant)


def query_metrics(rows, scores, offsets=None):
    """Compute NDCG and recall using all targets, including retrieval misses."""
    start = starts(rows) if offsets is None else offsets
    sizes = np.diff(np.append(start, len(rows)))
    groups = np.repeat(np.arange(len(start)), sizes)
    order = np.lexsort((-scores, groups))
    rank = np.arange(len(order)) - start[groups]
    gain = np.append(DISCOUNT, 0)[np.minimum(rank, 10)] * rows["label"][order]
    total = rows["total"][start]
    ideal = np.cumsum(DISCOUNT)[np.minimum(total, 10) - 1]
    ndcg = np.add.reduceat(gain, start) / ideal
    recall = np.add.reduceat(rows["label"], start) / total
    return ndcg, recall
