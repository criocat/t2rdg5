"""Repeat the three non-overlapping validation windows after run.sh."""

import numpy as np

from evaluation import query_metrics
from model import Ranker
from train import read_day, train


def evaluate_window(oldest):
    # At t = -oldest days, labels for day oldest + 1 have just matured.
    ranker = Ranker(train(range(oldest + 1, 15), prefix=f"window{oldest}"))
    results = []
    for day in range(oldest, oldest - 3, -1):
        rows = read_day(day)
        selected, offsets, scores = ranker.rank(rows, day)
        results.append(np.column_stack(query_metrics(selected, scores, offsets)))
        del rows, selected
    return np.vstack(results)


def report(name, scores):
    ndcg, recall = scores.mean(axis=0)
    print(
        f"{name} queries={len(scores)} NDCG@10={ndcg:.6f} Recall@100={recall:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    windows = []
    for oldest in (9, 6, 3):
        scores = evaluate_window(oldest)
        report(f"Days {oldest}–{oldest - 2}", scores)
        windows.append(scores)
    report("All windows", np.vstack(windows))
