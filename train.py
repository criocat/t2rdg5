"""Prepare labeled groups and fit LambdaRank models on past snapshots."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np

from model import COLUMNS, TOTAL_TREES, matrix
from schema import DTYPE, starts

TRAIN_LIMIT = 100


def read_day(day):
    """Files hold whole queries. Fixed group order makes training deterministic."""
    files = sorted(Path(f"artifacts/day{day}").glob("*.bin"))
    if not files:
        raise FileNotFoundError(f"Missing features for day {day}")
    return np.concatenate([np.fromfile(p, DTYPE) for p in files])


def training_rows(day):
    rows = read_day(day)
    # Truncate first. A positive below the training limit supplies no gradient.
    rows = rows[rows["x"][:, 0] < TRAIN_LIMIT]
    offsets = starts(rows)
    useful = np.add.reduceat(rows["label"], offsets) > 0
    return rows[np.repeat(useful, np.diff(np.append(offsets, len(rows))))]


def train(days, prefix):
    labels, groups, matrices = [], [], []
    for day in days:
        rows = training_rows(day)
        matrices.append(matrix(rows, day))
        labels.append(rows["label"].copy())
        groups.append(np.diff(np.append(starts(rows), len(rows))))
        print(day, matrices[-1].shape, flush=True)
        del rows
    x = np.vstack(matrices)
    del matrices
    groups = np.concatenate(groups)
    print(f"Training {prefix} on {len(groups)} groups", flush=True)
    dataset = lgb.Dataset(
        x, label=np.concatenate(labels), feature_name=COLUMNS, group=groups
    )
    params = {
        "objective": "lambdarank",
        "num_threads": 6,
        "deterministic": True,
        "force_col_wise": True,
        "learning_rate": 0.055,
        "num_leaves": 31,
        "min_data_in_leaf": 150,
        "lambda_l2": 2,
        "verbosity": -1,
        "feature_fraction": 0.55,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "seed": 42,
    }
    model = lgb.train(params, dataset, num_boost_round=TOTAL_TREES)
    model.save_model(f"artifacts/{prefix}_unique.txt")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.validate:
        train(range(2, 15), prefix="validation")
    else:
        train(range(1, 15), prefix="final")
