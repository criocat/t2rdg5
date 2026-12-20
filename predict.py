"""Stream whole query groups from retrieval, score them and export both CSVs."""

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import numpy as np

from model import Ranker
from schema import DTYPE, starts


def batches(stream, batch_rows=150_000):
    """Keep the last query until the next boundary or EOF."""
    tail = np.empty(0, dtype=DTYPE)
    while True:
        rows = np.empty(len(tail) + batch_rows, dtype=DTYPE)
        rows[: len(tail)] = tail
        count = stream.readinto(rows[len(tail) :])
        if count % DTYPE.itemsize:
            raise ValueError("Truncated retrieval row")
        rows = rows[: len(tail) + count // DTYPE.itemsize]
        if not len(rows):
            return
        if rows["x"][0, 0] != 0:
            raise ValueError("Missing query boundary in retrieval stream")
        if not count:
            yield rows
            return
        split = starts(rows)[-1]
        tail = rows[split:].copy()
        if split:
            yield rows[:split]


def prefetch(stream):
    """Read one batch ahead while LightGBM scores the current batch."""
    source = batches(stream)
    with ThreadPoolExecutor(max_workers=1) as reader:
        future = reader.submit(next, source, None)
        while (rows := future.result()) is not None:
            future = reader.submit(next, source, None)
            yield rows


def rank_batch(model, rows):
    rows, offsets, scores = model.rank(rows, day=0)
    for start, stop in zip(offsets, np.append(offsets[1:], len(rows))):
        row = rows[start]
        order = np.argsort(-scores[start:stop], kind="stable")[:10]
        ids = rows["item"][start:stop][order]
        yield (int(row["user"]), int(row["anchor"])), " ".join(map(str, ids.tolist()))


def predict(model, *, stepik=False):
    answers = {}
    env = dict(os.environ, OMP_NUM_THREADS="6")
    with subprocess.Popen(
        ["artifacts/retrieve", "--stepik" if stepik else "0"],
        env=env,
        stdout=subprocess.PIPE,
    ) as proc:
        for i, rows in enumerate(prefetch(proc.stdout)):
            answers.update(rank_batch(model, rows))
            if i % 25 == 0:
                print(len(answers), "requests ranked", flush=True)
        if proc.wait():
            raise RuntimeError("Retrieval failed")
    return answers


def export(answers, *, stepik=False):
    with duckdb.connect() as db:
        for suffix in ("",) if stepik else ("", "_extra"):
            write_answer(db, answers, suffix)


def write_answer(db, answers, suffix):
    queries = db.sql(f"""
            SELECT request_id, user_id, anchor_item_id
            FROM 'data/requests{suffix}.parquet' ORDER BY request_id
        """).fetchall()
    with Path(f"answer{suffix}.csv").open("w", encoding="utf-8", newline="") as out:
        out.write("request_id,item_ids\n")
        out.writelines(
            f"{key},{answers.get((user, anchor), '')}\n"
            for key, user, anchor in queries
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stepik",
        action="store_true",
        help="Only rank requests.parquet and write answer.csv",
    )
    args = parser.parse_args()
    export(predict(Ranker.load("final"), stepik=args.stepik), stepik=args.stepik)
