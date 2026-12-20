"""Reconstruct day-one labels independently from Parquet and audit each stage."""

from collections import Counter, defaultdict

import duckdb
import numpy as np

from evaluation import DISCOUNT, metrics
from model import Ranker
from schema import starts
from train import read_day


def reconstruct(db):
    """Use only the catalog and history tables. All timestamps are in microseconds."""
    records = db.sql("""
        WITH anchors AS (
            SELECT user_id, c.microcat_id, c.region_id,
                   max_by(item_id, (event_time_offset_us, item_id)) AS anchor
            FROM history JOIN catalog c USING (item_id)
            WHERE event_type = 'view'
              AND event_time_offset_us >= -108000000000
              AND event_time_offset_us < -86400000000
            GROUP BY ALL
        ), possible AS (
            SELECT DISTINCT a.user_id, a.anchor, h.item_id
            FROM history h JOIN catalog c USING (item_id)
            JOIN anchors a ON a.user_id = h.user_id
                AND a.microcat_id IS NOT DISTINCT FROM c.microcat_id
                AND a.region_id IS NOT DISTINCT FROM c.region_id
            WHERE h.event_type = 'first_text_message'
              AND h.event_time_offset_us >= -86400000000
              AND h.event_time_offset_us < 0
              AND h.item_id <> a.anchor
        )
        SELECT p.user_id, p.anchor, p.item_id,
               CASE WHEN count(h.user_id) = 0 THEN 'cold'
                    WHEN countif(h.user_id = p.user_id) > 0 THEN 'own'
                    ELSE 'others' END AS kind
        FROM possible p LEFT JOIN history h
          ON h.item_id = p.item_id AND h.event_time_offset_us < -86400000000
        GROUP BY ALL
        -- COUNT with FILTER returns zero even for an unmatched left join.
        HAVING count(*) FILTER (WHERE h.user_id = p.user_id
                                AND h.event_type = 'first_text_message') = 0
    """).fetchall()
    targets = defaultdict(dict)
    for user, anchor, item, kind in records:
        targets[user, anchor][item] = kind
    return dict(targets)


def oracle_ndcg(hits, total):
    """Best possible NDCG if all retained positives were ranked first."""
    if not total:
        raise ValueError("A validation query must have a target")
    return sum(DISCOUNT[:hits]) / sum(DISCOUNT[:total])


def check_labels(group, key, relevant):
    pool = group["item"].tolist()
    labels = [item in relevant for item in pool]
    if not (
        np.all(group["total"] == len(relevant))
        and np.array_equal(group["label"], labels)
    ):
        raise ValueError(f"Incorrect labels for {key}")
    return pool


def audit(rows, targets, ranker):
    offsets = starts(rows)
    keys = list(zip(rows["user"][offsets], rows["anchor"][offsets]))
    if set(keys) != targets.keys() or len(keys) != len(targets):
        raise ValueError("Validation queries differ from Parquet")
    counts = {k: Counter() for k in ("targets", "pool", "shortlist", "top10")}
    ceilings = defaultdict(list)
    selected, boundaries, scores = ranker.rank(rows, day=1)
    results = []
    for key, start, stop, left, right in zip(
        keys,
        offsets,
        np.append(offsets[1:], len(rows)),
        boundaries,
        np.append(boundaries[1:], len(selected)),
        strict=True,
    ):
        relevant = targets[key]
        pool = check_labels(rows[start:stop], key, relevant)
        order = np.argsort(-scores[left:right], kind="stable")
        ranked = selected["item"][left:right][order].tolist()
        results.append(metrics(ranked, set(relevant)))
        counts["targets"].update(relevant.values())
        for stage, items in (
            ("pool", pool),
            ("shortlist", ranked),
            ("top10", ranked[:10]),
        ):
            hits = [relevant[i] for i in items if i in relevant]
            counts[stage].update(hits)
            ceilings[stage].append(oracle_ndcg(len(hits), len(relevant)))
    report(targets, counts, ceilings, results)


def report(targets, counts, ceilings, results):
    print(
        "queries",
        len(targets),
        "cold only",
        sum(set(t.values()) == {"cold"} for t in targets.values()),
    )
    for stage, count in counts.items():
        print(stage, count.total(), count)
    for stage, values in ceilings.items():
        print(f"{stage} oracle NDCG@10={np.mean(values):.6f}")
    ndcg, recall = np.mean(results, axis=0)
    print(f"NDCG@10={ndcg:.6f} Recall@100={recall:.6f}")


if __name__ == "__main__":
    with duckdb.connect() as db:
        db.execute(
            "SET threads=4; SET memory_limit='4GB'; SET temp_directory='artifacts/audit_tmp'"
        )
        db.execute("CREATE VIEW catalog AS FROM 'data/catalog.parquet'")
        db.execute("CREATE VIEW history AS FROM 'data/history.parquet'")
        targets = reconstruct(db)
    audit(read_day(1), targets, Ranker.load("validation"))
