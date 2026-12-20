"""Audit recommendations against the original Parquet files."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import duckdb


def check_answer(path: Path, requests, groups, sizes, contacted):
    """Validate the serialized file. requests maps request_id to (user, anchor)."""
    seen = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["request_id", "item_ids"]:
            raise ValueError("Invalid CSV header")
        for key, raw in reader:
            if key in seen or key not in requests:
                raise ValueError(f"Unexpected request {key}")
            seen.add(key)
            user, anchor = requests[key]
            group = groups[anchor]
            banned = {anchor}
            banned.update(i for i in contacted.get(user, ()) if groups.get(i) == group)
            expected = min(10, sizes[group] - len(banned))
            items = list(map(int, raw.split()))
            if len(items) != expected or len(set(items)) != expected:
                raise ValueError(f"{key} needs {expected} unique items")
            if any(i in banned or groups.get(i) != group for i in items):
                raise ValueError(f"Ineligible item in {key}")
    if len(seen) != len(requests):
        raise ValueError("Missing requests")


def load_history(db):
    db.execute(
        "SET threads=8; SET memory_limit='6GB'; SET temp_directory='artifacts/tmp'"
    )
    db.execute("""
        CREATE VIEW requests AS FROM 'data/requests_extra.parquet';
        CREATE VIEW catalog AS FROM 'data/catalog.parquet';
        CREATE TEMP TABLE sent AS
            SELECT DISTINCT user_id, item_id FROM 'data/history.parquet'
            SEMI JOIN requests USING(user_id)
            WHERE event_type='first_text_message';
    """)


def check_overlap(db):
    if Path("answer.csv").stat().st_size > 5_000_000:
        raise ValueError("Stepik file exceeds 5 MB")
    for suffix in ("", "_extra"):
        db.execute(f"""
            CREATE TEMP TABLE submission{suffix} AS
            SELECT request_id, item_ids
            FROM read_csv('answer{suffix}.csv', header=true, all_varchar=true)
        """)
    mismatch = db.execute("""
        FROM submission EXCEPT FROM submission_extra
    """).fetchone()
    if mismatch:
        raise ValueError(f"Inconsistent recommendations for {mismatch[0]}")


def eligibility(db):
    # Restrict the Python lookup table to items needed for the checks.
    db.execute("""
        CREATE TEMP TABLE needed AS
        SELECT anchor_item_id AS item_id FROM requests
        UNION SELECT item_id FROM sent
        UNION SELECT unnest(string_split(item_ids, ' '))::INTEGER FROM submission_extra
    """)
    sizes = dict(
        db.sql("""
        SELECT (microcat_id, region_id), count(*) FROM catalog GROUP BY ALL
    """).fetchall()
    )
    groups = {}
    catalog = db.execute("""
        SELECT item_id, microcat_id, region_id FROM catalog SEMI JOIN needed USING(item_id)
    """)
    while batch := catalog.fetchmany(100_000):
        groups.update((item, (micro, region)) for item, micro, region in batch)
    contacted = defaultdict(set)
    for user, item in db.sql("FROM sent").fetchall():
        contacted[user].add(item)
    return groups, sizes, contacted


def validate():
    with duckdb.connect() as db:
        load_history(db)
        check_overlap(db)
        groups, sizes, contacted = eligibility(db)
        for suffix in ("", "_extra"):
            check_file(db, suffix, groups, sizes, contacted)


def check_file(db, suffix, groups, sizes, contacted):
    requests = {
        k: (u, a)
        for k, u, a in db.sql(f"""
            SELECT request_id, user_id, anchor_item_id FROM 'data/requests{suffix}.parquet'
        """).fetchall()
    }
    path = Path(f"answer{suffix}.csv")
    check_answer(path, requests, groups, sizes, contacted)
    with path.open(encoding="utf-8") as stream:
        next(stream)
        counts = Counter(len(row.partition(",")[2].split()) for row in stream)
    print(path, len(requests), "requests, list lengths:", dict(counts))


if __name__ == "__main__":
    validate()
