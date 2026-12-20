"""Pack the active catalog, events and requests into contiguous group slices."""

from pathlib import Path

import duckdb
import numpy as np


def write_table(db, name, query):
    result = db.execute(query)
    matrix = np.column_stack(list(result.fetchnumpy().values()))
    if matrix.dtype != np.int32:
        raise TypeError(f"{name} must contain int32 columns")
    matrix.tofile(f"artifacts/{name}.bin")
    print(name, len(matrix), flush=True)


def write_timeline(db):
    # This index includes events outside the active catalog. Ordering by
    # item_id resolves ties consistently with the per-group event stream.
    write_table(
        db,
        "activity",
        """
        SELECT user_id, item_id, t, kind
        FROM history
        ORDER BY user_id, t, item_id, kind
        """,
    )


def write_catalog_and_requests(db):
    db.execute("""
        CREATE TEMP TABLE items AS
        SELECT dense_rank() OVER (ORDER BY microcat_id, region_id)::INTEGER AS g,
               item_id, location_id
        FROM 'data/catalog.parquet'
    """)
    write_table(db, "items", "SELECT * FROM items ORDER BY g, item_id")
    for table, suffix in (("requests", "_extra"), ("requests_stepik", "")):
        write_table(
            db,
            table,
            f"""
            SELECT g, user_id, item_id, (anchor_view_offset_us // 1000000)::INTEGER AS t
            FROM 'data/requests{suffix}.parquet' JOIN items ON anchor_item_id=item_id
            ORDER BY g, user_id
            """,
        )


def write_group_history(db):
    write_table(
        db,
        "events",
        """
        SELECT g, user_id, item_id, t, kind
        FROM history JOIN items USING(item_id)
        ORDER BY g, user_id, t, item_id, kind
    """,
    )

    # Keep inactive items in a separate index for co-view features only.
    write_table(
        db,
        "archived",
        """
        WITH groups AS (
            SELECT row_number() OVER (ORDER BY microcat_id, region_id)::INTEGER AS g,
                   microcat_id, region_id
            FROM (SELECT DISTINCT microcat_id, region_id FROM 'data/catalog.parquet')
        )
        SELECT g, h.user_id, h.item_id, t, kind
        FROM history h
        ANTI JOIN 'data/catalog.parquet' c ON h.item_id=c.item_id
        JOIN groups USING(microcat_id, region_id)
        ORDER BY g, user_id, t, item_id, kind
    """,
    )


def main():
    Path("artifacts").mkdir(exist_ok=True)
    with duckdb.connect() as db:
        db.execute(
            "SET threads=8; SET memory_limit='7GB'; SET temp_directory='artifacts/tmp'"
        )
        # All three indices must use the same event codes and time resolution.
        db.execute("""
            CREATE VIEW history AS
            SELECT user_id, item_id, microcat_id, region_id,
                   (event_time_offset_us // 1000000)::INTEGER AS t,
                   CASE event_type WHEN 'view' THEN 0 WHEN 'favorite' THEN 1
                      WHEN 'first_text_message' THEN 2 ELSE error('event') END AS kind
            FROM 'data/history.parquet'
        """)
        write_timeline(db)
        write_catalog_and_requests(db)
        write_group_history(db)


if __name__ == "__main__":
    main()
