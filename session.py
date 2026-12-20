"""Buyer activity across all groups, up to the query cutoff."""

import ctypes as ct
from functools import lru_cache

import numpy as np

DAY = 86400
SESSION = [
    "global_gap",
    "global_view_gap",
    "global_max_view_gap",
    "global_view_time",
    "following_kind",
    "later_events",
    "time_to_last_event",
    "time_to_contact",
    "events_to_anchor",
    "time_per_view",
    "view_time_share",
    "relative_time_per_view",
    "gap_difference",
    "max_gap_difference",
    "time_vs_anchor",
    "global_contacts",
]


@lru_cache(maxsize=1)
def timeline():
    return np.memmap("artifacts/activity.bin", dtype=np.int32, mode="r").reshape(-1, 4)


@lru_cache(maxsize=1)
def kernel():
    compute = ct.CDLL("artifacts/session.so").compute
    compute.restype = None
    array = np.ctypeslib.ndpointer
    compute.argtypes = [
        array(np.int32, ndim=2, flags="C_CONTIGUOUS"),
        ct.c_int64,
        array(np.int32, ndim=2, flags="C_CONTIGUOUS"),
        ct.c_int,
        ct.c_int,
        array(np.float32, ndim=2, flags="C_CONTIGUOUS"),
    ]
    return compute


def session_features(rows, day, names):
    """Use the same censoring and missing values in training and serving."""
    x = rows["x"]
    # retrieval uses 30 days as a sentinel outside the 28-day history.
    own = x[:, names.index("age")] < 30 * DAY
    result = np.full((len(x), len(SESSION)), -999, dtype=np.float32)
    if own.any():
        batch = np.column_stack(
            [rows[k][own] for k in ("user", "item", "anchor")]
            + [x[own, names.index(k)].astype(np.int32) for k in ("dwell", "max_dwell")]
        )
        events = timeline()
        values = np.empty((len(batch), len(SESSION)), dtype=np.float32)
        kernel()(events, len(events), batch, len(batch), -day * DAY, values)
        result[own] = values
    return result
