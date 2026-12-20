"""Short transitions observed in other buyers' timelines before the cutoff."""

import ctypes as ct
from functools import lru_cache

import numpy as np

from session import DAY, timeline

RAW = [
    "step_weight",
    "step_forward",
    "step_direct",
    "step_direct_forward",
    "step_contact",
    "step_favorite",
    "step_both_contact",
    "step_recent",
    "step_recent_forward",
    "step_quick",
    "step_best",
    "step_top_seeds",
    "step_anchor",
    "step_anchor_forward",
    "step_anchor_direct",
    "step_anchor_direct_forward",
    "step_anchor_contacts",
    "step_anchor_recent",
    "step_long_view",
    "step_back",
    "step_forward_contact",
    "step_intent",
]
NORMALIZE = [0, 2, 3, 4, 7, 12, 18, 20]
SEQUENCE = RAW + [RAW[i] + "_norm" for i in NORMALIZE]


@lru_cache(maxsize=1)
def by_item():
    # Keep buyer/time order within each item so that summation is reproducible.
    events = timeline()
    if len(events) > np.iinfo(np.int32).max:
        raise OverflowError("Timeline exceeds 32-bit event indices")
    return np.argsort(events[:, 1], kind="stable").astype(np.int32)


@lru_cache(maxsize=2)
def kernel(name):
    compute = ct.CDLL(f"artifacts/{name}.so").compute
    compute.restype = None
    array = np.ctypeslib.ndpointer
    matrix = array(np.int32, ndim=2, flags="C_CONTIGUOUS")
    compute.argtypes = [
        matrix,
        ct.c_int,
        array(np.int32, ndim=1, flags="C_CONTIGUOUS"),
        matrix,
        ct.c_int,
        ct.c_int,
        array(np.float32, ndim=2, flags="C_CONTIGUOUS"),
    ]
    return compute


LINKS = [
    "link_strength",
    "link_recent",
    "link_hour",
    "link_six",
    "link_day",
    "link_messages",
    "link_favorites",
    "link_attention",
    "link_forward",
    "link_top",
    "link_latest",
    "link_count",
    "link_daily_total",
    "link_hourly_total",
    "link_sent",
    "link_saved",
    "link_anchor_day",
    "link_anchor_hour",
]
DAILY_NORMALIZE = [1, 2, 7, 9]
UNIQUE = LINKS + [LINKS[i] + "_norm" for i in DAILY_NORMALIZE]


def transitions(rows, day, names, kernel_name, columns, normalized, denominator):
    """Use a stable event index for both event and unique-buyer counts."""
    batch = np.column_stack([rows[k] for k in ("user", "anchor", "item")])
    values = np.zeros((len(batch), len(columns)), dtype=np.float32)
    events = timeline()
    kernel(kernel_name)(
        events, len(events), by_item(), batch, len(batch), -day * DAY, values
    )
    audience = rows["x"][:, names.index(denominator), None]
    return np.column_stack((values, values[:, normalized] / np.sqrt(2 + audience)))


def sequence_features(rows, day, names):
    return transitions(rows, day, names, "sequence", RAW, NORMALIZE, "users")


def unique_features(rows, day, names):
    return transitions(rows, day, names, "unique", LINKS, DAILY_NORMALIZE, "day")
