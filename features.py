"""Smoothed activity rates and normalized co-occurrence features."""

import numpy as np


def activity_rates(c):
    result = {}
    # Use exposure since the first observed event, capped by the window.
    for period, longer, seconds in (
        ("hour", "six", 3600),
        ("six", "day", 21600),
        ("day", "week", 86400),
        ("week", "users", 604800),
    ):
        count = c[period] + 0.2
        hours = np.minimum(c["first"], seconds) / 3600
        result["fraction_" + period] = count / (c[longer] + 1)
        result["pace_" + period] = count / (hours + 1)
        result["silence_" + period] = count * c["last"] / seconds

    for activity, period in (
        ("msg_day", "day"),
        ("msg_week", "week"),
        ("msg_six", "six"),
        ("fav_day", "day"),
        ("saved_week", "week"),
        ("repeat", "users"),
    ):
        result[activity + "_rate"] = (c[activity] + 0.3) / (c[period] + 6)

    users = c["users"]
    result["early"] = (c["day"] + 0.2) / (users - c["day"] + 1)
    result["msg_delay"] = c["msg_last"] - c["last"]
    result["msg_accel"] = (c["msg_day"] + 0.1) / (c["msg_week"] + 1)
    result["msg_density"] = (c["msg_week"] + 0.1) / (
        1 + np.minimum(c["first"] / 86400, 7)
    )
    result["contact_balance"] = (c["messages"] + 0.3) / (
        c["favorites"] + c["messages"] + 2
    )
    result["repeat_per_buyer"] = (c["views"] - users) / (users + 3)
    result["peak_share"] = (c["hour"] + 0.1) / (c["day"] + 1)

    return result


def similarity_ratios(c):
    result = {}
    users = c["users"]
    # Anchor hits estimate the audience intersection after neighbor sampling.
    hits = c["anchor_hits"]
    result["anchor_cosine"] = hits / np.sqrt((c["anchor_users"] + 2) * (users + 2))
    result["anchor_jaccard"] = hits / (c["anchor_users"] + users - hits + 2)
    scale = np.sqrt(users + 2)
    for key in (
        "close",
        "near",
        "forward",
        "co_msg",
        "weight",
        "supporters",
        "recent",
        "knn",
        "knn_next",
        "knn_msg",
        "knn_fav",
        "anchor_weight",
    ):
        result[key + "_norm"] = c[key] / scale
    for key in ("near", "after", "anchor_hits", "close", "recent", "co_fav"):
        result[key + "_share_hit"] = c[key] / (1 + c["hits"])
    for key in ("knn_msg", "knn_fav", "knn_next", "knn_best"):
        result[key + "_fraction"] = c[key] / (0.0001 + c["knn"])
    result["buyer_fraction"] = c["supporters"] / (1 + users)
    result["avg_overlap"] = c["hits"] / (1 + c["supporters"])
    result["ratio_support"] = c["knn"] / (0.001 + c["weight"])
    result["conversion_ratio"] = (c["co_msg"] + 0.1) / (1 + c["messages"])
    return result


def derived(columns):
    """Preserve the training order of the derived columns."""
    return activity_rates(columns) | similarity_ratios(columns)


def enriched_matrix(x, names, extra):
    """Build the expanded matrix in chunks to bound temporary allocations."""
    matrix = np.empty((len(x), len(names) + len(extra)), dtype=np.float32)
    block_size = 4096
    for start in range(0, len(x), block_size):
        block = x[start : start + block_size]
        out = matrix[start : start + len(block)]
        out[:, : len(names)] = block
        # Each input column is used repeatedly in the ratios.
        cols = dict(zip(names, np.ascontiguousarray(block.T), strict=True))
        np.stack(list(derived(cols).values()), axis=1, out=out[:, len(names) :])
    return matrix
