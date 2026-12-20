"""Single LambdaRank model for candidate selection and final ranking."""

import lightgbm as lgb
import numpy as np

from schema import FEATURES, ITEM_COLUMNS, feature_matrix, starts
from sequence import SEQUENCE, UNIQUE, sequence_features, unique_features
from session import SESSION, session_features

COLUMNS = ITEM_COLUMNS + SESSION + SEQUENCE + UNIQUE


SHORTLIST_TREES = 180
TOTAL_TREES = 320
SHORTLIST = 100


def matrix(rows, day):
    return np.column_stack(
        (
            feature_matrix(rows["x"]),
            session_features(rows, day, FEATURES),
            sequence_features(rows, day, FEATURES),
            unique_features(rows, day, FEATURES),
        )
    )


class Ranker:
    def __init__(self, model):
        if (
            model.num_feature() != len(COLUMNS)
            or model.current_iteration() != TOTAL_TREES
        ):
            raise ValueError("Expected unique with 320 trees and 260 inputs")
        if model.feature_name() != COLUMNS:
            raise ValueError("Model columns differ from the feature matrix")
        self.model = model

    @classmethod
    def load(cls, prefix):
        return cls(lgb.Booster(model_file=f"artifacts/{prefix}_unique.txt"))

    def rank(self, rows, day):
        """Split large validation days at query boundaries to bound peak RAM."""
        if len(rows) > 200_000:
            groups = starts(rows)
            ends = np.append(groups[400::400], len(rows))
            chunks = []
            begin = offset = 0
            for end in ends:
                block = rows[begin:end]
                selected, borders, scores = self.rank_features(
                    block, matrix(block, day)
                )
                chunks.append((selected, borders + offset, scores))
                offset += len(selected)
                begin = end
            return tuple(np.concatenate(parts) for parts in zip(*chunks, strict=True))
        x = matrix(rows, day)
        return self.rank_features(rows, x)

    def rank_features(self, rows, x):
        """Rank the whole shortlist using all 320 trees, without rescoring the prefix."""
        prefix = self.model.predict(x, num_threads=6, num_iteration=SHORTLIST_TREES)
        selected, sizes = top_per_query(prefix, starts(rows), SHORTLIST)
        offsets = np.cumsum(np.r_[0, sizes[:-1]])
        scores = prefix[selected] + self.model.predict(
            x[selected],
            start_iteration=SHORTLIST_TREES,
            num_iteration=TOTAL_TREES - SHORTLIST_TREES,
            num_threads=6,
        )
        return rows[selected], offsets, scores


def top_per_query(scores, offsets, width):
    sizes = np.diff(np.append(offsets, len(scores)))
    indices = [
        start + np.argsort(-scores[start : start + size], kind="stable")[:width]
        for start, size in zip(offsets, sizes, strict=True)
    ]
    return np.concatenate(indices), np.minimum(sizes, width)
