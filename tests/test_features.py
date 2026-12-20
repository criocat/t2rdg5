import unittest
from unittest.mock import patch

import numpy as np

from schema import COMMON, DTYPE, FEATURES, ITEM_COLUMNS, feature_matrix
from sequence import LINKS, RAW, sequence_features, unique_features
from session import session_features


class FeatureTest(unittest.TestCase):
    def test_enriched_features_at_chunk_boundary(self):
        names = ITEM_COLUMNS
        x = np.zeros((32769, len(FEATURES)), dtype=np.float32)
        x[-1, FEATURES.index("users")] = 7
        x[-1, FEATURES.index("day")] = 4
        x[-1, FEATURES.index("week")] = 6
        x[-1, FEATURES.index("first")] = 7200
        x[-1, FEATURES.index("anchor_users")] = 5
        x[-1, FEATURES.index("anchor_hits")] = 2
        y = feature_matrix(x)
        self.assertEqual(len(names), 192)
        self.assertEqual(len(set(names)), len(names))
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_array_equal(y[:, : len(COMMON)], x[:, : len(COMMON)])
        np.testing.assert_array_equal(y[-1:], feature_matrix(x[-1:]))
        self.assertAlmostEqual(y[-1, names.index("pace_day")], 4.2 / 3)
        self.assertAlmostEqual(y[-1, names.index("anchor_jaccard")], 2 / 12)


class TimelineTest(unittest.TestCase):
    def features(self, events, users):
        rows = np.zeros(len(users), dtype=DTYPE)
        rows["user"] = users
        rows["item"] = 7
        rows["anchor"] = 9
        rows["x"][:, FEATURES.index("dwell")] = 40
        rows["x"][:, FEATURES.index("max_dwell")] = 50
        with patch("session.timeline", return_value=np.array(events, dtype=np.int32)):
            return session_features(rows, 1, FEATURES)

    def test_strict_cutoff_and_user_boundaries(self):
        events = [
            (-2, 7, -86420, 0),
            (-2, 8, -86411, 0),
            (1, 7, -86420, 0),
            (1, 8, -86410, 0),
            (2, 7, -86408, 0),
            (2, 8, -86400, 1),
            (3, 7, -86408, 0),
            (3, 8, -86399, 2),
            (4, 7, -86408, 0),
            (5, 7, -86408, 0),
        ]
        users = [-2, 1, 2, 3, 4, 5]
        x = self.features(events, users)
        np.testing.assert_array_equal(x[:, 0], [9, 10, -1, -1, -1, -1])
        np.testing.assert_array_equal(
            x, self.features([e for e in events if e[2] < -86400], users)
        )

    def test_repeated_actions_tied_items_and_anchor(self):
        x = self.features(
            [
                (1, 7, -86500, 0),
                (1, 7, -86450, 0),
                (1, 7, -86450, 1),
                (1, 8, -86450, 0),
                (1, 9, -86430, 0),
                (1, 9, -86420, 2),
            ],
            [1, 1],
        )
        np.testing.assert_array_equal(x[0], x[1])
        np.testing.assert_allclose(
            x[0],
            [0, 0, 50, 50, 0, 3, 30, 30, 3, 50 / 3, 50 / 90, 350 / 330, -40, 0, 2.5, 1],
        )

    def test_transitions_exclude_future_and_count_unique_buyers(self):
        rows = np.zeros(1, DTYPE)
        rows["user"], rows["anchor"], rows["item"] = 1, 10, 11
        history = [
            [1, 10, -10, 0],
            [1, 11, -9, 0],
            [2, 10, -10, 0],
            [2, 11, -9, 0],
            [2, 11, -8, 0],
        ]

        def compute(events):
            events = np.array(events, dtype="i4")
            index = np.argsort(events[:, 1], kind="stable").astype("i4")
            with (
                patch("sequence.timeline", return_value=events),
                patch("sequence.by_item", return_value=index),
            ):
                return sequence_features(rows, 0, FEATURES)[0], unique_features(
                    rows, 0, FEATURES
                )[0]

        steps, links = compute(history)
        self.assertEqual(steps[RAW.index("step_anchor_direct")], 2)
        self.assertEqual(links[LINKS.index("link_count")], 1)
        future = [[2, 11, 0, 2], [3, 10, 1, 0], [3, 11, 2, 2]]
        for x, y in zip((steps, links), compute(history + future), strict=True):
            np.testing.assert_array_equal(x, y)
