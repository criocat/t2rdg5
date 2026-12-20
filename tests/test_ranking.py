import unittest
from io import BytesIO
from unittest.mock import Mock

import numpy as np

from model import COLUMNS, Ranker
from predict import batches, prefetch, rank_batch
from schema import DTYPE


class RankingTest(unittest.TestCase):
    def test_stream_keeps_whole_queries(self):
        rows = np.zeros(9, dtype=DTYPE)
        rows["x"][:, 0] = [0, 1, 2, 3, 0, 0, 1, 2, 0]
        rows["item"] = np.arange(len(rows))
        for size in (1, 3, 4, 9, 20):
            parts = list(batches(BytesIO(rows.tobytes()), batch_rows=size))
            self.assertTrue(all(len(p) and p["x"][0, 0] == 0 for p in parts))
            np.testing.assert_array_equal(np.concatenate(parts), rows)
        self.assertEqual(list(batches(BytesIO())), [])
        with self.assertRaises(ValueError):
            list(batches(BytesIO(rows[1:].tobytes())))

    def test_truncated_stream(self):
        with self.assertRaisesRegex(ValueError, "Truncated"):
            list(prefetch(BytesIO(b"partial")))

    def test_batch_keeps_ties_and_limits_each_query(self):
        rows = np.zeros(13, dtype=DTYPE)
        rows["user"] = 7
        rows["anchor"] = [91] * 11 + [92] * 2
        rows["item"] = np.arange(13)
        model = Mock()
        model.rank.return_value = rows, np.array([0, 11]), np.r_[np.ones(11), 0, 1]
        answers = dict(rank_batch(model, rows))
        self.assertEqual(answers, {(7, 91): "0 1 2 3 4 5 6 7 8 9", (7, 92): "12 11"})


class CascadeTest(unittest.TestCase):
    def setUp(self):
        booster = Mock()
        booster.num_feature.return_value = 260
        booster.current_iteration.return_value = 320
        booster.feature_name.return_value = COLUMNS
        self.ranker = Ranker(booster)
        self.calls = []

        def predict(x, *, num_threads, num_iteration, start_iteration=0):
            self.calls.append((start_iteration, num_iteration, len(x)))
            return x[:, len(self.calls) - 1]

        booster.predict.side_effect = predict

    def test_shortlist_with_ties_and_short_queries(self):
        self.assertEqual(len(set(COLUMNS)), 260)
        sizes = np.array([3, 30, 31, 99, 100, 180, 500])
        rows = np.zeros(sum(sizes), DTYPE)
        rows["x"][:, 0] = np.concatenate([np.arange(n) for n in sizes])
        rows["item"] = np.arange(len(rows))
        x = np.zeros((len(rows), 260), dtype="f4")
        x[:, 0] = rows["item"] % 5
        x[:, 1] = rows["item"] % 7
        selected, offsets, scores = self.ranker.rank_features(rows, x)
        self.assertEqual(
            self.calls,
            [
                (0, 180, sum(sizes)),
                (180, 140, sum(np.minimum(sizes, 100))),
            ],
        )
        for n, start, left, right in zip(
            sizes,
            np.cumsum([0] + sizes[:-1].tolist()),
            offsets,
            np.append(offsets[1:], len(selected)),
            strict=True,
        ):
            expected = sorted(range(start, start + n), key=lambda i: -x[i, 0])[:100]
            np.testing.assert_array_equal(selected["item"][left:right], expected)
            np.testing.assert_array_equal(
                scores[left:right], x[expected, :2].sum(axis=1)
            )

    def test_last_shortlisted_candidate_can_win(self):
        rows = np.zeros(101, DTYPE)
        rows["item"] = rows["x"][:, 0] = np.arange(101)
        x = np.zeros((101, 260))
        x[100, 1] = 1000  # Rank 101 is excluded before the final trees.
        x[99, 1] = 10
        selected, _, scores = self.ranker.rank_features(rows, x)
        self.assertNotIn(100, selected["item"])
        self.assertEqual(selected["item"][np.argmax(scores)], 99)
        self.assertEqual(np.isfinite(scores).sum(), 100)
