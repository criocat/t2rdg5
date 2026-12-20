import unittest
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb
import numpy as np

from audit import oracle_ndcg, reconstruct
from evaluation import metrics, query_metrics
from schema import DTYPE
from temporal import evaluate_window
from validate import check_answer


class EvaluationTest(unittest.TestCase):
    def test_missed_positives(self):
        ndcg, recall = metrics([5, 2], {2, 3})
        self.assertAlmostEqual(ndcg, 1 / (1 + log2(3)))
        self.assertEqual(recall, 0.5)

    def test_boundaries(self):
        self.assertEqual(metrics(list(range(101)), {10, 99, 100}), (0, 2 / 3))
        self.assertEqual(metrics([1], {1}), (1, 1))
        self.assertEqual(metrics([], {1}), (0, 0))

    def test_eligibility(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "answer.csv"
            args = (path, {"r": (7, 1)}, {1: 0, 2: 0, -3: 0, 4: 1}, {0: 3}, {7: {2}})
            for value in ("1", "2", "4", "-3 -3", "", "8", "-3"):
                path.write_text(f"request_id,item_ids\nr,{value}\n", encoding="utf-8")
                if value == "-3":
                    check_answer(*args)
                else:
                    with self.assertRaises(ValueError):
                        check_answer(*args)

    def test_query_metrics(self):
        rows = np.zeros(5, dtype=DTYPE)
        rows["x"][:, 0] = [0, 1, 2, 0, 1]
        rows["label"] = [0, 1, 0, 0, 0]
        rows["total"] = [2, 2, 2, 1, 1]
        scores = np.array([3, 5, 6, 8, 8])
        ndcg, recall = query_metrics(rows, scores)
        np.testing.assert_allclose([ndcg[0], recall[0]], metrics([3, 2, 1], {2, 4}))
        self.assertEqual((ndcg[1], recall[1]), (0, 0))

    def test_oracle_uses_all_targets_and_caps_at_ten(self):
        self.assertEqual(oracle_ndcg(0, 3), 0)
        self.assertAlmostEqual(oracle_ndcg(1, 2), 1 / (1 + 1 / log2(3)))
        self.assertEqual(oracle_ndcg(10, 15), 1)
        self.assertEqual(oracle_ndcg(12, 15), 1)
        with self.assertRaises(ValueError):
            oracle_ndcg(0, 0)

    def test_targets_at_cutoff_and_cold_items(self):
        with duckdb.connect() as db:
            db.execute("""
                CREATE TABLE catalog AS
                SELECT i AS item_id, 1 AS microcat_id, (i = 7)::INT AS region_id
                FROM range(1, 9) t(i);
                CREATE TABLE history(user_id INT, item_id INT, event_type VARCHAR,
                                     event_time_offset_us BIGINT);
                INSERT INTO history VALUES
                    (1, 1, 'view', -108000000000),
                    (1, 2, 'view', -108000000000),
                    (1, 3, 'favorite', -86401000000),
                    (2, 4, 'view', -86401000000),
                    (1, 5, 'first_text_message', -86401000000),
                    (1, 6, 'view', -86400000000),
                    (1, 8, 'first_text_message', 0);
                INSERT INTO history
                SELECT 1, i, 'first_text_message', -86400000000
                FROM range(1, 8) t(i);
            """)
            self.assertEqual(
                reconstruct(db),
                {(1, 2): {1: "own", 3: "own", 4: "others", 6: "cold"}},
            )


class WindowTest(unittest.TestCase):
    def test_labels_mature_before_validation(self):
        with (
            patch("temporal.train") as train,
            patch("temporal.Ranker") as ranker,
            patch("temporal.read_day") as read,
            patch("temporal.query_metrics", return_value=([0.3], [0.5])),
        ):
            ranker.return_value.rank.return_value = (None, None, None)
            for oldest in (9, 6, 3):
                scores = evaluate_window(oldest)
                self.assertEqual(train.call_args.args[0], range(oldest + 1, 15))
                self.assertEqual(
                    [c.args[0] for c in read.call_args_list],
                    [oldest, oldest - 1, oldest - 2],
                )
                np.testing.assert_array_equal(scores, [[0.3, 0.5]] * 3)
                read.reset_mock()
