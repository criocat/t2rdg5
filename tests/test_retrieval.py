import re
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from schema import DTYPE, FEATURES
from train import read_day, training_rows


class RetrieverTest(unittest.TestCase):
    def test_cutoff_and_inference(self):
        executable = Path("artifacts/retrieve").resolve()
        day = 86400
        with TemporaryDirectory() as tmp:
            work = Path(tmp) / "artifacts"
            work.mkdir()
            np.array([[1, i, 8] for i in range(1, 6)], "i4").tofile(work / "items.bin")
            np.array([[1, 7, 1, -3]], "i4").tofile(work / "requests.bin")
            archived = [[1, 7, 9, -day - 5, 0], [1, 8, 9, -day - 8, 0]]
            np.array(archived, "i4").tofile(work / "archived.bin")
            past = [
                [1, 7, 2, -day - 8, 2],
                [1, 7, 3, -day - 6, 1],
                [1, 7, 1, -day - 3, 0],
                [1, 8, 5, -day - 7, 0],
            ]

            def snapshot(future):
                np.array(
                    sorted(past + future, key=lambda e: (e[1], e[3])), "i4"
                ).tofile(work / "events.bin")
                subprocess.run(
                    [executable, "1"], cwd=tmp, check=True, capture_output=True
                )
                return np.fromfile(work / "day1/1.bin", DTYPE)

            first = snapshot([[1, 7, 3, -day, 2]])
            np.array([archived[0], [1, 7, 10, -day, 0], archived[1]], "i4").tofile(
                work / "archived.bin"
            )
            second = snapshot([[1, 7, 4, -10, 2], [1, 8, 5, -12, 0]])
            self.assertEqual(
                first["x"][first["item"] == 5, FEATURES.index("bridge_hits")].item(), 1
            )
            self.assertTrue(
                np.all(first["x"][:, FEATURES.index("archived_count")] == 1)
            )
            for name in ("size", "local_size"):
                np.testing.assert_array_equal(first["x"][:, FEATURES.index(name)], 5)
            self.assertEqual(set(first["item"]), {3, 4, 5})
            self.assertEqual(first["item"][first["label"] == 1].tolist(), [3])
            self.assertEqual(second["item"][second["label"] == 1].tolist(), [4])
            np.testing.assert_array_equal(first["x"], second["x"])
            result = subprocess.run(
                [executable, "0"], cwd=tmp, check=True, capture_output=True
            )
            self.assertEqual(set(np.frombuffer(result.stdout, DTYPE)["item"]), {3, 5})
            (work / "requests_stepik.bin").write_bytes(
                (work / "requests.bin").read_bytes()
            )
            stepik = subprocess.run(
                [executable, "--stepik"], cwd=tmp, check=True, capture_output=True
            )
            self.assertEqual(result.stdout, stepik.stdout)

    def test_wide_validation_keeps_training_pool_unchanged(self):
        rows = np.zeros(202, dtype=DTYPE)
        rows["x"][:, 0] = np.r_[np.arange(200), 0, 1]
        # A positive outside the training pool must not keep the first query.
        rows["label"][[100, 201]] = 1
        with (
            patch("train.Path.glob", return_value=["part.bin"]),
            patch("train.np.fromfile", return_value=rows),
        ):
            for day in range(1, 7):
                np.testing.assert_array_equal(read_day(day), rows)
                np.testing.assert_array_equal(training_rows(day), rows[200:])

    def test_feature_layout(self):
        source = Path("cpp/types.hpp").read_text(encoding="utf-8")
        fields = source.split("struct Features {", 1)[1].split("};", 1)[0]
        names = re.findall(r"\w+", fields.replace("float ", ""))
        self.assertEqual(names, FEATURES)
