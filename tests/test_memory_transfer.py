import sys
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_memory_transfer import labels, metrics, rank_paths
from memory_transfer import comparisons


class MemoryTransferTest(unittest.TestCase):
    def test_primary_contrasts_and_listener_resampling_preserve_all_groups(self):
        primary, secondary = comparisons("adaptive")
        self.assertEqual(len(primary), 3)
        self.assertTrue(all(b == "always" for _, b in primary))
        self.assertEqual(len(set(map(tuple, primary + secondary))), 15)
        plan = {"primary": primary, "secondary": secondary, "bootstrap_draws": 500, "seed": 42,
                "confidence": 1-.05/6, "secondary_confidence": .95}
        names = {name for pair in primary + secondary for name in pair}
        self.assertEqual(len(names), 9)
        ranks = {k: np.array([4, 101, 2, 1]) for k in names}
        ranks["always"] = np.array([101, 100, 1, 1])
        masks = {k: np.array([a == i for a in [0, 0, 1, 2]]) for i,k in enumerate(("recent", "older", "unseen"))}
        masks["organic"] = np.array([True, True, False, False])
        info = metrics(ranks, masks, np.array([4, 4, 4, 8]), plan)
        self.assertEqual(info["users_with_targets"], 2)
        for row in info["comparisons"]:
            for key in ("ndcg@10", "recall@100"):
                expected = 1-.05/6 if row["family"] == "primary" else .95
                self.assertEqual(row["difference"][key]["level"], expected)
                self.assertAlmostEqual(sum(row["contributions"][key].values()), row["difference"][key]["difference"])

    def test_first_occurrence_in_same_group_is_not_previous_history(self):
        with tempfile.TemporaryDirectory() as work, duckdb.connect() as db:
            folder = Path(work)
            db.execute("""
                CREATE TABLE events(user_idx INT, timestamp INT, event_id INT, item_idx INT,
                                    is_target BOOL, is_organic BOOL);
                INSERT INTO events VALUES (0, 1, 10, 7, false, false), (0, 1, 11, 5, false, false),
                    (1, 2, 12, 9, false, true), (0, 3, 13, 9, true, true),
                    (0, 3, 14, 9, true, false), (0, 3, 15, 5, true, true), (0, 3, 16, 7, true, true);
            """)
            db.execute("COPY (SELECT * FROM events WHERE timestamp<3) TO ? (FORMAT PARQUET)",
                       [str(folder/"prior.parquet")])
            db.execute("COPY (SELECT * FROM events WHERE timestamp=3) TO ? (FORMAT PARQUET)",
                       [str(folder/"sample.parquet")])
            stream = {"target_event_ids": np.array([16, 13, 15, 14]), "users": np.array([0]),
                      "target_request": np.zeros(4, dtype=int), "queries": np.array([[5]]),
                      "targets": np.array([7, 9, 5, 9]), "timestamp": np.array([3])}
            result = labels(folder, ["prior.parquet", "sample.parquet"], stream)
            np.testing.assert_array_equal(result["recent"], [0, 0, 1, 0])
            np.testing.assert_array_equal(result["older"], [1, 0, 0, 0])
            np.testing.assert_array_equal(result["unseen"], [0, 1, 0, 1])
            np.testing.assert_array_equal(result["organic"], [1, 1, 1, 0])

    def test_first_position_cannot_be_replaced(self):
        base = np.arange(100)[None]
        rows = {"always": base, "always+memory": base[:, ::-1]}
        stream = {"targets": np.array([2]), "target_request": np.array([0])}
        with self.assertRaisesRegex(ValueError, "first position"):
            rank_paths(rows, stream, {"always": np.array([1])})


if __name__ == "__main__":
    unittest.main()
