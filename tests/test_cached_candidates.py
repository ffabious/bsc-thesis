import sys
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cached_candidates import (OUTSIDE, CatalogStats, before_refresh, candidates, ranks_from_list,
                               top_list, train_successors)


class CandidateTest(unittest.TestCase):
    def test_strict_train_only_successors_with_ties_and_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "events").mkdir()
            (root / "events/test.parquet").write_text("never open this file")
            (root / "events/policy_valid.parquet").write_text("not a training input")
            with duckdb.connect() as db:
                db.execute("""
                    CREATE TABLE t(user_idx int, timestamp int, event_id int, item_idx int, is_target bool);
                    INSERT INTO t VALUES (1,5,1,7,false),(1,5,2,2,false),(1,10,3,5,true),
                        (1,10,4,4,true),(1,15,5,3,false),(1,20,6,6,true),(2,5,7,5,false),
                        (2,10,8,7,true),(2,15,9,2,true),(2,20,10,5,true)
                """)
                db.execute("COPY t TO ? (FORMAT PARQUET)", [str(root / "events/train.parquet")])
            ids, freq, totals = train_successors(root, 9, 2)
            np.testing.assert_array_equal(ids[2], [5, 4])
            np.testing.assert_array_equal(freq[2], [2, 1])
            self.assertEqual(totals[2], 3)
            self.assertEqual(ids[3, 0], 6)
            self.assertEqual(totals[4], 0)
            self.assertEqual(totals[5], 1)
            self.assertEqual(totals[7], 1)

    def test_candidate_rows_exclude_duplicates_padding_and_unknown(self):
        base = np.array([[8, 3, 2], [9, 4, 5]])
        x = np.array([[0, 2, 3], [3, 1, 7]])
        extra = np.zeros((10, 3), dtype=int)
        extra[3] = [3, 9, 0]
        extra[7] = [0, 5, 2]
        ids = candidates(base, x, extra)
        self.assertEqual([r[r > 0].tolist() for r in ids], [[2, 3, 8, 9], [2, 4, 5, 7, 9]])
        ranked = top_list(ids, np.zeros_like(ids, dtype=float), 3)
        np.testing.assert_array_equal(ranked, [[2, 3, 8], [2, 4, 5]])
        with self.assertRaises(ValueError):
            top_list(ids, ids.astype(float), 5)
        np.testing.assert_array_equal(ranks_from_list(ranked, np.array([0, 0, 1]), np.array([3, 9, 4])),
                                      [2, OUTSIDE, 2])

    def test_catalog_normalization_matches_all_scores_and_constant_rows(self):
        rng = np.random.default_rng(42)
        items = rng.normal(size=(137, 8)).astype(np.float32)
        items[:2] = 1e4
        stats = CatalogStats(items)
        q = rng.normal(size=(6, 8)).astype(np.float32)
        q[0] = 0
        ids = rng.integers(2, 137, size=(len(q), 9))
        scores = q @ items[2:].T
        z = (scores - scores.mean(1, keepdims=True)) / scores.std(1, keepdims=True).clip(1e-8)
        np.testing.assert_allclose(stats.scores(q, ids), np.take_along_axis(z, ids - 2, 1),
                                   rtol=2e-6, atol=1e-6)

    def test_old_reference_precedes_every_decision_and_resets(self):
        users = np.array([0, 1, 0, 1, 0, 0, 1, 0])
        split = np.array([1, 1, 1, 1, 1, 2, 2, 2])
        refs = np.array([0, 1, 0, 3, 4, 5, 6, 5])
        np.testing.assert_array_equal(before_refresh(users, split, refs), [-1, -1, 0, 1, 0, -1, -1, 5])


if __name__ == "__main__":
    unittest.main()
