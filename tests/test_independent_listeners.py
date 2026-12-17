import sys
import subprocess
import tempfile
import unittest

import duckdb
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from select_independent_listeners import choose_users
from independent_listeners import copy_period, select_decisions
from evaluate_cache_informed import Paired


class IndependentListenerTest(unittest.TestCase):
    def test_evaluation_command_parses_without_reading_data(self):
        script = Path(__file__).resolve().parents[1] / "scripts/evaluate_independent_listeners.py"
        result = subprocess.run([sys.executable, str(script), "--help"], capture_output=True,
                                text=True, check=True)
        self.assertIn("--inputs", result.stdout)

    def test_only_eligible_prior_users_affect_selection(self):
        pool = [(uid, 10 + uid) for uid in range(24)]
        exclusions = {11, 12, 13, 14}
        chosen, size = choose_users(pool, exclusions, 10, 4, 20)
        self.assertEqual(size, 10)
        self.assertEqual({u for u, _ in chosen}, {10, *range(15, 24)})
        flipped, _ = choose_users(list(reversed(pool)), exclusions, 10, 4, 20)
        self.assertEqual(chosen, flipped)

    def test_period_reader_preserves_unknown_and_excludes_other_users(self):
        with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as db:
            src, dst = Path(tmp)/"source.parquet", Path(tmp)/"copy.parquet"
            db.execute("""
                CREATE TABLE selected(uid int, user_idx int);
                INSERT INTO selected VALUES (3, 0), (6, 1);
                CREATE TABLE vocabulary(item_id int, item_idx int);
                INSERT INTO vocabulary VALUES (7, 2), (10, 3);
                CREATE TABLE source(uid int, item_id int, event_id int, timestamp int,
                                    history_size int, played_ratio_pct int, is_organic bool);
                INSERT INTO source VALUES (3, 7, 0, 5, 0, 100, true), (3, 7, 1, 10, 1, 50, true),
                     (3, 11, 2, 10, 1, 90, false), (6, 10, 3, 15, 2, 51, false), (1, 10, 4, 20, 1, 80, true)
            """)
            db.execute("COPY source TO ? (FORMAT PARQUET)", [str(src)])
            counts = copy_period(db, src, dst)
            self.assertEqual(list(counts.values()), [4, 2, 1, 2, 1, 1])
            actual = db.execute("SELECT item_idx, is_target FROM read_parquet(?) ORDER BY event_id",
                                [str(dst)]).fetchall()
            self.assertEqual(actual, [(2, False), (2, False), (1, False), (3, True)])

    def test_only_selected_ct_thresholds_pass_to_confirmation(self):
        selection = {"budgets": [{"fraction": .5, "kind": "informed", "selection": {"candidate": "x"}},
                                 {"fraction": .25, "kind": "age", "selection": {"candidate": "y"}},
                                 {"fraction": .5, "kind": "age", "selection": None}],
                     "thresholds": {"x": .3, "y": .7}, "correction": {"candidate": "H10"}}
        chosen = select_decisions(selection)
        self.assertEqual(chosen["thresholds"], {"x": .3})
        self.assertNotIn("correction", chosen)
        self.assertIn("correction", select_decisions(selection, True))

    def test_paired_contrasts_keep_whole_user_counts(self):
        b = Paired(np.array([2, 2, 2, 5]), repeats=1000)
        diffs = b.difference({"ndcg@10": np.array([1., 1., 1., -1.])}, {"ndcg@10": np.zeros(4)}, .9875)
        self.assertEqual(diffs["ndcg@10"]["difference"], .5)
        self.assertEqual(diffs["ndcg@10"]["interval"], [-1., 1.])

    def test_duplicate_or_insufficient_pool_fails_before_sampling(self):
        with self.assertRaises(ValueError):
            choose_users([(1, 21), (1, 45)], set(), 1, 42, 20)
        with self.assertRaises(ValueError):
            choose_users([(1, 10), (2, 20)], {2}, 1, 42, 20)


if __name__ == "__main__":
    unittest.main()
