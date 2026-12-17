import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from replay_hybrid_lags import effects, fresh_weight, one_day_breakdown, same_contributions, score, validation_rows
from replay_hybrid_sasrec import naive_ranks
from sasrec import SASRec


class HybridLagsTest(unittest.TestCase):
    def test_only_fresh_ct_weight_is_used(self):
        chosen = {"name": "always", "alpha": .4, "curve": [
            {"alpha": .4, "metrics": {"ndcg@10": .2}}, {"alpha": .7, "metrics": {"ndcg@10": .2}}]}
        selection = {"selected_on": "controller_train", "policies": [{"name": "never", "alpha": .7}, chosen]}
        self.assertEqual(fresh_weight(selection), .4)
        chosen["alpha"] = .7
        with self.assertRaises(ValueError):
            fresh_weight(selection)
        chosen["alpha"] = .4
        selection["selected_on"] = "policy_valid"
        with self.assertRaises(ValueError):
            fresh_weight(selection)

    def test_validation_is_strictly_past_and_user_aligned(self):
        data = {"split_idx": np.array([1, 2]), "users": np.array([0, 1]), "source_row": np.array([0, 0]),
                "timestamp": np.array([7, 12]), "refs": np.array([[0, 2], [0, 1]]),
                "query_users": np.array([0, 1, 1]), "query_last_timestamp": np.array([5, 6, 9]),
                "lag_seconds": np.array([[0, 0], [1, 5]]), "targets": np.array([4, 5]),
                "ranks": np.array([[3, 10], [4, 11]])}
        splits = ["controller_train", "policy_valid"]
        refs, users, targets, _ = validation_rows(data, splits)
        self.assertEqual((refs.tolist(), users.tolist(), targets.tolist()), ([[2], [1]], [1], [5]))
        with self.assertRaises(ValueError):
            validation_rows(data, ["controller_train", "test"])
        data["query_last_timestamp"][1] = 7
        with self.assertRaises(ValueError):
            validation_rows(data, splits)
        data["refs"][1, 1] = 0
        with self.assertRaises(ValueError):
            validation_rows(data, splits)

    def test_compressed_references_keep_recent_inputs_fresh(self):
        torch.manual_seed(2)
        models = {k: SASRec(24, length=4, dim=8, heads=2, blocks=2, dropout=0).eval()
                  for k in ("long", "recent")}
        configs = {"long": {}, "recent": {"context_keep": 2}}
        x = np.array([[0, 0, 0, 4], [0, 0, 4, 3], [0, 4, 3, 5], [4, 3, 5, 7], [3, 5, 7, 8]])
        refs = np.array([[4, 3, 4, 3], [2, 0, 2, 1], [1, 0, 1, 0]])
        y = np.array([5, 2, 5, 3])
        actual, counts = score(models, x, refs, y, .4, "cpu", 3, 1e-8)
        self.assertEqual(counts["recent_snapshots"], 2)
        for i, row in enumerate(refs):
            expected = naive_ranks(models, configs, x, row, refs[0], y, np.full(4, .4), "cpu", 1e-8)
            np.testing.assert_array_equal(actual[i], expected)

    def test_loss_reduction_subtracts_the_fresh_advantage(self):
        long = np.array([[1, 1], [101, 101]])
        hybrid = np.array([[1, 101], [1, 101]])
        recent = np.array([101, 101])
        row = effects(long, hybrid, recent, np.array([1, 2]), [{"lag": 0}, {"lag": 1}], 42)[1]
        for metric in ("ndcg@10", "recall@100"):
            self.assertEqual(row["long_loss"][metric]["difference"], 1.)
            self.assertEqual(row["hybrid_loss"][metric]["difference"], 0.)
            self.assertEqual(row["loss_reduction"][metric]["difference"], 1.)
            self.assertEqual(row["hybrid_minus_recent"][metric]["difference"], .5)
        self.assertFalse(same_contributions(np.array([1, 101]), np.array([101, 1])))
        self.assertFalse(same_contributions(np.array([100]), np.array([101])))
        self.assertTrue(same_contributions(np.array([20, 200]), np.array([25, 201])))

    def test_rank_transitions_and_exclusive_history_groups(self):
        long = np.array([[1, 1, 1, 1], [51, 101, 2, 1]])
        hybrid = np.array([[1, 1, 1, 1], [11, 10, 100, 101]])
        recent = np.array([10, 100, 101, 11])
        windows = np.array([[2, 4], [3, 2], [4, 5], [5, 5]])
        targets = np.array([4, 3, 9, 5])
        conds = [{"unit": "fresh", "lag": 0}, {"unit": "seconds", "lag": 86400}]
        result = one_day_breakdown(long, hybrid, recent, windows, targets, conds)
        self.assertEqual(result["recent_rows_by_mixture_columns"], [[0, 1, 0], [1, 0, 1], [0, 1, 0]])
        groups = list(result["ndcg_by_fresh_history"].values())
        self.assertEqual([x["targets"] for x in groups], [2, 1, 1])
        expected = effects(long, hybrid, recent, np.array([0, 0, 1, 1]), conds, 42)[1]
        self.assertAlmostEqual(sum(x["contribution_to_loss_reduction"] for x in groups),
                               expected["loss_reduction"]["ndcg@10"]["difference"])


if __name__ == "__main__":
    unittest.main()
