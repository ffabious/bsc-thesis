import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diagnostics.measure_aligned_reuse import PrefixEncoder, measure, prefix_summary, shared_prefix, validate_scores
from sasrec import SASRec


class AlignedReuseTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)
        self.model = SASRec(32, length=5, dim=8, heads=2, blocks=2).eval().requires_grad_(False)
        self.windows = np.array([[0, 0, 0, 7, 7], [0, 0, 7, 7, 7], [7, 7, 7, 3, 4],
                                 [7, 7, 3, 4, 5], [7, 7, 3, 4, 5], [8, 7, 3, 4, 5]])

    def test_padding_and_matching_suffix_do_not_allow_partial_reuse(self):
        for i, count in enumerate([0, 0, 2, 5, 0]):
            self.assertEqual(shared_prefix(self.windows[i], self.windows[i + 1]), count)

    @torch.inference_mode()
    def test_append_eviction_repeated_prefix_and_full_hit(self):
        encoder = PrefixEncoder(self.model)
        entry = None
        for row in self.windows:
            x = torch.as_tensor(row[None])
            entry = encoder.update(row, x, entry)
            torch.testing.assert_close(entry[2], self.model(x), atol=1e-5, rtol=1e-5)
            rebuilt = encoder.update(row, x, None)
            for kv, expected in zip(entry[1], rebuilt[1]):
                torch.testing.assert_close(kv, expected, atol=1e-5, rtol=1e-5)

    def test_user_boundaries_and_skipped_refreshes(self):
        windows = self.windows[[2, 2, 3, 4, 5]]
        users = np.array([4, 7, 4, 7, 4])
        summary = prefix_summary(windows, users, np.array([True, True, False, True, True]))
        self.assertEqual(summary, {"refreshes": 4, "initial": 2, "subsequent": 2,
                                   "nonempty_prefix": 1, "unchanged_windows": 0,
                                   "reusable_positions": 2, "nonpadding_positions": 10})
        result = measure(self.model, windows, users)
        self.assertTrue(result["within_tolerance"])
        self.assertEqual(result["score_check"]["sample_windows"], 2)

    def test_inference_only(self):
        with self.assertRaises(ValueError):
            PrefixEncoder(self.model.train())

    @torch.inference_mode()
    def test_score_tolerance_order_and_membership_are_distinct(self):
        model = SASRec(101, length=5, dim=4, heads=2, blocks=1).eval()
        # Two output vectors pick different columns in the embedding table.
        scores = torch.arange(101, 0, -1, dtype=torch.float32)
        model.item.weight[2:, 0] = scores
        model.item.weight[2:, 1] = scores
        original, candidate = torch.eye(4)[:1], torch.eye(4)[1:2]
        model.item.weight[2 + 19, 1] = 83.5
        check = validate_scores(model, original, candidate, np.array([0]))
        self.assertEqual(check["scores_outside_tolerance"], 1)
        self.assertEqual(check["top10_order_changes"], 0)
        self.assertEqual(check["top100_order_changes"], 1)
        self.assertEqual(check["top100_membership_changes"], 0)
        model.item.weight[2 + 100, 1] = 102
        check = validate_scores(model, original, candidate, np.array([0]))
        self.assertEqual(check["top10_order_changes"], 1)
        self.assertEqual(check["top100_membership_changes"], 1)


if __name__ == "__main__":
    unittest.main()
