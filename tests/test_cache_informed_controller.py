import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cache_informed_controller import CacheFeatures, DAY, FEATURES, PV_START, TUNE_START, boundaries, substream
from cache_ranker import Lookup


class InformedControllerTest(unittest.TestCase):
    def setUp(self):
        times = TUNE_START + np.array([0, 5, 10, 15, 20, 25])
        self.s = dict(users=np.array([0, 0, 0, 0, 1, 1]), timestamp=times, history=np.arange(4, 10),
                      last_input_timestamp=times - 5, group_size=np.ones(6, dtype=int),
                      split_idx=np.ones(6, dtype=int),
                      target_request=np.array([0, 1, 2, 2, 3, 5]),
                      targets=np.array([7, 4, 5, 7, 2, 6]), target_event_ids=np.arange(6),
                      queries=np.array([[0, 0, 0, 4], [0, 0, 4, 8], [0, 4, 8, 4],
                                        [4, 8, 4, 4], [0, 0, 0, 1], [1, 1, 1, 1]]))
        ids = np.zeros((160, 16), dtype=int)
        counts = np.zeros_like(ids)
        ids[4, 0], counts[4, 0] = 12, 4
        totals = np.zeros(160); totals[4] = 16
        self.lookup = Lookup(ids, counts, totals, totals)
        self.top = np.tile(np.arange(100, dtype=np.int32), (6, 1))

    def features(self):
        return CacheFeatures(self.s, np.array([0]), np.array([TUNE_START-5]), self.lookup, self.top)

    def test_batch_and_online_features_agree_with_unknown_and_repeated_items(self):
        feat = self.features()
        i, prev = np.array([2, 3, 5]), np.array([0, 1, 4])
        rows = feat.matrix(i, prev)
        np.testing.assert_allclose(rows, np.array([feat.row(a, b) for a, b in zip(i, prev)]), atol=1e-14)
        extra = rows[0, len(FEATURES):]
        np.testing.assert_allclose(extra, [np.log(2), 0, np.log(17), .25, .5, 1/np.log2(8),
                                           1/np.log2(8), 0, 1, 1])
        np.testing.assert_array_equal(rows[-1, len(FEATURES):], 0)
        self.assertAlmostEqual(rows[1, len(FEATURES)+6], .5)

    def test_current_answer_and_future_lists_do_not_enter_a_decision(self):
        original = self.features().row(2, 0)
        self.top[2:] = 400
        self.s["targets"][:] = 0
        self.s["queries"][3:] = 7
        self.s["group_size"][2:] = 10
        np.testing.assert_array_equal(original, self.features().row(2, 0))

    def test_training_rejects_cross_user_or_nonpast_states(self):
        f = self.features()
        for i, prev in [(0, 1), (2, 2), (5, 1), (5, -1)]:
            with self.assertRaises(ValueError):
                f.matrix(np.array([i]), np.array([prev]))

    def test_reset_and_target_mapping(self):
        part, _, _ = substream(self.s, TUNE_START+5, TUNE_START+15)
        self.assertEqual(list(part["target_request"]), [0, 1, 1])
        self.assertEqual(list(part["targets"]), [4, 5, 7])
        self.assertEqual(boundaries("history")[0], TUNE_START)
        with self.assertRaises(ValueError):
            substream(self.s, TUNE_START, PV_START+8*DAY)


if __name__ == "__main__":
    unittest.main()
