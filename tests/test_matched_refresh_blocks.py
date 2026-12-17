import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from matched_refresh_blocks import GROUPS, allocate, complete_blocks, keep_columns, quota_check


class MatchedBlockTest(unittest.TestCase):
    def test_equal_per_user_updates_even_with_incomplete_tails(self):
        users = np.array([2, 1, 2, 2, 1, 0, 2, 1, 2, 2, 1, 2, 2, 1, 2])
        complete = complete_blocks(users)
        for pos in range(3):
            refs, flags = allocate(users, position=pos)
            self.assertEqual(quota_check(users, flags, complete), 6)
            self.assertTrue(np.all(users[refs] == users))
            self.assertTrue(np.all(refs <= np.arange(len(refs))))
        for value in (0., 1.):
            _, flags = allocate(users, lambda i, c: value, .5)
            self.assertEqual(quota_check(users, flags, complete), 6)

    def test_extending_a_stream_cannot_change_existing_decisions(self):
        users = np.array([1, 1, 2, 3, 2, 1, 1, 1, 1])
        fn = lambda i, prev: float((i - prev) % 3 == 2)
        ref, action = allocate(users, fn, .5)
        for stop in range(1, len(users)):
            a, b = allocate(users[:stop], fn, .5)
            np.testing.assert_array_equal(a, ref[:stop])
            np.testing.assert_array_equal(b, action[:stop])

    def test_forced_position_and_exhausted_budget_do_not_call_predictor(self):
        asked = []
        def prediction(i, previous):
            asked.append((i, previous))
            return float(i == 1)
        _, flags = allocate(np.ones(7, dtype=int), prediction, .5)
        self.assertEqual(asked, [(1, 0), (4, 1), (5, 1)])
        self.assertEqual(list(np.flatnonzero(flags)), [0, 1, 6])

    def test_mask_dimensions_preserve_network_width(self):
        self.assertEqual([int(keep_columns(k).sum()) for k in GROUPS], [8, 12, 14, 18])
        for k in GROUPS:
            self.assertEqual(len(keep_columns(k)), 18)


if __name__ == "__main__":
    unittest.main()
