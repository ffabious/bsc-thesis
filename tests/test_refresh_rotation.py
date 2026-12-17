import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/diagnostics"))
from refresh_rotation import compare, phases


class RotationTest(unittest.TestCase):
    def test_every_schedule_up_to_eight_requests(self):
        for size in range(1, 9):
            for rest in itertools.product([False, True], repeat=size-1):
                flags = np.array([True, *rest])
                intervals = np.diff(np.r_[np.flatnonzero(flags), size])
                result = phases(flags)
                self.assertEqual(result.shape, (size, len(intervals)))
                for shift in range(len(intervals)):
                    spans = np.roll(intervals, -shift)
                    expected = np.repeat(np.cumsum(spans)-spans, spans)
                    np.testing.assert_array_equal(result[:, shift], expected)

    def test_interleaving_tied_targets_and_unknown_candidates(self):
        users = np.array([2, 4, 3, 2, 4, 2, 2, 2])
        stream = {"users": users, "target_request": np.array([0, 3, 5, 5, 7]),
                  "targets": np.array([2, 2, 2, 202, 302])}
        lists = np.arange(800).reshape(8, 100)
        lists[5, 0] = 200
        lists[6, 39] = 300
        flags = np.array([True, True, True, False, False, True, False, False])
        # User 2 refreshes at local slots 0 and 2, and at 0 and 3 under the other phase.
        expected = np.array([1, 1, 101, 1, 101])
        values, counts = compare(stream, lists, flags, expected)
        self.assertEqual(counts["target_phases"], 10)
        self.assertEqual(counts["listener_phases"], 4)
        self.assertEqual(counts["listeners_with_varying_schedule"], 1)
        np.testing.assert_array_equal(values["ndcg@10"][1], [1, 1, .5, .5, 0])
        np.testing.assert_array_equal(values["recall@100"][1], [1, 1, .5, .5, .5])

    def test_no_use_of_a_missing_initial_cache(self):
        for flags in ([], [False, True]):
            with self.assertRaises(ValueError):
                phases(np.array(flags, dtype=bool))


if __name__ == "__main__":
    unittest.main()
