import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from continuous_service import Activity, Service


class ContinuousServiceTest(unittest.TestCase):
    def test_activity_time_boundaries_and_ties(self):
        clock = Activity((np.array([5, 5, 2]), np.array([3, 10, 4])))
        self.assertEqual(clock.counts(5, 3603), (2, 2))
        self.assertEqual(clock.counts(5, 3604), (1, 2))
        clock.add(5, 3604, 3)
        self.assertEqual(clock.counts(5, 3605), (4, 5))
        self.assertEqual(clock.counts(2, 86404), (0, 1))
        self.assertEqual(clock.counts(2, 86405), (0, 0))

    def test_real_cache_state_survives_other_users_and_copied_outputs(self):
        s = {"users": np.array([0, 1, 0, 1, 0]), "timestamp": np.array([0, 1, 50, 80, 240]),
             "history": np.array([10, 8, 11, 12, 12])}
        fresh = lambda i: np.arange(100) + i
        sequence = Service("events_3", s, fresh, None, None, None, {})
        answers = []
        for i in range(5):
            out, update = sequence.serve(i)
            answers.append((out[0], update))
            out[0] = 9999
        self.assertEqual(answers, [(0, True), (1, True), (0, False), (3, True), (0, False)])
        expiry = Service("time_240", s, fresh, None, None, None, {})
        self.assertEqual([expiry.serve(i)[1] for i in range(5)], [True, True, False, False, True])


if __name__ == "__main__":
    unittest.main()
