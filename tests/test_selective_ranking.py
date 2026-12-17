import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/diagnostics"))
from selective_ranking import SELECT, listener_mix, predict
from personal_continuations import Continuations


class SelectiveRankingTest(unittest.TestCase):
    def test_only_completed_pairs_enable_the_fast_rule(self):
        class Ranker:
            retriever = SimpleNamespace(popular=list(range(2, 102)))
            calls = 0

            def __call__(self, windows):
                self.calls += 1
                return np.arange(100, dtype=np.int32)[None]

        ranker = Ranker()
        lookup = SimpleNamespace(ids=np.zeros((200, 16), dtype=np.int32))
        s = Continuations(512, 3)
        window = np.array([3], dtype=np.int32)
        _, used = predict(SELECT, s, window, lookup, ranker)
        self.assertTrue(used)
        s.observe(77, 1)
        s.observe(3, 1)
        result, used = predict(SELECT, s, np.array([3, 77, 3]), lookup, ranker)
        self.assertFalse(used)
        self.assertEqual(result[0], 75)
        self.assertEqual(ranker.calls, 1)

    def test_match_listener_frequencies_on_requests_not_target_counts(self):
        users = np.array([0, 7, 7, 7, 0, 5])
        network = np.array([True, True, False, False, False, True])
        request = np.array([0, 2, 2, 3])
        mix = listener_mix(users, network, request, {"x": np.zeros(4)}, {"x": np.ones(4)})
        np.testing.assert_allclose(mix["x"], [.5, 1/3, 1/3, 1/3])


if __name__ == "__main__":
    unittest.main()
