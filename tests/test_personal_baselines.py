import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from personal_baselines import RULES, check_ranking, personal_ranking
from personal_continuations import Continuations


class PersonalBaselinesTest(unittest.TestCase):
    def setUp(self):
        self.popular = list(range(2, 102))
        self.lookup = SimpleNamespace(ids=np.zeros((1000, 16), dtype=np.int32))
        self.lookup.ids[5, :4] = [8, 7, 12, 14]

    def test_priority_deduplication_and_no_writes(self):
        pairs = [(5, 12), (16, 5), (17, 91)]
        profile = Continuations(512, 5, pairs)
        window = np.array([4, 1, 7, 4, 5])
        expected = [[5, 4, 7, 17, 16], [12, 5, 4, 7, 17, 16], [12, 5, 4, 7, 8, 14, 17, 16]]
        for k, prefix in zip(RULES, expected):
            result = personal_ranking(profile, window, self.lookup, self.popular, k)
            self.assertEqual(list(result[:len(prefix)]+2), prefix)
            check_ranking(profile, window, self.lookup, self.popular, k, result)
            self.assertEqual(len(set(result)), 100)
            self.assertEqual(list(profile.links.items()), pairs)

    def test_unknown_last_and_no_observed_candidates(self):
        profile = Continuations(512, 1)
        for k in RULES:
            result = personal_ranking(profile, np.array([0, 0, 1]), self.lookup, self.popular, k)
            np.testing.assert_array_equal(result, np.arange(100))

    def test_no_first_answer_from_the_next_observation(self):
        profile = Continuations(512, 5, [(5, 200)])
        past = np.array([3, 5])
        result = personal_ranking(profile, past, self.lookup, self.popular, "personal")
        profile.observe(500, 1)
        self.assertEqual(result[0], 198)
        self.assertNotIn(498, result)

    def test_truncate_after_priority_order_and_check_input_consistency(self):
        p = Continuations(512, 5, [(k, 2) for k in range(120, 632)])
        x = np.arange(54, 4, -1)
        for key in RULES:
            out = personal_ranking(p, x, self.lookup, self.popular, key)
            check_ranking(p, x, self.lookup, self.popular, key, out)
        with self.assertRaises(ValueError):
            personal_ranking(p, np.array([1]), self.lookup, self.popular, "recency")


if __name__ == "__main__":
    unittest.main()
