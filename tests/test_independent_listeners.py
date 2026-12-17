import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from select_independent_listeners import choose_users


class IndependentListenerTest(unittest.TestCase):
    def test_only_eligible_prior_users_affect_selection(self):
        pool = [(uid, 10 + uid) for uid in range(24)]
        exclusions = {11, 12, 13, 14}
        chosen, size = choose_users(pool, exclusions, 10, 4, 20)
        self.assertEqual(size, 10)
        self.assertEqual({u for u, _ in chosen}, {10, *range(15, 24)})
        flipped, _ = choose_users(list(reversed(pool)), exclusions, 10, 4, 20)
        self.assertEqual(chosen, flipped)

    def test_duplicate_or_insufficient_pool_fails_before_sampling(self):
        with self.assertRaises(ValueError):
            choose_users([(1, 21), (1, 45)], set(), 1, 42, 20)
        with self.assertRaises(ValueError):
            choose_users([(1, 10), (2, 20)], {2}, 1, 42, 20)


if __name__ == "__main__":
    unittest.main()
