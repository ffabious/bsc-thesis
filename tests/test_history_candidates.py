import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from history_candidates import HistoryCandidates, history_stream
from cache_ranker import Lookup, request_inputs


class HistoryCandidatesTest(unittest.TestCase):
    def setUp(self):
        neighbors = np.zeros((138, 16), dtype=np.int32)
        counts = np.zeros_like(neighbors)
        neighbors[115, :2] = [121, 122]
        neighbors[116, :2] = [125, 121]
        counts[115, :2] = [3, 3]
        counts[116, :2] = [5, 3]
        totals = np.full(138, 10, dtype=np.int32)
        totals[:2] = 0
        self.lookup = Lookup(neighbors, counts, totals, np.arange(138, 0, -1))
        self.search = HistoryCandidates(self.lookup)

    def test_vote_aggregation_and_order(self):
        window = np.zeros(50, dtype=int)
        window[-4:] = [117, 117, 115, 116]
        result = self.search.get(window)
        self.assertEqual(len(set(result)), 100)
        self.assertEqual(list(result[:8]), [116, 115, 117, 121, 125, 122, 2, 3])
        # Moving the earlier vote back ten positions halves its weight.
        window[-2] = 117
        window[-12] = 115
        self.assertEqual(list(self.search.get(window)[:6]), [116, 117, 115, 125, 121, 122])

    def test_fallback_and_ties(self):
        row = np.zeros(50, dtype=int)
        row[-1] = 1
        self.assertEqual(self.search.get(row).tolist(), list(range(2, 102)))
        row[-1] = 115
        self.assertEqual(self.search.get(row)[:3].tolist(), [115, 121, 122])

    def test_history_mode_never_uses_saved_encoder_outputs(self):
        x = np.zeros((2, 50), dtype=int)
        x[:, -1] = [115, 116]
        s = dict(users=np.array([9, 9]), queries=x, history=np.array([12, 14]), timestamp=np.array([5, 90]),
                 lists=None, refs=np.array([0, 0]), cached_ranks=np.array([1]))
        local = history_stream(s, self.lookup)
        base, _, elapsed, missed = request_inputs(local, np.array([1, 0, 1]))
        self.assertEqual(list(base[:, 0]), [116, 115, 116])
        self.assertFalse(elapsed.any() or missed.any())
        self.assertNotIn("cached_ranks", local)


class FillFromCacheTest(unittest.TestCase):
    def test_packs_history_first_with_known_distinct_ids(self):
        from history_candidates import fill_from_cache
        base = np.tile(np.arange(2, 102), (3, 1))
        windows = np.array([[0, 105, 2, 104, 105], [5, 6, 5, 4, 3], [0, 0, 0, 0, 1]])
        for i, row in enumerate(fill_from_cache(base, windows)):
            expected = list(dict.fromkeys(x for x in [*windows[i, ::-1], *base[i]] if x >= 2))
            self.assertEqual(list(row), expected[:100])
        with self.assertRaises(ValueError):
            fill_from_cache(np.ones_like(base), windows)


if __name__ == "__main__":
    unittest.main()
