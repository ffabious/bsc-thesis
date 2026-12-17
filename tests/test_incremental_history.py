import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cache_ranker import Lookup
from diagnostics.incremental_history import VoteReplay, compile_kernel
from history_candidates import HistoryCandidates


@unittest.skipUnless(shutil.which(os.environ.get("CXX", "c++")), "C++17 compiler unavailable")
class IncrementalHistoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.library = compile_kernel(cls.temp.name)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        rng = np.random.default_rng(42)
        shape = (190, 16)
        ids = np.zeros(shape, dtype=np.int32)
        for i in range(2, len(ids)):
            ids[i] = rng.choice(np.arange(2, len(ids)), 16, replace=False)
        counts = rng.integers(1, 4, size=shape, dtype=np.int32)
        counts[:2] = 0
        self.lookup = Lookup(ids, counts, counts.sum(1), np.arange(len(ids)))

    def test_interleaved_users_ties_and_multi_event_expiry(self):
        rng = np.random.default_rng(74)
        users = rng.integers(0, 5, size=1024)
        current = [[] for _ in range(5)]
        windows = []
        history = []
        for i, u in enumerate(users):
            shift = 52 if i % 47 == 0 else int(rng.integers(1, 6))
            current[u].extend(rng.integers(1, 190, shift).tolist())
            history.append(len(current[u]))
            windows.append(([0]*50 + current[u])[-50:])
        windows = np.array(windows, dtype=np.int32)
        expected = np.stack([HistoryCandidates(self.lookup).get(w) for w in windows])
        for method in ["rebuild", "canonical_ties"]:
            replay = VoteReplay(self.library, self.lookup, users, history, windows, method)
            for stop in [1, 3, 8, 177, 512, len(users)]:
                replay.step(stop)
            info = replay.finish()
            np.testing.assert_array_equal(replay.output, expected)
            if method == "canonical_ties":
                self.assertGreater(info["canonical_rescores"], 0)
                self.assertGreater(info["incremental"], 800)
                self.assertEqual(info["rebuilds"] + info["incremental"], len(users))
            with self.assertRaises(ValueError):
                replay.step(len(users))

    def test_changed_prefix_triggers_rebuild_and_empty_lookup_uses_popularity(self):
        self.lookup.ids.fill(0)
        self.lookup.counts.fill(0)
        self.lookup.totals.fill(0)
        w = np.zeros((3, 50), dtype=np.int32)
        w[0, -1] = 2
        w[1, -2:] = [4, 5]
        w[2, -3:] = [4, 5, 6]
        r = VoteReplay(self.library, self.lookup, [0, 0, 0], [1, 2, 3], w, "canonical_ties")
        r.step(3)
        info = r.finish()
        self.assertEqual(info["rebuilds"], 2)
        self.assertEqual(info["incremental"], 1)
        self.assertEqual(list(r.output[2, :4]), [6, 5, 4, 189])

    def test_invalid_shapes_and_indices_are_rejected(self):
        for w in (np.zeros((1, 49)), np.full((1, 50), 200)):
            with self.assertRaises(ValueError):
                VoteReplay(self.library, self.lookup, [0], [1], w, "canonical_ties")


if __name__ == "__main__":
    unittest.main()
