import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/diagnostics"))
from packed_personal_memory import Packed, kernel
from personal_continuations import Continuations


@unittest.skipUnless(shutil.which(os.environ.get("CXX", "c++")), "A C++17 compiler is required for native parity")
class PackedMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.lib = kernel(cls.folder.name)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_slide_overflow_and_unknowns_for_both_capacities(self):
        rng = np.random.default_rng(42)
        for capacity in (128, 512):
            profiles = {u: Continuations(capacity) for u in (3, 5)}
            past = {u: np.zeros(50, dtype=np.int32) for u in profiles}
            packed = Packed(self.lib, profiles, capacity)
            self.assertEqual(packed.stride, capacity*8+8)
            for i in range(2600):
                user = 3 if i % 2 else 5
                window = past[user]
                base = rng.choice(1100, 100, replace=False).astype(np.int32)
                if i % 10 == 0:
                    base = np.arange(100, dtype=np.int32)
                source = base.copy()
                expected = profiles[user].revise(base, window)[0]
                actual = packed.revise(user, window, base)
                np.testing.assert_array_equal(expected, actual)
                np.testing.assert_array_equal(base, source)
                group = rng.integers(2, 1102, 1 + (i % 3), dtype=np.int32)
                if i % 13 == 0:
                    group[-1] = 1
                item = int(group[-1])
                profiles[user].observe(item, len(group))
                packed.observe(user, item)
                past[user] = np.r_[window, group][-50:]
            packed.check(profiles)
            self.assertTrue(all(len(p.links) == capacity for p in profiles.values()))

    def test_successor_placement_and_history_protection(self):
        base = np.arange(100, dtype=np.int32)
        window = np.r_[np.arange(53, 102), 900].astype(np.int32)
        for item in (2, 3, 4, 12, 51, 52, 54, 95, 101, 2000, 900):
            pairs = [(1200+i, 1900+i) for i in range(120)] + [(900, item)]
            pr = Continuations(128, 900, pairs)
            packed = Packed(self.lib, {10: pr}, 128)
            np.testing.assert_array_equal(packed.revise(10, window, base), pr.revise(base, window)[0])
            packed.check({10: pr})

    def test_reject_inconsistent_recent_state_and_array_layout(self):
        packed = Packed(self.lib, {3: Continuations(128, 500)}, 128)
        window, base = np.zeros(50, dtype=np.int32), np.arange(100, dtype=np.int32)
        with self.assertRaises(ValueError):
            packed.revise(3, window, base)
        window[-1] = 500
        for wrong in (base.astype(np.int64), base[::2], base[::-1], base[:-1]):
            with self.assertRaises(ValueError):
                packed.revise(3, window, wrong)
        with self.assertRaises(ValueError):
            packed.observe(3, 1 << 35)


if __name__ == "__main__":
    unittest.main()
