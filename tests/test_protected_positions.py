import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from protected_positions import protected_list
from personal_continuations import Continuations


class ProtectedPositionsTest(unittest.TestCase):
    def test_only_older_positions_change_even_when_scattered(self):
        profile = Continuations(512, 27, [(27, 150), (13, 47), (90, 233), (6, 9), (555, 3)])
        base = np.arange(100, dtype=np.int32)
        window = np.array([3, 5, 27])
        row = protected_list(profile, base, window, freeze_recent=True, add_tail=False)
        expected = base.copy()
        expected[[4, 11, 88]] = [148, 4, 11]
        np.testing.assert_array_equal(row, expected)
        row = protected_list(profile, base, window, freeze_recent=True, add_tail=True)
        expected[[4, 11, 88]] = [148, 4, 553]
        np.testing.assert_array_equal(row, expected)
        self.assertEqual(list(profile.links)[0], 27)

    def test_no_replaceable_slot_and_existing_successor(self):
        base = np.arange(100, dtype=np.int32)
        window = np.array([2, 4])
        only_top = Continuations(512, 4, [(4, 500), (5, 7)])
        row = protected_list(only_top, base, window, freeze_recent=False, add_tail=True)
        np.testing.assert_array_equal(base, row)
        known = Continuations(512, 4, [(4, 99), (5, 7)])
        row = protected_list(known, base, window, freeze_recent=True, add_tail=False)
        self.assertEqual((row[3], row[97]), (97, 3))
        self.assertEqual(set(row), set(base))

    def test_random_sequences_preserve_all_novel_and_locked_positions(self):
        rng = np.random.default_rng(42)
        history, profile = [], Continuations(128)
        for i in range(600):
            base = rng.choice(1100, 100, replace=False).astype(np.int32)
            window, familiar = np.array(history[-50:], dtype=np.int32), set(history)
            for lock in (False, True):
                for tail in (False, True):
                    initial = base.copy()
                    result = protected_list(profile, base, window, freeze_recent=lock, add_tail=tail)
                    np.testing.assert_array_equal(base, initial)
                    self.assertEqual(result[0], base[0])
                    self.assertEqual(len(set(result)), 100)
                    self.assertTrue(set(base[:10]) <= set(result))
                    changed = result != base
                    for changed_items in (result[changed], base[changed]):
                        self.assertTrue(set(changed_items+2) <= familiar)
                        if lock:
                            self.assertFalse(set(changed_items+2).intersection(window))
            item = 1 if i % 23 == 0 else int(rng.integers(2, 1102))
            profile.observe(item, 1)
            history.append(item)


if __name__ == "__main__":
    unittest.main()
