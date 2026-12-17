import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from personal_continuations import Continuations, initialize


class PersonalContinuationsTest(unittest.TestCase):
    def test_links_overwrite_and_expire_on_write_only(self):
        state = Continuations(2)
        for item in (2, 3, 2):
            state.observe(item, 1)
        self.assertEqual(list(state.links.items()), [(2, 3), (3, 2)])
        state.revise(np.arange(100, 200), np.array([2]))
        self.assertEqual(list(state.links.keys()), [2, 3])
        state.observe(4, 1)
        state.observe(5, 1)
        self.assertEqual(list(state.links.items()), [(2, 4), (4, 5)])

    def test_no_current_group_until_observed(self):
        state = Continuations(128, 7, [(7, 810)])
        base = np.arange(100)
        changed, moved, inserted, added = state.revise(base, np.array([7]))
        self.assertEqual((moved, inserted, added), (True, True, 0))
        self.assertEqual(changed[1], 808)
        state.observe(1000, 3)
        self.assertEqual(state.links[7], 1000)
        np.testing.assert_array_equal(base, np.arange(100))

    def test_unknown_and_simultaneous_events_break_links(self):
        state = Continuations(128, 45, single_only=True)
        for item, size in ((6, 2), (7, 1), (1, 1), (8, 1), (9, 1)):
            state.observe(item, size)
        self.assertEqual(list(state.links.items()), [(8, 9)])

    def test_promote_at_most_once_and_protect_window_and_first_ten(self):
        state = Continuations(128, 200, [(j, j+2) for j in range(200, 300)])
        base = np.arange(100)
        history = np.r_[np.arange(53, 102), 200]
        changed, promoted, inserted, extra = state.revise(base, history)
        self.assertEqual((promoted, inserted, extra), (True, True, 16))
        self.assertEqual((len(changed), len(set(changed))), (100, 100))
        self.assertTrue(set(base[:10]) <= set(changed))
        self.assertTrue(set(range(51, 100)) <= set(changed))
        self.assertEqual(changed[1], 200)
        np.testing.assert_array_equal(changed[-16:], np.arange(297, 281, -1))

    def test_no_tail_effect_on_top_ten_or_existing_successor_loss(self):
        state = Continuations(128, 130, [(131, 900), (130, 62)])
        before = np.arange(100)
        after, moved, new, n = state.revise(before, np.array([130]), tail=0)
        self.assertEqual((moved, new, n), (True, False, 0))
        self.assertEqual(set(after), set(before))
        self.assertEqual(after[1], 60)
        tail, *_ = state.revise(before, np.array([130]), promote=False)
        np.testing.assert_array_equal(tail[:10], before[:10])
        self.assertEqual(tail[-1], 129)
        tied, move, *_ = state.revise(before, np.array([62, 130]), tail=0)
        self.assertFalse(move)
        np.testing.assert_array_equal(tied, before)

    def test_user_memories_are_separate_and_recent(self):
        pairs = [(i, i+1) for i in range(5, 100)]
        state = initialize(({1: (3, 1, 5), 2: (4, 2, 5)}, {False: {1: pairs, 2: pairs}}), 32)
        self.assertEqual(list(state[1].links.items()), pairs[-32:])
        state[1].observe(900, 1)
        self.assertNotIn(3, state[2].links)


if __name__ == "__main__":
    unittest.main()
