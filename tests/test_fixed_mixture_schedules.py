import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/diagnostics"))
from fixed_mixture_schedules import FixedMixture
from matched_refresh_blocks import allocate


class TwoBranchTest(unittest.TestCase):
    def setUp(self):
        self.stream = {"users": np.array([3, 5, 3, 3, 3, 5, 3]), "timestamp": np.arange(7)*50,
                       "history": np.array([20, 12, 21, 22, 23, 14, 24]),
                       "queries": np.column_stack((np.zeros((7,49), dtype=int), np.arange(7)+2))}
        self.config = {"alpha":.4, "chosen":{"fixed":{"name":"second"}}}
        self.calls = []
        calls = self.calls

        class Branches:
            def scores(self, x, cache, update, alpha):
                if update:
                    cache.fill(x[0,-1])
                calls.append((int(x[0,-1]),int(cache[0,0]),alpha))
                # The changing short branch reranks all items even when the long branch stays fixed.
                items = torch.arange(110,dtype=torch.float32)
                return (-(items-int(x[0,-1])).abs())[None]
        self.base = Branches()

    def evaluate(self, key):
        service = FixedMixture(self.base, self.stream, None, None, self.config, None, key)
        return list(zip(*(service.serve(i) for i in range(len(self.stream["users"])))))

    def test_long_branch_hit_does_not_reuse_the_returned_list(self):
        results, actions, _ = self.evaluate("never")
        self.assertEqual(list(actions), [True,True,False,False,False,False,False])
        self.assertEqual(self.calls,[(i+2,u,.4) for i,u in enumerate([2,3,2,2,2,3,2])])
        self.assertEqual([x[0] for x in results],list(range(2,9)))

    def test_fixed_slot_uses_listener_local_request_count(self):
        _, flags, refs = self.evaluate("fixed")
        selected, actions = allocate(self.stream["users"], position=1)
        np.testing.assert_array_equal(refs,selected)
        np.testing.assert_array_equal(flags,actions)

    def test_event_trigger_uses_history_size_including_skips(self):
        _, flags, refs = self.evaluate("hybrid_2_300")
        self.assertEqual(list(flags), [True,True,False,True,False,True,True])
        self.assertEqual(list(refs), [0,1,0,3,3,5,6])


if __name__ == "__main__":
    unittest.main()
