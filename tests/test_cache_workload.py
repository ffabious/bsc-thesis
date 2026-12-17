import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cache_ranker import FEATURES, Lookup
from cache_workload import Workload, correction_cases, grid_cases, predecessor, select_budgets, stratified_sample
from replay_sasrec_policies import schedule
from sasrec import SASRec


class CacheWorkloadTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(45)
        n = 20
        self.s = {"users": np.arange(n) % 2, "split_idx": np.repeat([1, 2], 10),
                  "history": np.arange(n) * 2 + 50, "timestamp": np.arange(n) * 10 + 15,
                  "last_input_timestamp": np.arange(n) * 10, "group_size": np.full(n, 2),
                  "queries": np.random.default_rng(42).integers(2, 123, size=(n, 50), dtype=np.int32)}
        self.model = SASRec(125, dim=8, length=50, blocks=1, heads=2).eval().requires_grad_(False)
        self.lists = np.tile(np.arange(100, dtype=np.int32), (n, 1))
        self.base = [{"family": "always", "events": 0, "seconds": 0, "name": "always"},
                     {"family": "events", "events": 10, "seconds": 0, "name": "events_10"}]
        lookup = Lookup(np.zeros((127, 16), dtype=int), np.zeros((127, 16), dtype=int),
                        np.zeros(127, dtype=int), np.arange(127))
        model = {"features": FEATURES, "weights": [np.eye(len(FEATURES)).tolist(),
                 np.zeros(len(FEATURES)).tolist(), [np.ones(len(FEATURES)).tolist()], [0.]]}
        pairs = [schedule(self.s, p, 2) for p in self.base]
        self.cases = grid_cases(self.base, *zip(*pairs))
        self.work = Workload(self.s, self.lists, (np.array([], dtype=int), np.array([], dtype=int)),
                             lookup, {"cache": model, "history": model}, self.model, "ce1k", {})

    def test_stratified_counts_and_split_initialization(self):
        before = predecessor(self.s)
        self.assertEqual(list(before[:4]), [-1, -1, 0, 1])
        self.assertEqual(list(before[10:14]), [-1, -1, 10, 11])
        pool = np.arange(20)
        for c in self.cases:
            sample = stratified_sample(pool, c["flags"], 73, 42)
            self.assertEqual(int(c["flags"][sample].sum()), round(73*c["flags"].mean()))

    def test_timing_uses_prior_cache_and_common_samples(self):
        sample = np.arange(20)
        fn = self.work.operation(self.cases[1], sample)
        prior = fn(2)
        np.testing.assert_array_equal(prior, self.lists[0])
        self.lists[2] += 13
        np.testing.assert_array_equal(fn(2), prior)
        self.lists[2] -= 13
        measured = self.work.measure(self.cases + correction_cases(self.cases), sample, blocks=2, steps=10, warmup=2)
        self.assertEqual(measured["H10"]["sample_sha256"], measured["events_10"]["sample_sha256"])
        self.assertEqual(measured["H12"]["sample_sha256"], measured["events_10"]["sample_sha256"])
        self.assertTrue(all(row["mean_ms"] > 0 for row in measured.values()))

    def test_budget_selection_keeps_infeasible_cells_empty(self):
        def row(name, score, price):
            return {"name": name, "metrics": {"ndcg@10": score, "recall@100": score},
                    "cost": {"estimated_ms_per_request": price}}
        rows = [row("always", 1., 1.), row("never", .1, .01), row("low", .5, .4),
                row("age/q050", .55, .45), row("informed/q050", .6, .48)]
        budgets = select_budgets(rows, ["always", "never", "low"])
        self.assertIsNone(budgets[0]["selection"])
        self.assertEqual(budgets[3]["selection"]["simple"], "low")
        self.assertEqual(budgets[3]["selection"]["candidate"], "informed/q050")
        self.assertGreater(budgets[3]["selection"]["mixture"]["ct_ndcg"], .5)

    def test_warmup_never_leaves_a_fresh_list_in_a_timed_slot(self):
        case = dict(self.cases[0], name="informed/mock", kind="informed", threshold=.5)
        self.work.controllers["informed"] = lambda row: float(row[0] == 0)
        self.work.features["informed"].row = lambda i, c, cache: cache
        self.work.fresh = lambda i: np.arange(10, 110, dtype=np.int32)
        # All samples refer to the same event. Each decision must see the
        # original ranking beginning with index 0, even when warmup > steps.
        result = self.work.measure([case], np.array([2]), blocks=2, steps=4, warmup=16)
        self.assertEqual(result["informed/mock"]["sample_refreshes"], 8)


if __name__ == "__main__":
    unittest.main()
