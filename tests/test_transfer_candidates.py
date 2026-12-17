import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cached_candidates import CatalogStats
from transfer_cached_candidates import full_ranks, verify_full
from sasrec import SASRec


class TransferTest(unittest.TestCase):
    def test_full_catalog_handles_unsorted_and_simultaneous_targets(self):
        torch.manual_seed(42)
        models = {n: SASRec(240, length=5, dim=8, blocks=1, heads=2).eval().requires_grad_(False)
                  for n in ("long", "recent")}
        stats = {k: CatalogStats(m.item.weight.numpy()) for k, m in models.items()}
        rng = np.random.default_rng(9)
        long = rng.normal(size=(4, 8)).astype(np.float32)
        recent = rng.normal(size=(8, 8)).astype(np.float32)
        mapping = np.array([0, 1, 0, 2, 1, 2, 3, 3])
        requests = np.array([5, 1, 1, 2, 7, 0, 2, 2, 4])
        targets = np.array([87, 3, 4, 100, 19, 122, 240, 241, 238], dtype=np.uint32)
        actual = full_ranks(models, long, recent, mapping, requests, targets, .6, size=2)
        expected = []
        for row, y in zip(requests, targets):
            scores = []
            for name, vec in (("long", long[mapping[row]]), ("recent", recent[row])):
                raw = models[name].item.weight[2:].numpy() @ vec
                scores.append((raw - raw.mean())/raw.std())
            mixed = .4*scores[0]+.6*scores[1]
            expected.append(list(np.argsort(-mixed, kind="stable") + 2).index(y) + 1)
        np.testing.assert_array_equal(actual, expected)
        checks = verify_full(models, stats, long[mapping], recent, .6)
        self.assertEqual(checks["top100_membership"], 0)
        self.assertEqual(checks["top10_order"], 0)


if __name__ == "__main__":
    unittest.main()
