import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/diagnostics"))
from audit_serving_costs import summarize


class ServingCostAuditTest(unittest.TestCase):
    def test_partial_block_and_contributions_use_all_requests(self):
        base = np.full(13, 4_000_000)
        update = np.arange(13) % 4 == 0
        proposed = np.where(update, 5_000_000, 2_000_000)
        result = summarize(base, proposed, update, block=4)
        self.assertEqual([x["requests"] for x in result["quarters"]], [4, 4, 4, 1])
        self.assertEqual(result["faster_blocks"], 3)
        self.assertEqual(result["slower_blocks"], 1)
        self.assertAlmostEqual(result["actions"]["hit"]["contribution_ms"], 18/13)
        self.assertAlmostEqual(result["actions"]["refresh"]["contribution_ms"], -4/13)
        self.assertAlmostEqual(result["mean_saving"], 14/52)
        self.assertAlmostEqual(result["p95_change"], .25)

    def test_negative_savings_and_ties_are_distinct(self):
        base = np.full(10, 4_000_000)
        proposed = base.copy()
        proposed[3] += 500_000
        result = summarize(base, proposed, np.arange(10)%2 == 0, block=2)
        self.assertEqual((result["slower_blocks"], result["ties"]), (1, 4))
        self.assertLess(result["mean_saving"], 0)

    def test_invalid_archive_lengths_fail(self):
        base = np.arange(1, 20)
        with self.assertRaises(ValueError):
            summarize(base, base[:-1], base % 2 == 0, block=3)


if __name__ == "__main__":
    unittest.main()
