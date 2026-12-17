import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cache_ranker import (FEATURES, Lookup, candidate_features, evaluate_ranker, fit_arrays, predictor,
                          rank_subsets, request_inputs, select_cost_control)
from cached_candidates import OUTSIDE, candidates


class CacheRankerTest(unittest.TestCase):
    def setUp(self):
        self.base = np.tile(np.arange(2, 102, dtype=np.int32), (3, 1))
        self.w = np.array([[0, 7, 105, 7, 105], [5, 5, 9, 106, 105], [12, 31, 5, 0, 1]], dtype=np.int32)
        ids = np.zeros((125, 16), dtype=np.int32)
        ids[105, :3] = [7, 104, 105]
        freq = np.zeros_like(ids)
        freq[105, :3] = [17, 4, 3]
        totals = np.zeros(125, dtype=np.int32)
        totals[105] = 40
        self.lookup = Lookup(ids, freq, totals, np.arange(125))
        self.stream = dict(queries=self.w, users=np.zeros(3), timestamp=np.array([5, 10, 15]),
                           history=np.array([4, 5, 6]), lists=self.base - 2, refs=np.array([0, 0, 0]),
                           target_request=np.array([0, 0, 1, 2]), targets=np.array([3, 104, 107, 104]))
        self.model = {"features": FEATURES, "weights": [np.eye(len(FEATURES)).tolist(),
                      np.zeros(len(FEATURES)).tolist(), [np.ones(len(FEATURES)).tolist()], [0.]]}

    def test_comparator_obeys_budget_and_breaks_ties_deterministically(self):
        def row(name, ndcg, recall, time):
            return dict(name=name, metrics={"ndcg@10": ndcg, "recall@100": recall},
                        cost={"estimated_ms_per_request": time})
        rows = [row("faster", .5, .2, .5), row("b", .5, .3, .7), row("a", .5, .3, .7),
                row("slow", .9, .8, 1.1), row("inferior", .1, .9, .5)]
        self.assertEqual(select_cost_control(rows, .7), "a")
        self.assertEqual(select_cost_control(rows, .5), "faster")
        self.assertIsNone(select_cost_control(rows, .4))

    def test_feature_groups_cover_base_repeat_and_successors_once(self):
        ids, features, rank, transition = candidate_features(self.lookup, self.base, self.w,
                                                            np.array([0, 10, 2]), np.array([0, 2, 1]))
        np.testing.assert_array_equal(ids, candidates(self.base, self.w, self.lookup.ids))
        self.assertTrue((features[ids == 0] == 0).all())
        self.assertEqual(list((ids > 1).sum(1)), [102, 103, 100])
        for item, cache_rank, successor_rank, repeats in [(7, 6, 1, 1), (105, 0, 3, 0), (104, 0, 2, 0)]:
            j, = np.flatnonzero(ids[0] == item)
            self.assertEqual(rank[0, j], cache_rank)
            self.assertEqual(transition[0, j], successor_rank)
            self.assertAlmostEqual(features[0, j, FEATURES.index("prior_successors_in_window")],
                                   np.log1p(repeats) / 4, places=6)
        j, = np.flatnonzero(ids[0] == 7)
        self.assertAlmostEqual(features[0, j, FEATURES.index("transition_share")], 17/40, places=6)

    def test_variants_keep_their_candidate_contracts_and_use_stable_ties(self):
        result = rank_subsets(*candidate_features(self.lookup, *request_inputs(self.stream, np.arange(3))),
                              lambda x: np.zeros(x.shape[:2]))
        np.testing.assert_array_equal(result["cached"], self.base)
        np.testing.assert_array_equal(result["order_only"], self.base)
        np.testing.assert_array_equal(result["last_first"][:, 0], [105, 105, 2])
        np.testing.assert_array_equal(result["successors_first"][:2, :3], [[7, 104, 105], [7, 104, 105]])
        for out in result.values():
            self.assertTrue(np.all(out >= 2))
            self.assertTrue((np.diff(np.sort(out), axis=1) > 0).all())

    def test_no_current_label_or_future_window_as_input(self):
        args = request_inputs(self.stream, np.array([0]))
        first = candidate_features(self.lookup, *args)
        self.stream["targets"][:] = 104
        self.stream["queries"][1:] = 106
        second = candidate_features(self.lookup, *request_inputs(self.stream, np.array([0])))
        for a,b in zip(first, second):
            np.testing.assert_array_equal(a, b)

    def test_inaccessible_labels_count_as_misses_and_never_enter_training(self):
        (x, _, labels), total = fit_arrays(self.stream, self.lookup, np.arange(4))
        self.assertEqual(len(x), 2)
        self.assertEqual(total, 4)
        scores, take = evaluate_ranker(self.stream, self.lookup, self.model, np.ones(3, dtype=bool))
        self.assertEqual(take.sum(), 4)
        self.assertTrue(all((r[2:] == OUTSIDE).all() for r in scores.values()))
        self.assertEqual(scores["cached"][1], OUTSIDE)
        self.assertEqual(scores["successors_first"][1], 2)

    def test_single_request_equals_batched_features_and_inference(self):
        fn = predictor(self.model)
        ids, f, _, _ = candidate_features(self.lookup, *request_inputs(self.stream, np.arange(3)))
        for i in range(3):
            s, partial, _, _ = candidate_features(self.lookup, *request_inputs(self.stream, np.array([i])))
            np.testing.assert_array_equal(s[0], ids[i])
            np.testing.assert_allclose(fn(partial)[0], fn(f)[i], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
