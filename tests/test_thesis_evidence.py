"""Reconcile printed results with checked-in aggregates without access to any listener history."""

import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/experiments"
CHAPTERS = ROOT / "thesis/chapters"
METRICS = ("ndcg@10", "recall@100")


def read(key):
    return (REPORT / key).read_text(encoding="utf-8")


def record(key):
    return json.loads(read(key + ".json"))


def csv_rows(key):
    return list(csv.DictReader(read(key + ".csv").splitlines()))


def decimal(value, digits=6):
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def metrics(row):
    return [decimal(row[k]) for k in METRICS]


class ThesisEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = "\n".join(f.read_text(encoding="utf-8") for f in sorted(CHAPTERS.glob("*.tex")))

    def check_rows(self, label, expected, start=1, stop=None):
        """Compare all numeric fields after row labels, including CI endpoints and exponents."""
        body = self.text.split(r"\label{tab:" + label + "}")[1].split(r"\bottomrule")[0].split(r"\midrule", 1)[1]
        rows = [line.split("&")[start:stop] for line in body.splitlines() if "&" in line]
        self.assertEqual(len(rows), len(expected), label)
        for i, (row, values) in enumerate(zip(rows, expected)):
            with self.subTest(table=label, row=i+1):
                printed = " ".join(row).replace(r"\,", "").replace("−", "-")
                self.assertEqual(re.findall(r"-?\d+(?:\.\d+)?", printed), [str(x) for x in values])

    def test_samples_and_training(self):
        small = record("sasrec-frozen-audio/yambda50m-pilot-audio")
        large = record("sasrec-1k/data-manifest")
        self.check_rows("timeline", [[p["end"], a["targets"], b["targets"]]
                                     for p, a, b in zip(large["periods"], small["splits"], large["splits"], strict=True)])
        paths = ("sasrec-baseline-search/full-ce-training", "sasrec-256-hybrid-ce/training",
                 "sasrec-1k-full-ce/training", "cached-candidates-1k/training")
        self.check_rows("encoder-training", [[x["config"].get("context_keep", x["config"]["length"]),
                                             x["parameters"], x["best_epoch"], len(x["epochs"])]
                                            for x in map(record, paths)])
        controls = record("validation-baselines")
        self.check_rows("ranker-controls", [metrics(controls[k]) for k in
                        ("most_popular", "last_then_popular", "untrained", "sasrec-1k-joint-bce", "sasrec-1k-full-ce")])

    def test_lag_and_activity(self):
        models = record("sasrec-256-hybrid-ce/summary")
        costs = [("long", "fresh_long_ms"), ("recent_ce", "recent_ce_ms"), ("hybrid_ce", "fresh_hybrid_ce_ms")]
        self.check_rows("fresh-models", [metrics(models["fresh_policy_valid"][k]) +
                        [decimal(models["resources"][dev][path], 3) for dev in ("cpu", "mps")] for k, path in costs])
        lag = record("hybrid-staleness/results")
        changes = [lag["conditions"][i]["loss_reduction"][m] for m in METRICS for i in (1, 5, 9, 10)]
        self.check_rows("mitigation", [[decimal(x) for x in [c["difference"], *c["cluster_bootstrap_95ci"]]]
                                       for c in changes], start=2)
        moves = [r+[sum(r)] for r in lag["one_day"]["recent_rows_by_mixture_columns"]]
        self.check_rows("rank-crossings", moves+[[sum(s) for s in zip(*moves)]])
        day = record("sasrec-256-replay/results")["results"]["policy_valid"]["conditions"][9]
        strata = []
        for k, row in day["strata"].items():
            if k.startswith("past_day"):
                fresh, stale = row["fresh_metrics"]["ndcg@10"], row["metrics"]["ndcg@10"]
                strata.append([row["examples"], decimal(fresh), decimal(stale), decimal(100*(1-stale/fresh), 1)])
        self.check_rows("activity", strata)

    def test_first_cohort(self):
        data = {(r["regime"], r["policy"]): r for r in csv_rows("final-user-holdout/policies")}
        schedules = ["always", "never", "time_86400", "time_1800", "events_10", "events_3",
                     "hybrid_2_300", "controller/controller_q075", "controller/controller_q025"]
        rows = []
        for key in schedules:
            vector = data["vector", key]
            self.assertEqual(metrics(vector), metrics(data["list", key]))
            rows.append([decimal(100*float(vector["refresh_fraction"]), 2), *metrics(vector),
                         decimal(vector["cost_ms"], 3), decimal(data["list", key]["cost_ms"], 3)])
        self.check_rows("final-policies", rows)
        pairs = csv_rows("final-user-holdout/primary-comparison")
        self.check_rows("primary", [[decimal(r[f"{part}_{m}"]) for part in ("delta", "ci_low", "ci_high")]
                                    for m in METRICS for r in pairs if r["regime"] == "vector"], start=2)

    def test_extended_controllers(self):
        result = record("independent-listeners/results")
        rows = []
        for system in ("ce1k", "history"):
            for name in ("always", "events_3", "time_240", "age/", "informed/"):
                row, = [v for v in result["systems"][system]["summary"] if v["name"].startswith(name)]
                rows.append([decimal(100*row["refresh_fraction"], 2), *metrics(row["metrics"]),
                             decimal(row["cost"]["estimated_ms_per_request"], 4)])
        self.check_rows("list-controllers", rows, start=2)

    def test_candidate_contributions_are_added_before_rounding(self):
        trial = record("cache-ranker-comparison/results")["splits"]["policy_valid"]
        groups = trial["coverage_decomposition"]
        offset = sum(groups[k]["ndcg@10"]["contribution"] for k in ("both", "cache_only"))
        net = offset + groups["history_only"]["ndcg@10"]["contribution"]
        self.assertAlmostEqual(net, trial["primary_cache_minus_history"]["ndcg@10"]["difference"])
        self.assertIn(f"offset {decimal(offset)} of this gain", self.text)

    def test_reuse(self):
        cases = record("kv-reuse-feasibility/results")["cases"]
        expected = []
        for name in ("fixed_append", "right_aligned_append", "sliding_window", "rebuild_after",
                     "fixed_positions_eviction_layers_1", "fixed_positions_eviction_layers_2"):
            rows = [r for r in cases if r["case"].startswith(name)]
            delta = max(r["max_absolute_delta"] for r in rows)
            power = math.floor(math.log10(delta))
            error = [decimal(delta/(10**power), 2), 10, power] if power < 0 else [decimal(delta, 2)]
            expected.append([sum(x["within_tolerance"] for x in rows), len(rows), *error])
        self.check_rows("kv", expected)
        aligned = record("aligned-kv/results")["policies"]
        self.check_rows("prefix-counts", [[r["subsequent"], r["nonempty_prefix"], r["reusable_positions"],
                        decimal(100*r["reusable_positions"]/r["nonpadding_positions"], 3)] for r in aligned.values()])

    def test_memory_and_selective_ranking(self):
        result = record("memory-transfer/results")
        rows = []
        for rule in ("always", "events_3", "informed/q060"):
            for size, suffix in ((0, ""), (128, "+memory"), (512, "+memory512")):
                k = rule+suffix
                cost = result["benchmark"]["timings"][k]
                rows.append([size, *metrics(result["paths"][k]["overall"]),
                             decimal(cost["mean_ms"], 5), decimal(cost["p95_ms"], 5)])
        self.check_rows("memory-service", rows)
        primary = [r["difference"][m] for r in result["comparisons"] if r["family"] == "primary" for m in METRICS]
        self.check_rows("memory-contrasts", [[decimal(x) for x in (p["difference"], *p["interval"])]
                                             for p in primary], start=2)
        followup = record("selective-ranking/results")
        rows = []
        for k in ("fresh_memory", "personal_global", "selective"):
            cost = followup["timings"][k]
            rows.append([cost["refreshes"], *metrics(followup["quality"][k]),
                         decimal(cost["mean_ms"]), decimal(cost["p95_ms"])])
        self.check_rows("selective-ranking", rows)

    def test_long_branch_schedules_hold_the_mixture_fixed(self):
        trial = record("fixed-mixture-schedules/policy-valid")
        previous = record("sasrec-256-hybrid-ce/selection")
        always, = [r for r in previous["policies"] if r["name"] == "always"]
        self.assertEqual(trial["alpha"], always["alpha"])
        self.assertEqual(trial["split"], "policy_valid")
        schedules = ["always", "never", "hybrid_2_300", "fixed", "age", "all"]
        rows = []
        for key in schedules:
            path = trial["paths"][key]
            self.assertEqual(trial["verification"][key]["verified_actions"], trial["requests"])
            rows.append([path["time"]["refreshes"], *metrics(path["all"]),
                         decimal(path["time"]["mean_ms"], 4), decimal(path["time"]["p95_ms"], 4)])
        self.check_rows("dual-refresh", rows)
        expected = trial["users"] + (trial["matched_requests"] - trial["users"])//3
        for key in schedules[-3:]:
            self.assertEqual(trial["paths"][key]["matched_updates"], expected)

    def test_separate_cohorts(self):
        expected = []
        for key in ("final-user-holdout/data-preparation", "independent-listeners/coverage", "memory-transfer/coverage"):
            data = record(key)
            group = data["coverage"]["test"]
            eligible = (group["positive_users"] if "positive_users" in group
                        else record("final-user-holdout/comparison")["positive_users"])
            self.assertIn(data["freeze_commit"], self.text)
            expected.append([data["selected_users"], group["users"], eligible, group["targets"]])
        self.check_rows("cohort-revisions", expected, stop=5)


if __name__ == "__main__":
    unittest.main()
