#!/usr/bin/env python3
"""Verify the second evaluation from fixed records. This script never computes new rankings."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/experiments/independent-listeners"


def read(name):
    return json.loads((REPORT / name).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def verify_public(protocol, results):
    cohort = read("cohort.json")
    coverage = read("coverage.json")
    require(results["freeze_commit"] == coverage["freeze_commit"], "Wrong freeze commit")
    require(digest(REPORT / "protocol.json") == results["protocol_sha256"] == coverage["protocol_sha256"],
            "Protocol hash mismatch")
    require(results["users_with_target"] == coverage["coverage"]["test"]["positive_users"], "Wrong users")
    require(results["targets"] == coverage["coverage"]["test"]["targets"], "Wrong target count")
    require(cohort == protocol["cohort"] and cohort["overlap_with_either"] == 0, "Cohort mismatch")
    expected = dict(protocol["repository_sha256"])
    expected["reports/experiments/independent-listeners/protocol.json"] = results["protocol_sha256"]
    for path, ref in expected.items():
        raw = subprocess.check_output(["git", "show", f"{results['freeze_commit']}:{path}"], cwd=ROOT)
        require(hashlib.sha256(raw).hexdigest() == ref, f"Source mismatch at freeze: {path}")
    timed = 0
    for system, records in results["systems"].items():
        choices = protocol["decisions"][system]
        for b in choices["budgets"]:
            pair = records["comparisons"][b["kind"]]
            if b["selection"] is None:
                require(pair is None, "A setting was added after the freeze")
            else:
                choice = b["selection"]
                require(pair["candidate"] == choice["candidate"] and pair["simple"] == choice["simple"],
                        "Control or controller threshold changed")
                mix = choice["mixture"]
                require(pair["mixture"] == [mix["left"], mix["right"], mix["right_probability"]],
                        "Assignment mixture changed")
        require(records["comparisons"]["supplementary"]["common_ceiling"]["control"] == choices["budget_rule"],
                "Common budget rule changed")
        for r in records["summary"]:
            stats = records["timings"][r["name"]]
            require(round(stats["sample_requests"]*r["refresh_fraction"]) == stats["sample_refreshes"],
                    "Sample no longer stratified by refresh")
            require(len(stats["block_ms"]) == protocol["config"]["benchmark_blocks"], "Incorrect block count")
            require(math.isclose(float(np.mean(stats["block_ms"])), r["cost"]["estimated_ms_per_request"]),
                    "Workload mean changed")
            timed += 1
        for name, pair in records["comparisons"].items():
            if name == "supplementary" or pair is None:
                continue
            left, right, p = pair["mixture"]
            cost = lambda key: records["timings"][key]["mean_ms"]
            require(math.isclose(pair["mixture_ms"], (1-p)*cost(left)+p*cost(right)), "Mixed cost changed")
    if protocol["include_short_transfer"]:
        old = results["secondary"]["short_transfer"]["timings"]
        for key, times in old["blocks_ms"].items():
            require(math.isclose(float(np.mean(times)), old["mean_ms"][key]), "Short model time changed")
            timed += 1
    return {"frozen_files": len(expected), "timings": timed, "cohort_overlap": cohort["overlap_with_either"]}


def contributions(ranks, metric):
    if metric == "ndcg@10":
        lookup = np.r_[0., 1 / np.log2(np.arange(2, 12)), 0.]
        return lookup[np.minimum(ranks, 11)]
    return (ranks <= 100).astype(float)


def verify_rankings(file, protocol, results):
    require(digest(file) == results["ranks_sha256"], "Saved predictions changed")
    arrays = dict(np.load(file))
    users = arrays.pop("users")
    events = arrays.pop("event_ids")
    require(len(np.unique(events)) == len(users) == results["targets"], "Duplicate target IDs")
    order = np.argsort(users, kind="stable")
    ids, starts, counts = np.unique(users[order], return_index=True, return_counts=True)
    require(len(ids) == results["users_with_target"], "Wrong bootstrap cohort")
    metrics = ["ndcg@10", "recall@100"]
    sums = {}
    for key, ranks in arrays.items():
        require(len(ranks) == len(users) and np.all(ranks >= 1), f"Invalid ranks: {key}")
        family, name = key.split("/", 1)
        if name == "H9":
            expected = results["secondary"]["short_transfer"]["quality"]
        else:
            expected = next(r["metrics"] for r in results["systems"][family]["summary"] if r["name"] == name)
        for metric in metrics:
            x = contributions(ranks, metric)
            np.testing.assert_allclose(x.mean(), expected[metric], atol=1e-14)
            sums[key, metric] = np.add.reduceat(x[order], starts)
        np.testing.assert_allclose(float((ranks == 1).mean()), expected["hit@1"], atol=1e-14)
    tests = []
    def add(a, b, pair, level=.95):
        for metric in metrics:
            if isinstance(b, str):
                control = sums[b, metric]
            else:
                l, r, p = b
                control = (1-p) * sums[l, metric] + p * sums[r, metric]
            record = pair[metric]
            ci_level = level if metric == "ndcg@10" else .95
            require(record["level"] == ci_level, f"Different interval for {a}")
            tests.append((sums[a, metric] - control, record))

    primary, secondary = results["primary"], results["secondary"]
    add("history/always", "ce1k/always", primary["H11_minus_fresh_CE1k"], protocol["primary_level"])
    for family, values in results["systems"].items():
        prefix = family+"/"
        for name, stats in values["versus_fresh"].items():
            add(prefix + name, prefix + "always", stats)
        for kind, comparison in values["comparisons"].items():
            if not comparison:
                continue
            if kind == "supplementary":
                key = values["comparisons"]["informed"]["candidate"]
                for stats in comparison.values():
                    add(prefix+key, prefix+stats["control"], stats["paired"])
                continue
            key = prefix+comparison["candidate"]
            level = .95 if kind == "age" else protocol["primary_level"]
            if kind != "age":
                label = "H10_minus_simple" if kind == "correction" else family+"_informed_minus_simple"
                require(primary[label] == comparison["minus_simple"], f"Different primary contrast {label}")
            add(key, prefix+comparison["simple"], comparison["minus_simple"], level)
            l, r, p = comparison["mixture"]
            add(key, (prefix+l, prefix+r, p), comparison["minus_mixture"])
    for k in ("H10", "H12"):
        if "ce1k/"+k in arrays:
            add("ce1k/"+k, "history/always", secondary[k+"_minus_H11"])
    if "ce1k/H9" in arrays:
        add("ce1k/H9", "ce1k/events_10", secondary["short_transfer"]["minus_cache"])
        add("ce1k/H9", "ce1k/always", secondary["short_transfer"]["minus_fresh"])
    require(len(tests) == results["verified_intervals"], "Missing bootstrap contrasts")

    # Grouped sums, literal multiplicities and one matrix for all contrasts.
    n = len(ids)
    delta = np.stack([x[0] for x in tests], axis=1)
    rng = np.random.default_rng(protocol["config"]["bootstrap_seed"])
    blocks = []
    for a in range(0, protocol["config"]["bootstrap_repeats"], 250):
        size = min(250, protocol["config"]["bootstrap_repeats"]-a)
        indices = rng.integers(0, n, size=(size, n)) + (np.arange(size)*n)[:, None]
        multiples = np.bincount(indices.ravel(), minlength=size*n).reshape(size, n)
        blocks.append((multiples @ delta) / (multiples @ counts)[:, None])
    simulated = np.concatenate(blocks)
    for j, (difference, expected) in enumerate(tests):
        tail = 50*(1-expected["level"])
        ci = np.percentile(simulated[:, j], [tail, 100-tail])
        np.testing.assert_allclose(ci, expected["interval"], rtol=0, atol=1e-13)
        np.testing.assert_allclose(difference.sum()/len(events), expected["difference"], rtol=0, atol=1e-13)
    for key, scheme in [("CE1k", "ce1k/always"), ("H11", "history/always"), ("H10", "ce1k/H10"),
                        ("H12", "ce1k/H12")]:
        if scheme not in arrays:
            continue
        group = results["groups"][key]
        for metric in metrics:
            np.testing.assert_allclose(np.mean(sums[scheme, metric]/counts), group["user_macro"][metric], atol=1e-13)
            for splits in (("organic", "recommended"), ("immediate", "other_in_window", "outside_window")):
                require(sum(group[k]["targets"] for k in splits) == len(users), "Strata do not partition targets")
                value = sum(group[k]["targets"]*group[k]["quality"][metric] for k in splits)
                np.testing.assert_allclose(value, sums[scheme, metric].sum(), atol=1e-10)
    return {"intervals": len(tests), "ranking_rows": len(arrays), "positive_users": len(ids),
            "event_count": len(events), "bootstrap_draws": len(simulated), "macro_and_stratum_means": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=Path, help="Local held-out rank archive, for independent resampling")
    args = parser.parse_args()
    protocol, results = read("protocol.json"), read("results.json")
    report = verify_public(protocol, results)
    if args.ranks:
        report.update(verify_rankings(args.ranks, protocol, results))
    print(json.dumps(report, indent=2))
