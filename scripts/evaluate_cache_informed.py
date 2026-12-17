#!/usr/bin/env python3
"""Measure complete CPU workloads, choose controls on CT and evaluate only frozen choices on PV."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from blend_sasrec import checksum
from cache_informed_controller import (DAY, PV_START, TUNE_START, CacheFeatures, activity_prefix, boundaries,
                                       history_rankings, substream)
from cache_ranker import REPORT, Lookup, load_development, read
from cache_workload import Workload, correction_cases, grid_cases, select_budgets, select_controls
from distill_sasrec import load_student
from evaluate_cache_ranker import frozen_rankers
from list_cache import list_ranks
from refresh_controller import HistoryFeatures, rollout
from replay_encoder_pairs import terms
from replay_sasrec import quality
from replay_sasrec_policies import schedule
from run_sasrec import ROOT, memory, state_digest, write

TEMP = ROOT / "data/runs/cache-informed"
RESULTS = REPORT / "cache-informed"


def controllers_for(ranker):
    folder = RESULTS / ranker
    meta = read(folder / "training.json")
    models, thresholds = {}, {}
    for kind in ("age", "informed"):
        ref = folder / f"{kind}.json"
        spec = meta["controllers"][kind]
        if checksum(ref) != spec["model_sha256"]:
            raise ValueError(f"{kind} checkpoint changed")
        models[kind] = read(ref)
        thresholds.update({kind + "/" + t["name"]: t["threshold"] for t in spec["thresholds"]})
    return models, thresholds, meta


def summary_rows(cases, metrics, measurements):
    rows = []
    for c in cases:
        name = c["name"]
        timing = measurements[name]
        rows.append({"name": name, "metrics": metrics[name],
                     "refresh_fraction": timing["actual_refresh_fraction"],
                     "cost": {"estimated_ms_per_request": timing["mean_ms"]}})
    return rows


def select_ct(ranker, raw, policies, data, proof, lookup, base, rankers, output, report):
    controllers, thresholds, meta = controllers_for(ranker)
    start, _, cutoff, end = boundaries(ranker)
    if meta["source_replay_sha256"] != proof["replay_sha256"]:
        raise ValueError("Reference archive changed")
    stream, _, _ = substream(raw, start, end)
    prefix = activity_prefix(raw, data, start)
    folder = TEMP / ranker
    if (checksum(folder / "lists.npy") != meta["lists_sha256"]
            or checksum(folder / "ct.npz") != meta["workload_sha256"]):
        raise ValueError("CT trajectories changed")
    lists = np.load(folder / "lists.npy", mmap_mode="r")
    trials = dict(np.load(folder / "ct.npz"))
    simple = grid_cases(policies, trials["simple_refs"], trials["simple_refresh"])
    simple_names = [p["name"] for p in simple]
    if list(trials["names"]) != list(thresholds):
        raise ValueError("Threshold order changed")
    candidates = [{"name": str(name), "kind": name.split("/")[0], "threshold": thresholds[name],
                   "refs": trials["refs"][j], "flags": trials["refresh"][j]}
                  for j, name in enumerate(trials["names"])]
    pool = np.flatnonzero(stream["timestamp"] >= cutoff)
    targets = stream["timestamp"][stream["target_request"]] >= cutoff
    request = stream["target_request"][targets]
    simple_ranks = list_ranks(lists, trials["simple_refs"][:, request], stream["targets"][targets])
    metrics = {name: quality(r) for name, r in zip(simple_names, simple_ranks, strict=True)}
    for j, name in enumerate(trials["names"]):
        metrics[str(name)] = quality(trials["ranks"][j, targets])
    extra = []
    if ranker == "ce1k":
        extra = correction_cases(simple)
        block = read(REPORT / "cache-ranker-comparison/results.json")["splits"]["ct_tuning"]
        assert block["targets"] == int(targets.sum()) and block["requests"] == len(pool)
        for arm, path in (("H10", "events_10"), ("H11", "history"), ("H12", "fill_events_10")):
            metrics[arm] = block["quality"][path + "/learned"]
    cases = simple + candidates + extra
    bench = Workload(stream, lists, prefix, lookup, rankers, base, ranker, controllers)
    measured = bench.measure(cases, pool)
    rows = summary_rows(cases, metrics, measured)
    selection = {"system": ranker, "source": "ct_tuning", "tune_start": cutoff, "tune_end": end,
                 "tune_targets": int(targets.sum()), "tune_requests": len(pool),
                 "budgets": select_budgets(rows, simple_names), "thresholds": thresholds,
                 "input_sha256": checksum(RESULTS / ranker / "training.json")}
    if extra:
        selection["correction"] = select_controls(rows[:len(simple)], next(r for r in rows if r["name"] == "H10"))
    for entry in selection["budgets"]:
        print(entry["fraction"], entry["kind"], entry["selection"], flush=True)
    write(report / "ct-workloads.json", {"summary": rows, "timing": measured})
    selection["workloads_sha256"] = checksum(report / "ct-workloads.json")
    write(report / "selection.json", selection)


def selected_names(selection):
    result = {"always", "never", "events_10", "hybrid_2_300"}
    if selection.get("budget_rule"):
        result.add(selection["budget_rule"])
    groups = [row["selection"] for row in selection["budgets"]]
    if selection.get("correction"):
        groups.append(selection["correction"])
    for choice in groups:
        if not choice:
            continue
        result.add(choice["candidate"])
        if choice["simple"]:
            result.add(choice["simple"])
        if choice["mixture"]:
            result.update([choice["mixture"]["left"], choice["mixture"]["right"]])
    return result


class Paired:
    def __init__(self, users, repeats=2000, seed=42):
        ids, self.index = np.unique(users, return_inverse=True)
        self.draws = np.random.default_rng(seed).integers(0, len(ids), (repeats, len(ids)))
        self.weights = np.array([np.bincount(d, minlength=len(ids)) for d in self.draws])
        self.counts = np.bincount(self.index)
        self.denom = self.weights @ self.counts
        self.checked = 0

    def difference(self, left, right, level=.95):
        results = {}
        for metric in left:
            delta = left[metric] - right[metric]
            confidence = level if metric == "ndcg@10" else .95
            sums = np.bincount(self.index, weights=delta)
            direct = sums[self.draws].sum(1) / self.counts[self.draws].sum(1)
            lo = (1-confidence)/2
            ci = np.quantile(self.weights @ sums / self.denom, [lo, 1-lo])
            np.testing.assert_allclose(ci, np.quantile(direct, [lo, 1-lo]), atol=1e-14, rtol=0)
            results[metric] = {"difference": float(delta.mean()), "level": confidence, "interval": ci.tolist()}
            self.checked += 1
        return results


def contrast(choice, ranks, costs, bootstrap, level=.95):
    if not choice:
        return None
    candidate, baseline = choice["candidate"], choice["simple"]
    result = {"candidate": candidate, "simple": baseline, "candidate_ms": costs[candidate]}
    if baseline:
        result.update(simple_ms=costs[baseline], relative_time=costs[candidate] / costs[baseline],
                      minus_simple=bootstrap.difference(terms(ranks[candidate]), terms(ranks[baseline]), level))
    if choice["mixture"]:
        mix = choice["mixture"]
        left, right, p = mix["left"], mix["right"], mix["right_probability"]
        a, b = terms(ranks[left]), terms(ranks[right])
        mixture = {k: (1-p)*a[k]+p*b[k] for k in a}
        result.update(mixture=[left, right, p], mixture_ms=(1-p)*costs[left]+p*costs[right],
                      minus_mixture=bootstrap.difference(terms(ranks[candidate]), mixture))
    return result


def validated_cases(system, stream, lists, policies, prefix, lookup, controllers, selection):
    names = selected_names(selection)
    selected_grid = [p for p in policies if p["name"] in names]
    pairs = [schedule(stream, p, int(stream["users"].max())+1) for p in selected_grid]
    simple = grid_cases(selected_grid, *zip(*pairs))
    cases = simple.copy()
    for kind in ("age", "informed"):
        chosen = sorted(n for n in names if n.startswith(kind + "/"))
        if not chosen:
            continue
        features = (CacheFeatures(stream, *prefix, lookup, lists) if kind == "informed"
                    else HistoryFeatures(stream, *prefix))
        for name in chosen:
            threshold = selection["thresholds"][name]
            ref, flag, _ = rollout(stream, features, controllers[kind], threshold)
            cases.append({"name": name, "kind": kind, "threshold": threshold, "refs": ref, "flags": flag})
    for case in cases:
        ref = case["refs"]
        if np.any(ref < 0) or np.any(stream["users"][ref] != stream["users"]) or np.any(ref > np.arange(len(ref))):
            raise ValueError(f"Invalid trajectory in {case['name']}")
    return cases


def validate_pv(ranker, raw, policies, data, proof, lookup, base, rankers, output, report):
    selection = read(report / "selection.json")
    controllers, _, _ = controllers_for(ranker)
    if (selection["system"] != ranker or selection["tune_end"] != PV_START
            or checksum(report / "ct-workloads.json") != selection["workloads_sha256"]
            or selection["input_sha256"] != checksum(RESULTS / ranker / "training.json")):
        raise ValueError("CT selection changed")
    selection_hash = checksum(report / "selection.json")
    stream, sl, _ = substream(raw, PV_START, PV_START + 7 * DAY)
    prefix = activity_prefix(raw, data, PV_START)
    lists = (raw["lists"][sl].astype(np.int32) if ranker == "ce1k" else history_rankings(stream["queries"], lookup))
    cases = validated_cases(ranker, stream, lists, policies, prefix, lookup, controllers, selection)
    req, users = stream["target_request"], stream["users"][stream["target_request"]]
    ranks = {case["name"]: list_ranks(lists, case["refs"][req][None], stream["targets"])[0] for case in cases}
    other = read(REPORT / "cache-ranker-comparison/results.json")["splits"]["policy_valid"]
    expected = other["quality"]["always/cached" if ranker == "ce1k" else "history/learned"]
    if quality(ranks["always"]) != expected:
        raise ValueError("Full-refresh reference changed")
    if ranker == "ce1k":
        cases += correction_cases(cases)
        path = ROOT / "data/runs/cache-ranker-comparison/policy_valid.npz"
        if checksum(path) != other["ranks_sha256"]:
            raise ValueError("H10-H12 quality results changed")
        with np.load(path) as old:
            np.testing.assert_array_equal(old["event_ids"], stream["target_event_ids"])
            np.testing.assert_array_equal(old["users"], users)
            for name, key in [("H10", "events_10"), ("H11", "history"), ("H12", "fill_events_10")]:
                ranks[name] = old[key + "/learned"]
    bench = Workload(stream, lists, prefix, lookup, rankers, base, ranker, controllers)
    measured = bench.measure(cases, np.arange(len(lists)), seed=43)
    costs = {name: stats["mean_ms"] for name, stats in measured.items()}
    metrics = {name: quality(values) for name, values in ranks.items()}
    boot = Paired(users)
    pairs = []
    for row in selection["budgets"]:
        level = .975 if row["fraction"] == .5 and row["kind"] == "informed" else .95
        pair = contrast(row["selection"], ranks, costs, boot, level)
        pairs.append({"fraction": row["fraction"], "kind": row["kind"], "comparison": pair})
    result = {"system": ranker, "selection_sha256": selection_hash, "requests": len(lists),
              "targets": len(req), "positive_users": len(np.unique(users)), "comparisons": pairs,
              "summary": summary_rows(cases, metrics, measured), "timing": measured}
    if ranker == "ce1k":
        extra = contrast(selection["correction"], ranks, costs, boot)
        mix = selection["correction"]["mixture"]
        record = {}
        if mix:
            for name in (mix["left"], mix["right"]):
                record[name] = boot.difference(terms(ranks["H10"]), terms(ranks[name]))
        extra["minus_brackets"] = record
        bracket_pass = (bool(record) and min(costs[k] for k in record) <= costs["H10"] <= max(costs[k] for k in record)
                        and all(row["ndcg@10"]["interval"][0] > 0 for row in record.values()))
        extra["gate_passed"] = bool(extra.get("minus_simple") and extra["minus_simple"]["ndcg@10"]["interval"][0] > 0
                                    and (extra["relative_time"] <= 1.05 or bracket_pass))
        result["correction"] = extra
    result.update(checked_intervals=boot.checked, **memory("cpu"))
    if checksum(report / "selection.json") != selection_hash:
        raise ValueError("Selection changed during validation")
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output / "policy_valid.npz", users=users, event_ids=stream["target_event_ids"], **ranks)
    result["ranks_sha256"] = checksum(output / "policy_valid.npz")
    write(report / "policy-valid.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["tune", "validate"])
    parser.add_argument("--ranker", required=True, choices=["ce1k", "history"])
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=TEMP)
    args = parser.parse_args()
    output, report = args.output / args.ranker, args.report / args.ranker
    if args.phase == "tune" and any((report/f).exists() for f in ["selection.json", "ct-workloads.json"]):
        parser.error("Choose an unused tuning report path")
    if args.phase == "validate" and ((report / "policy-valid.json").exists() or (output / "policy_valid.npz").exists()):
        parser.error("Choose unused PV paths")
    torch.set_num_threads(4)
    start = time.monotonic()
    raw, policies, data, proof = load_development(args.inputs)
    checkpoint = args.inputs / proof["config"]["checkpoint"]
    if checksum(checkpoint) != proof["checkpoint_sha256"]:
        raise ValueError("CE1k changed")
    base = load_student(checkpoint.parent, "cpu")[0] if args.ranker == "ce1k" else None
    state = state_digest(base) if base is not None else None
    lookup = Lookup.from_train(data)
    task = select_ct if args.phase == "tune" else validate_pv
    task(args.ranker, raw, policies, data, proof, lookup, base, frozen_rankers(), output, report)
    if base is not None and state_digest(base) != state:
        raise ValueError("Frozen weights changed")
    print(f"Completed {args.ranker} {args.phase} in {time.monotonic() - start:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
