#!/usr/bin/env python3
"""Check timing by rotating each listener's observed refresh intervals without changing their lengths."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blend_sasrec import checksum
from cache_informed_controller import history_rankings, substream
from cache_ranker import Lookup, PV_END, PV_START, REPORT, load_development, read
from evaluate_cache_informed import Paired, RESULTS, TEMP
from run_sasrec import ROOT, write

DISCOUNTS = np.zeros(102)
DISCOUNTS[1:11] = 1 / np.log2(np.arange(2, 12))
METRICS = ("ndcg@10", "recall@100")


def phases(flags):
    """Column j starts at the j-th original refresh. Age counts intervening requests."""
    if len(flags) == 0 or not flags[0]:
        raise ValueError("A listener needs an initial refresh")
    n = len(flags)
    index = np.arange(n, dtype=np.int32)
    starts = index[flags]
    original = index - np.maximum.accumulate(index * flags)
    ages = original[(index[:, None] + starts) % n]
    # Check every schedule, including users with no eligible outcome.
    if not np.all(np.sort(ages, axis=0) == np.sort(original)[:, None]):
        raise ValueError("Shift changed the request-age distribution")
    references = index[:, None] - ages
    if np.any(references < 0) or np.any(references > index[:, None]):
        raise ValueError("A shifted schedule uses a future request")
    if np.any(np.where(ages[1:] == 0, False, np.diff(ages, axis=0) != 1)):
        raise ValueError("A shifted schedule skipped or reversed time")
    return references


def observed_ranks(lists, targets):
    """Look up only observed target IDs. Lists and targets use zero-based catalog columns."""
    values, inverse = np.unique(targets, return_inverse=True)
    table = np.full((len(lists), len(values)), 101, dtype=np.int16)
    if len(values):
        idx = np.searchsorted(values, lists)
        row, col = np.nonzero(values[idx.clip(max=len(values)-1)] == lists)
        table[row, idx[row, col]] = col+1
    return table, inverse


def compare(stream, lists, flags, reference):
    """Return original and phase-averaged target contributions, leaving the listener stream in place."""
    users, request = stream["users"], stream["target_request"]
    outcomes = users[request]
    targets = stream["targets"].astype(np.int64) - 2
    if lists.shape != (len(users), 100) or np.any(targets < 0):
        raise ValueError("Expected 100 candidates per request and known targets")
    outputs = {k: np.zeros((2, len(request)), dtype=float) for k in METRICS}
    totals = {"listener_phases": 0, "target_phases": 0, "listeners_with_varying_schedule": 0}
    for listener in np.unique(users):
        req = np.flatnonzero(users == listener)
        target_idx = np.flatnonzero(outcomes == listener)
        refs = phases(flags[req])
        totals["listener_phases"] += refs.shape[1]
        totals["target_phases"] += refs.shape[1]*len(target_idx)
        totals["listeners_with_varying_schedule"] += int(np.any(refs != refs[:, :1]))
        if not len(target_idx):
            continue
        local = np.searchsorted(req, request[target_idx])
        table, cols = observed_ranks(lists[req], targets[target_idx])
        ranks = table[refs[local], cols[:, None]]
        np.testing.assert_array_equal(ranks[:, 0], np.minimum(reference[target_idx], 101))
        for key, x in zip(METRICS, (DISCOUNTS[ranks], ranks <= 100)):
            outputs[key][0, target_idx] = x[:, 0]
            outputs[key][1, target_idx] = x.mean(axis=1)
    if flags.sum() != totals["listener_phases"]:
        raise ValueError("Phase count does not reproduce original refreshes")
    return outputs, totals


def summarize(bootstrap, values, repeat, level):
    base = {k: v[0] for k, v in values.items()}
    shifted = {k: v[1] for k, v in values.items()}
    delta = bootstrap.difference(base, shifted, level)
    for k in METRICS:
        x = base[k]-shifted[k]
        delta[k].update(observed=float(base[k].mean()), rotated=float(shifted[k].mean()),
                        in_window_contribution=float(x[repeat].sum()/len(repeat)),
                        outside_contribution=float(x[~repeat].sum()/len(repeat)))
    return delta


def evaluate(system, stream, lists, bootstrap, repeat, source):
    service = read(REPORT / f"continuous-service/{system}.json")
    original = read(RESULTS / system / "policy-valid.json")
    trace = source / f"{system}.npz"
    reference = TEMP / system / "policy_valid.npz"
    if checksum(trace) != service["trace_sha256"] or checksum(reference) != original["ranks_sha256"]:
        raise ValueError("Replayed actions or ranks changed")
    if service["selection_sha256"] != original["selection_sha256"]:
        raise ValueError("Controller thresholds changed")
    summary, runs = {}, {}
    with np.load(trace) as flags, np.load(reference) as ranks:
        np.testing.assert_array_equal(stream["target_event_ids"], ranks["event_ids"])
        for name, row in service["paths"].items():
            if name == "always":
                continue
            if row["action_mismatches"] or row["top10_contribution_differences"] or row["recall_contribution_differences"]:
                raise ValueError("Offline and continuous paths disagree at a cutoff")
            key = name.split("/")[0]
            values, checks = compare(stream, lists, flags[name + "/flags"], ranks[name])
            if checks["listener_phases"] != row["refreshes"]:
                raise ValueError("The number of refreshes changed")
            delta = summarize(bootstrap, values, repeat, .975 if key == "informed" else .95)
            summary[name] = {**checks, **delta}
            runs[key] = values
            print(system, name, delta["ndcg@10"], flush=True)
    a, b = runs["informed"], runs["events_3"]
    expected = bootstrap.difference({k: a[k][1] for k in METRICS}, {k: b[k][1] for k in METRICS})
    residual = bootstrap.difference({k: a[k][0]-a[k][1] for k in METRICS}, {k: b[k][0]-b[k][1] for k in METRICS})
    observed = {}
    for key in METRICS:
        observed[key] = float((a[key][0] - b[key][0]).mean())
        np.testing.assert_allclose(observed[key], expected[key]["difference"]+residual[key]["difference"],
                                   atol=1e-14, rtol=0)
    return {"trace_sha256": service["trace_sha256"], "reference_sha256": original["ranks_sha256"],
            "schedules": summary, "informed_minus_events_3": {"observed": observed, "rotated": expected,
                                                            "residual": residual}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=ROOT / "data/runs/continuous-service")
    parser.add_argument("--report", type=Path, default=REPORT / "refresh-rotation/results.json")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose an unused report path")
    raw, _, data, _ = load_development(args.inputs)
    stream, subset, _ = substream(raw, PV_START, PV_END)
    request = stream["target_request"]
    users = stream["users"][request]
    repeat = (stream["queries"][request] == stream["targets"][:, None]).any(axis=1)
    results = {"requests": len(stream["users"]), "targets": len(request), "in_window": int(repeat.sum()),
               "users": len(np.unique(stream["users"])), "target_users": len(np.unique(users)),
               "split": "policy_valid", "bootstrap_repeats": 10_000, "seed": 42}
    bootstrap = Paired(users, repeats=10_000)
    for system in ("ce1k", "history"):
        lists = raw["lists"][subset] if system == "ce1k" else history_rankings(stream["queries"], Lookup.from_train(data))
        results[system] = evaluate(system, stream, lists, bootstrap, repeat, args.source)
    results["intervals_verified_twice"] = bootstrap.checked
    write(args.report, results)


if __name__ == "__main__":
    main()
