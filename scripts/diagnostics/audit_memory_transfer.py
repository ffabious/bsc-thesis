#!/usr/bin/env python3
"""Check the frozen memory comparison using aggregate records or saved traces, without model inference."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/experiments/memory-transfer"
OUTCOMES = ("ndcg@10", "recall@100")


def read(name):
    return json.loads((REPORT / f"{name}.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-13)


def public(plan, result):
    cohort, source = read("cohort"), read("coverage")
    coverage = source["coverage"]["test"]
    commit = result["freeze_commit"]
    require(commit == source["freeze_commit"], "Wrong revision")
    require(result["protocol_sha256"] == source["protocol_sha256"] == sha(REPORT / "protocol.json"),
            "Protocol changed")
    hashes = {**plan["repository_sha256"], "reports/experiments/memory-transfer/protocol.json": result["protocol_sha256"]}
    for file, digest in hashes.items():
        data = subprocess.check_output(["git", "show", f"{commit}:{file}"], cwd=ROOT)
        require(hashlib.sha256(data).hexdigest() == digest, f"Source at freeze differs: {file}")
    require(cohort == plan["cohort"] and not cohort["overlap"] and not cohort["event_files_read"]
            and not plan["event_files_read_at_freeze"], "Cohort mismatch")
    for name, key in (("users", "users"), ("targets", "targets"), ("users_with_targets", "positive_users")):
        require(result[name] == coverage[key], "Inconsistent coverage")
    groups, paths = result["groups"], result["paths"]
    for part in (("recent", "older", "unseen"), ("organic", "recommended")):
        require(sum(groups[k] for k in part) == result["targets"], "Groups fail to cover the stream")
        for record in paths.values():
            for metric in (*OUTCOMES, "hit@1"):
                total = sum(groups[k]*record["groups"][k][metric] for k in part if groups[k])
                close(total / result["targets"], record["overall"][metric])
    times = result["benchmark"]["timings"]
    require(set(times) == set(paths) and len(paths) == len(plan["policies"])*len(plan["capacities"]), "Missing path")
    for name, row in times.items():
        base = name.split("+")[0]
        require(row["refreshes"] == times[base]["refreshes"], "Unmatched schedules")
        f = row["refresh_fraction"]
        close(row["mean_ms"], f*row["refresh_ms"] + (1-f)*(row["hit_ms"] or 0))
        close(paths[name]["overall"]["hit@1"], paths[base]["overall"]["hit@1"])
    expected = [(family, a, b) for family in ("primary", "secondary") for a, b in plan[family]]
    actual = [(r["family"], r["left"], r["right"]) for r in result["comparisons"]]
    require(actual == expected and len(plan["primary"])*len(OUTCOMES) == 6, "Contrast family changed")
    for row in result["comparisons"]:
        difference = row["difference"]
        left, right = paths[row["left"]], paths[row["right"]]
        for metric in OUTCOMES:
            target = difference[metric]
            close(left["overall"][metric] - right["overall"][metric], target["difference"])
            close(sum(row["contributions"][metric].values()), target["difference"])
            close(target["level"], 1-.05/6 if row["family"] == "primary" else .95)
            for k, contribution in row["contributions"][metric].items():
                close((left["groups"][k][metric]-right["groups"][k][metric])*groups[k]/result["targets"], contribution)
        close((difference["gained"]-difference["lost"])/result["targets"], difference["recall@100"]["difference"])
    return {"frozen_files": len(hashes), "paths": len(paths), "primary_contrasts": 6,
            "all_contrasts": len(expected)*len(OUTCOMES), "overlap": cohort["overlap"]}


def check_timing(folder, result):
    trace = folder / "timing.npz"
    require(sha(trace) == result["trace_sha256"], "Timings changed")
    with np.load(trace) as samples:
        for name, record in result["benchmark"]["timings"].items():
            ns = samples[name]
            flags = samples[name.split("+")[0]+"/flags"]
            require(len(ns) == len(flags) == result["requests"] and np.all(ns > 0), "Invalid durations")
            require(int(flags.sum()) == record["refreshes"], "Refresh count changed")
            close(np.mean(ns)*1e-6, record["mean_ms"])
            close(np.percentile(ns, [50, 95, 99])*1e-6, [record[k+"_ms"] for k in ("median", "p95", "p99")])
            close(ns[flags].mean()*1e-6, record["refresh_ms"])
            if not np.all(flags):
                close(ns[~flags].mean()*1e-6, record["hit_ms"])
    return {"timed_requests": len(result["paths"])*result["requests"]}


def check_ranks(folder, plan, result):
    raw = folder / "ranks.npz"
    require(sha(raw) == result["ranks_sha256"], "Ranks changed")
    with np.load(raw) as archive:
        arrays = dict(archive)
    users = arrays.pop("users")
    event_ids = arrays.pop("event_ids")
    require(len(np.unique(event_ids)) == len(event_ids) == len(users) == result["targets"], "Duplicate events")
    masks = {key: arrays.pop(key) for key in ("recent", "older", "unseen", "organic")}
    masks["recommended"] = ~masks["organic"]
    require(all(int(m.sum()) == result["groups"][k] for k, m in masks.items()), "Target groups changed")
    require(np.all(sum(masks[k].astype(int) for k in ("recent", "older", "unseen")) == 1), "Group overlap")
    order = np.argsort(users, kind="stable")
    ids, starts, n = np.unique(users[order], return_index=True, return_counts=True)
    require(len(ids) == result["users_with_targets"], "Listener total changed")
    lookup = np.r_[0., 1 / np.log2(np.arange(2, 12)), 0.]
    sums = {}
    for key, rank in arrays.items():
        expected = result["paths"][key]
        base = arrays[key.split("+")[0]]
        require(np.all(rank >= 1), "Out of range")
        np.testing.assert_array_equal(rank == 1, base == 1)
        require(not np.any(masks["recent"] & (base <= 100) & (rank > 100)), "A protected repeat was removed")
        require(not np.any(masks["unseen"] & (rank < base)), "Memory introduced a never-observed target")
        values = (lookup[np.minimum(rank, 11)], (rank <= 100).astype(float), (rank == 1).astype(float))
        for metric, x in zip((*OUTCOMES, "hit@1"), values):
            close(x.mean(), expected["overall"][metric])
            for group, mask in masks.items():
                if mask.any():
                    close(x[mask].mean(), expected["groups"][group][metric])
            if metric in OUTCOMES:
                totals = np.add.reduceat(x[order], starts)
                close((totals / n).mean(), expected["user_macro"][metric])
                sums[key, metric] = totals
    tests, deltas = [], []
    for row in result["comparisons"]:
        a, b = row["left"], row["right"]
        x, y = arrays[a], arrays[b]
        require(int(((x <= 100) & (y > 100)).sum()) == row["difference"]["gained"], "Incorrect new hits")
        require(int(((x > 100) & (y <= 100)).sum()) == row["difference"]["lost"], "Incorrect lost hits")
        for metric in OUTCOMES:
            deltas.append(sums[a, metric] - sums[b, metric])
            tests.append(row["difference"][metric])
    # Independent aggregation by sorted per-user sums instead of the original count matrix.
    delta = np.stack(deltas, axis=1)
    rng = np.random.default_rng(plan["seed"])
    samples = np.empty((plan["bootstrap_draws"], len(tests)))
    for i in range(0, len(samples), 128):
        chunk = samples[i:i+128]
        draws = rng.integers(0, len(ids), size=(len(chunk), len(ids)))
        chunk[:] = delta[draws].sum(1)/n[draws].sum(1)[:, None]
    for j, spec in enumerate(tests):
        p = (1-spec["level"])/2
        close(np.quantile(samples[:, j], [p, 1-p]), spec["interval"])
    return {"rank_rows": len(arrays), "intervals_recomputed": len(tests), "draws": len(samples),
            "identical_top_one_membership": True, "no_unseen_target_promoted": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local evaluation directory, containing timing.npz and ranks.npz")
    args = parser.parse_args()
    plan, result = read("protocol"), read("results")
    summary = public(plan, result)
    if args.archive:
        summary.update(check_timing(args.archive, result))
        summary.update(check_ranks(args.archive, plan, result))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
