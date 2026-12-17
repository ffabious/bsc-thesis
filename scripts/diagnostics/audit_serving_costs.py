#!/usr/bin/env python3
"""Decompose previously measured request times. This audit reads no outcomes or model inputs."""

import argparse
from pathlib import Path
import hashlib
import json

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/experiments"


def summarize(reference, candidate, updates, block=256):
    """Positive savings favor the candidate. Keep whole interleaved timing blocks together."""
    if (reference.shape != candidate.shape or reference.shape != updates.shape or reference.ndim != 1
            or updates.dtype != bool or not updates.any() or updates.all() or block < 1
            or len(reference) <= 3*block or np.any(reference <= 0) or np.any(candidate <= 0)):
        raise ValueError("Expected matched positive times, both actions and at least four blocks")
    a, b = reference.astype(np.float64)/1e6, candidate.astype(np.float64)/1e6
    benefit = a-b
    groups = {}
    for key, take in (("hit", ~updates), ("refresh", updates)):
        groups[key] = {"requests": int(take.sum()), "reference_ms": float(a[take].mean()),
                       "candidate_ms": float(b[take].mean()), "contribution_ms": float(benefit[take].sum()/len(a))}
    np.testing.assert_allclose(sum(r["contribution_ms"] for r in groups.values()), a.mean()-b.mean(), atol=1e-14)
    starts = np.arange(0, len(a), block)
    quarters = []
    for part in np.array_split(starts, 4):
        sl = slice(part[0], part[-1]+block)
        quarters.append({"blocks": len(part), "requests": len(a[sl]),
                         "mean_saving": float(1-b[sl].mean()/a[sl].mean()),
                         "p95_change": float(np.quantile(b[sl], .95)/np.quantile(a[sl], .95)-1)})
    if sum(r["requests"] for r in quarters) != len(a):
        raise ValueError("A partial timing block was lost")
    blocks = np.add.reduceat(reference.astype(np.int64)-candidate.astype(np.int64), starts)
    return {"reference_ms": float(a.mean()), "candidate_ms": float(b.mean()),
            "mean_saving": float(1-b.mean()/a.mean()), "p95_change": float(np.quantile(b,.95)/np.quantile(a,.95)-1),
            "actions": groups, "block_size": block, "blocks": len(blocks), "faster_blocks": int((blocks > 0).sum()),
            "slower_blocks": int((blocks < 0).sum()), "ties": int((blocks == 0).sum()), "quarters": quarters}


def verify(file, record, reference, candidate, flags, dual=False):
    if hashlib.sha256(file.read_bytes()).hexdigest() != record["trace_sha256"]:
        raise ValueError("The timing archive changed")
    suffix = "/ns" if dual else ""
    with np.load(file) as saved:
        result = summarize(saved[reference+suffix], saved[candidate+suffix], saved[flags])
    for key, prefix in ((reference, "reference"), (candidate, "candidate")):
        row = record["paths"][key]["time"] if dual else record["benchmark"]["timings"][key]
        np.testing.assert_allclose(row["mean_ms"], result[prefix+"_ms"], atol=1e-14, rtol=0)
        if key == candidate:
            if row["refreshes"] != result["actions"]["refresh"]["requests"]:
                raise ValueError("The number of measured updates changed")
            for action in ("hit","refresh"):
                np.testing.assert_allclose(row[action+"_ms"], result["actions"][action]["candidate_ms"], atol=1e-14)
    return {"reference": reference, "candidate": candidate, "source_sha256": record["trace_sha256"], **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "data/runs")
    args = parser.parse_args()
    c = json.loads((REPORT / "memory-transfer/results.json").read_text())
    pilot = json.loads((REPORT / "fixed-mixture-schedules/policy-valid.json").read_text())
    memory = args.runs / "memory-transfer/evaluation/timing.npz"
    compare = lambda key: verify(memory, c, key, "informed/q060+memory512", "informed/q060/flags")
    data = {"cohort_c": compare("always"), "cohort_c_equal_memory": compare("always+memory512"),
            "two_branch_pilot": verify(args.runs / "fixed-mixture-schedules/trace.npz", pilot,
                                       "always", "all", "all/actions", dual=True)}
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
