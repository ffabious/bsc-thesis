#!/usr/bin/env python3
"""Measure a bounded personal continuation memory on fresh and selectively refreshed H11 lists."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from blend_sasrec import checksum
from cache_informed_controller import HistoryRanker, activity_prefix, substream
from cache_ranker import Lookup, REPORT, load_development, read
from cached_candidates import ranks_from_list
from continuous_service import Service, timings
from evaluate_cache_informed import Paired, controllers_for
from evaluate_cache_ranker import frozen_rankers
from personal_continuations import PV_END, PV_START, footprint, initialize, prepare
from replay_encoder_pairs import terms
from replay_sasrec import quality
from run_sasrec import ROOT, memory, write

MODES = {
    "both": (128, False, True, 16),
    "successor_only": (128, False, True, 0),
    "tail_only": (128, False, False, 16),
    "smaller": (32, False, True, 16),
    "larger": (512, False, True, 16),
    "singleton": (128, True, True, 16),
}


def correct(state, i, stream, observed, base, *, promote=True, tail=16):
    profile = state[int(stream["users"][i])]
    result = profile.revise(base, stream["queries"][i], promote, tail)
    profile.observe(int(observed[i]), int(stream["group_size"][i]))
    return result


def direct(stream, prefix, lookup, seeds, observed, names, original, capacities=(0, 128)):
    """Time the real, isolated states before consuming any validation labels."""
    models, thresholds, _ = controllers_for("history")
    ranker = HistoryRanker(lookup, frozen_rankers()["history"])

    def fresh(i):
        return ranker(stream["queries"][i:i+1])[0]

    def new_service(name):
        return Service(name, stream, fresh, prefix, lookup, models, thresholds)

    tags = {0: "", 128: "+memory", 512: "+memory512"}
    variants = {name + tags[cap]: cap for name in names for cap in capacities}
    keys = list(variants)
    n = len(observed)
    for key, cap in variants.items():
        warm = new_service(key.split("+")[0])
        profile = initialize(seeds, cap) if cap else None
        for i in range(64):
            base, _ = warm.serve(i)
            if profile is not None:
                correct(profile, i, stream, observed, base)
    services = {key: new_service(key.split("+")[0]) for key in keys}
    profiles = {key: initialize(seeds, cap) for key, cap in variants.items() if cap}
    before = {cap: footprint(profiles[names[0] + tags[cap]]) for cap in capacities if cap}
    duration = {key: np.empty(n, dtype=np.int64) for key in keys}
    flags = {key: np.empty(n, dtype=bool) for key in keys}
    rows = {key: np.empty((n, 100), dtype=np.int32) for key in keys}
    rng = np.random.default_rng(42)
    for start in range(0, n, 256):
        for key in rng.permutation(keys).tolist():
            service, profile = services[key], profiles.get(key)
            for i in range(start, min(start+256, n)):
                begin = time.perf_counter_ns()
                result, update = service.serve(i)
                if profile is not None:
                    result = correct(profile, i, stream, observed, result)[0]
                duration[key][i] = time.perf_counter_ns() - begin
                rows[key][i] = result
                flags[key][i] = update
        if start % 25600 == 0:
            print("service", min(start+256, n), "/", n, flush=True)
    stats = {}
    for key in keys:
        name = key.split("+")[0]
        np.testing.assert_array_equal(flags[key], original[name + "/flags"])
        stats[key] = timings(duration[key], flags[key])
    after = {cap: footprint(profiles[names[0] + tags[cap]]) for cap in capacities if cap}
    if capacities == (0, 128):
        before, after = before[128], after[128]
    return rows, duration, {"timings": stats, "memory_initial": before, "memory_final": after}


def differential(ranks, base, repeat, bootstrap, confidence):
    new, old = terms(ranks), terms(base)
    result = {}
    for key in new:
        delta = new[key] - old[key]
        sums = np.bincount(bootstrap.index, weights=delta)
        values = bootstrap.weights @ sums / bootstrap.denom
        p = (1-confidence)/2
        bounds = np.quantile(values, [p, 1-p])
        direct = sums[bootstrap.draws].sum(1) / bootstrap.counts[bootstrap.draws].sum(1)
        np.testing.assert_allclose(bounds, np.quantile(direct, [p, 1-p]), rtol=0, atol=1e-14)
        result[key] = {"difference": float(delta.mean()), "level": confidence, "interval": bounds.tolist(),
                       "in_window_contribution": float(delta[repeat].sum()/len(delta)),
                       "outside_contribution": float(delta[~repeat].sum()/len(delta))}
    result["gained"] = int(((ranks <= 100) & (base > 100)).sum())
    result["lost"] = int(((ranks > 100) & (base <= 100)).sum())
    return result


def evaluate(stream, rows, observed, seeds, name, reference, bootstrap, repeat, archive):
    base = rows[name]
    request, targets = stream["target_request"], stream["targets"]
    original = ranks_from_list(base+2, request, targets)
    np.testing.assert_array_equal(np.minimum(reference[name+"/ranks"], 101), np.minimum(original, 101))
    archive[name+"/original"] = original

    def scores(ranks):
        return {"all": quality(ranks), "in_window": quality(ranks[repeat]), "outside": quality(ranks[~repeat])}

    results = {"original": scores(original)}
    for mode, (capacity, single_only, promote, tail) in MODES.items():
        state = initialize(seeds, capacity, single_only)
        recommendations = np.empty_like(base)
        counters = np.zeros((len(base), 3), dtype=np.int16)
        for i, current in enumerate(base):
            result = correct(state, i, stream, observed, current, promote=promote, tail=tail)
            recommendations[i] = result[0]
            counters[i] = result[1:]
        if mode == "both":
            np.testing.assert_array_equal(recommendations, rows[name + "+memory"])
        if np.any(np.diff(np.sort(recommendations, axis=1), axis=1) <= 0) or recommendations.min() < 0:
            raise ValueError("Duplicated or unknown ID in the result")
        ranks = ranks_from_list(recommendations+2, request, targets)
        if np.any((ranks[repeat] > 100) & (original[repeat] <= 100)):
            raise ValueError("A protected repeat was removed")
        if not promote:
            np.testing.assert_array_equal(base[:, :10], recommendations[:, :10])
        confidence = .975 if mode == "both" and name == "always" else .95
        delta = differential(ranks, original, repeat, bootstrap, confidence)
        results[mode] = {**scores(ranks), "minus_original": delta, "capacity": capacity,
                         "successor_moves": int(counters[:, 0].sum()), "successor_inserts": int(counters[:, 1].sum()),
                         "mean_tail": float(counters[:, 2].mean()), "memory_final": footprint(state)}
        archive[name+"/"+mode] = ranks
        print(name, mode, results[mode]["all"], flush=True)
    np.testing.assert_array_equal(np.minimum(archive[name+"/both"], 11),
                                  np.minimum(archive[name+"/successor_only"], 11))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, default=ROOT / "data/runs/continuous-service/history.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/personal-continuations")
    parser.add_argument("--report", type=Path, default=REPORT / "personal-continuations/results.json")
    args = parser.parse_args()
    if args.report.exists() or args.output.exists():
        parser.error("Choose unused outputs")
    torch.set_num_threads(4)
    previous = read(REPORT / "continuous-service/history.json")
    if checksum(args.reference) != previous["trace_sha256"]:
        raise ValueError("Continuous reference trace changed")
    raw, _, data, proof = load_development(args.inputs)
    stream, _, _ = substream(raw, PV_START, PV_END)
    lookup = Lookup.from_train(data)
    seeds, observed, elapsed = prepare(data, proof, stream)
    prefix = activity_prefix(raw, data, PV_START)
    names = ["always", next(k for k in previous["paths"] if k.startswith("informed/"))]
    with np.load(args.reference) as reference:
        rows, duration, benchmark = direct(stream, prefix, lookup, seeds, observed, names, reference)
        request = stream["target_request"]
        users = stream["users"][request]
        repeat = (stream["queries"][request] == stream["targets"][:, None]).any(axis=1)
        bootstrap = Paired(users, repeats=10_000)
        archive = {"users": users, "in_window": repeat, "event_ids": stream["target_event_ids"]}
        result = {k: evaluate(stream, rows, observed, seeds, k, reference, bootstrap, repeat, archive)
                  for k in names}
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "ranks.npz", **archive)
    np.savez_compressed(args.output / "timings.npz", **duration)
    benchmark.update(prefix_preparation_seconds=elapsed, warmup=64, block_size=256, threads=4,
                     timing="CPU, B=1, continuous service with the memory read and write included")
    result.update(split="policy_valid", requests=len(observed), users=len(np.unique(stream["users"])),
                  targets=len(users), users_with_target=len(np.unique(users)), in_window=int(repeat.sum()),
                  seed=42, bootstrap_repeats=10000, reference_sha256=previous["trace_sha256"],
                  trace_sha256=checksum(args.output / "timings.npz"), ranks_sha256=checksum(args.output / "ranks.npz"),
                  benchmark=benchmark, **memory("cpu"))
    write(args.report, result)


if __name__ == "__main__":
    main()
