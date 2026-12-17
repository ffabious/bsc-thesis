#!/usr/bin/env python3
"""Use the history network only when a personal continuation is unavailable in the strict past."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blend_sasrec import checksum
from cache_informed_controller import HistoryRanker, substream
from cache_ranker import Lookup, REPORT, load_development, read
from cached_candidates import ranks_from_list
from continuous_service import timings
from evaluate_cache_informed import Paired
from evaluate_cache_ranker import frozen_rankers
from evaluate_personal_baselines import ADAPTIVE, FRESH
from personal_baselines import personal_ranking
from personal_continuations import PV_END, PV_START, initialize, prepare
from replay_encoder_pairs import terms
from replay_sasrec import quality
from run_sasrec import ROOT, write

RULE = "personal_global"
SELECT = "selective"


def listener_mix(users, network, request, first, second):
    """Match the expected network count separately per listener, accounting for target-free calls."""
    _, index, n = np.unique(users, return_inverse=True, return_counts=True)
    probability = np.bincount(index, weights=network)/n
    p = probability[index[request]]
    mix = {k: (1-p)*first[k]+p*second[k] for k in first}
    np.testing.assert_allclose(np.bincount(index, weights=probability[index]), np.bincount(index, weights=network),
                               rtol=0, atol=1e-10)
    return mix


def predict(key, state, window, lookup, ranker):
    use_network = key == FRESH or (key == SELECT and state.last not in state.links)
    if use_network:
        result = state.revise(ranker(window[None])[0].copy(), window)[0]
    else:
        result = personal_ranking(state, window, lookup, ranker.retriever.popular, RULE)
    return result, use_network


def measure(stream, seeds, observed, lookup):
    keys = [FRESH, RULE, SELECT]
    ranker = HistoryRanker(lookup, frozen_rankers()["history"])
    n = len(observed)

    def serve(i, key, profiles):
        state = profiles[int(stream["users"][i])]
        result = predict(key, state, stream["queries"][i], lookup, ranker)
        state.observe(int(observed[i]), int(stream["group_size"][i]))
        return result

    for key in keys:
        warm = initialize(seeds, 512)
        for i in range(64):
            serve(i, key, warm)
    del warm
    profiles = {k: initialize(seeds, 512) for k in keys}
    rows = {k: np.empty((n, 100), dtype=np.int32) for k in keys}
    times = {k: np.empty(n, dtype=np.int64) for k in keys}
    flags = {k: np.empty(n, dtype=bool) for k in keys}
    rng = np.random.default_rng(42)
    for begin in range(0, n, 256):
        for key in rng.permutation(keys).tolist():
            active = profiles[key]
            for i in range(begin, min(n, begin+256)):
                start = time.perf_counter_ns()
                result, network = serve(i, key, active)
                times[key][i] = time.perf_counter_ns()-start
                rows[key][i] = result
                flags[key][i] = network
        if begin % 25600 == 0:
            print("service", min(n, begin+256), "/", n, flush=True)
    if flags[RULE].any() or not flags[FRESH].all():
        raise ValueError("A reference changed branch")
    active = flags[SELECT]
    np.testing.assert_array_equal(rows[SELECT], np.where(active[:, None], rows[FRESH], rows[RULE]))
    for key in (FRESH, RULE):
        for u, s in profiles[key].items():
            chosen = profiles[SELECT][u]
            if s.last != chosen.last or s.links != chosen.links:
                raise ValueError("Decisions affected the memory")
    stats = {}
    for key in keys:
        if key == RULE:
            # There are no calls to the ranker on this path. An empty subset has no mean.
            row = timings(times[key], np.ones(n, dtype=bool))
            row.update(hit_ms=row["mean_ms"], refresh_ms=None, refreshes=0, refresh_fraction=0.)
        else:
            row = timings(times[key], flags[key])
        stats[key] = row
    ranks = {k: ranks_from_list(x+2, stream["target_request"], stream["targets"]) for k,x in rows.items()}
    return ranks, active, times, stats


def evaluate(stream, ranks, network, reference):
    req = stream["target_request"]
    users = stream["users"][req]
    np.testing.assert_array_equal(users, reference["users"])
    np.testing.assert_array_equal(stream["target_event_ids"], reference["event_ids"])
    for k in (RULE, FRESH):
        np.testing.assert_array_equal(ranks[k], reference[k])
    np.testing.assert_array_equal(ranks[SELECT], np.where(network[req], reference[FRESH], reference[RULE]))
    boot = Paired(users, repeats=10000)
    values = {k: terms(v) for k,v in ranks.items()}
    values[ADAPTIVE] = terms(reference[ADAPTIVE])
    values["mixture"] = listener_mix(stream["users"], network, req, values[RULE], values[FRESH])
    comparisons = {k: boot.difference(values[SELECT], values[k], .975 if k in (RULE, "mixture") else .95)
                   for k in (RULE, "mixture", FRESH, ADAPTIVE)}
    masks = {"available": ~network[req], "unavailable": network[req],
             **{k: reference[k] for k in ("recent", "older", "unseen")}}
    detail = {}
    for key, mask in masks.items():
        detail[key] = {"targets": int(mask.sum()), "network_targets": int(network[req][mask].sum()),
                       "quality": {k: quality(r[mask]) for k,r in ranks.items()}}
    return {"quality": {k: quality(r) for k,r in ranks.items()}, "groups": detail,
            "mixture": {k: float(x.mean()) for k,x in values["mixture"].items()},
            "selective_minus": comparisons, "interval_checks": boot.checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/selective-ranking")
    parser.add_argument("--report", type=Path, default=REPORT / "selective-ranking/results.json")
    args = parser.parse_args()
    if args.report.exists() or args.output.exists():
        parser.error("Choose unused outputs")
    torch.set_num_threads(4)
    previous = read(REPORT / "personal-baselines/results.json")
    archive = ROOT / "data/runs/personal-baselines/ranks.npz"
    if checksum(archive) != previous["ranks_sha256"]:
        raise ValueError("H23 ranks changed")
    raw, _, data, proof = load_development(args.inputs)
    stream, _, _ = substream(raw, PV_START, PV_END)
    lookup = Lookup.from_train(data)
    seeds, observed, _ = prepare(data, proof, stream)
    ranks, network, times, stats = measure(stream, seeds, observed, lookup)
    with np.load(archive) as reference:
        summary = evaluate(stream, ranks, network, reference)
    args.output.mkdir(parents=True)
    path = args.output / "trace.npz"
    np.savez_compressed(path, users=stream["users"], request=stream["target_request"], network=network,
                        ranks=ranks[SELECT], **times)
    summary.update(split="policy_valid", requests=len(network), targets=len(ranks[SELECT]),
                   bootstrap_users=len(np.unique(stream["users"][stream["target_request"]])),
                   timings=stats, seed=42, draws=10000, block=256, warmup=64, threads=4,
                   exact_branch_lists=True, identical_final_memory=True, rank_match=True,
                   reference_sha256=checksum(archive), trace_sha256=checksum(path))
    write(args.report, summary)


if __name__ == "__main__":
    main()
