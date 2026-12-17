#!/usr/bin/env python3
"""Replay simple personal-memory rankings and neural rankers at equal personal capacity."""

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
from evaluate_cache_informed import controllers_for
from evaluate_cache_ranker import frozen_rankers
from evaluate_memory_transfer import labels, metrics
from personal_baselines import RULES, check_ranking, personal_ranking
from personal_continuations import PV_END, PV_START, initialize, prepare
from run_sasrec import ROOT, write

FRESH, ADAPTIVE = "fresh_memory", "adaptive_memory"
PATHS = (*RULES, FRESH, ADAPTIVE)


def design():
    primary = [["personal_global", FRESH]]
    secondary = [[k, base] for k in RULES for base in (FRESH, ADAPTIVE) if [k, base] not in primary]
    secondary += [["personal", "recency"], ["personal_global", "personal"]]
    return {"primary": primary, "secondary": secondary, "seed": 42, "bootstrap_draws": 10000,
            "confidence": .975, "secondary_confidence": .95}


def replay(stream, prefix, lookup, seeds, observed, informed):
    ranker = HistoryRanker(lookup, frozen_rankers()["history"])
    popular = ranker.retriever.popular
    models, thresholds, _ = controllers_for("history")

    def fresh(i):
        return ranker(stream["queries"][i:i+1])[0]

    def start(key):
        profiles = initialize(seeds, 512)
        base = None if key in RULES else Service("always" if key == FRESH else informed,
                                                  stream, fresh, prefix, lookup, models, thresholds)
        return profiles, base

    def serve(i, key, profiles, service):
        state = profiles[int(stream["users"][i])]
        window = stream["queries"][i]
        if service is None:
            result = personal_ranking(state, window, lookup, popular, key)
            update = True
        else:
            base, update = service.serve(i)
            result = state.revise(base, window)[0]
        state.observe(int(observed[i]), int(stream["group_size"][i]))
        return result, update

    for key in PATHS:
        warm = start(key)
        for i in range(64):
            serve(i, key, *warm)
    del warm
    profiles = {k: start(k) for k in PATHS}
    n = len(observed)
    rows = {k: np.empty((n, 100), dtype=np.int32) for k in PATHS}
    times = {k: np.empty(n, dtype=np.int64) for k in PATHS}
    flags = {k: np.empty(n, dtype=bool) for k in PATHS}
    rng = np.random.default_rng(42)
    for begin in range(0, n, 256):
        for key in rng.permutation(PATHS).tolist():
            memory, service = profiles[key]
            for i in range(begin, min(n, begin+256)):
                t = time.perf_counter_ns()
                result, update = serve(i, key, memory, service)
                times[key][i] = time.perf_counter_ns()-t
                rows[key][i] = result
                flags[key][i] = update
        if begin % 25600 == 0:
            print("service", min(n, begin+256), "/", n, flush=True)

    # Rebuild profiles independently of the measured calls, then sort by explicit priorities.
    check = initialize(seeds, 512)
    chosen = set(np.random.default_rng(42).choice(n, min(n, 1024), replace=False).tolist())
    for i, u in enumerate(stream["users"]):
        profile = check[u]
        if i in chosen:
            for k in RULES:
                check_ranking(profile, stream["queries"][i], lookup, popular, k, rows[k][i])
        profile.observe(int(observed[i]), int(stream["group_size"][i]))
    for key, (states, _) in profiles.items():
        if any(s.last != check[u].last or s.links != check[u].links for u,s in states.items()):
            raise ValueError(f"Different final personal state for {key}")
        if (np.any(rows[key] < 0) or np.any(rows[key] >= len(lookup.ids)-2)
                or np.any(np.diff(np.sort(rows[key], axis=1), axis=1) <= 0)):
            raise ValueError(f"Invalid recommendations for {key}")
    ranks = {k: ranks_from_list(x+2, stream["target_request"], stream["targets"]) for k,x in rows.items()}
    service = {k: timings(times[k], flags[k]) for k in PATHS}
    return ranks, times, flags, {"timings": service, "priority_checks": len(chosen)*len(RULES),
                                 "identical_final_memory": True, "threads": 4, "block": 256, "warmup": 64}


def summarize(stream, masks, ranks, benchmark, plan):
    users = stream["users"][stream["target_request"]]
    result = metrics(ranks, masks, users, plan)
    for k in PATHS:
        r = ranks[k]
        totals = result["paths"][k]
        totals["covered_10"] = int((r <= 10).sum())
        totals["covered_100"] = int((r <= 100).sum())
    result.update(users=len(np.unique(stream["users"])), requests=len(stream["users"]),
                  capacity=512, benchmark=benchmark)
    return result


def allowed_transfer(result):
    time_rows = result["benchmark"]["timings"]
    return [p["left"] for p in result["comparisons"]
            if p["right"] == FRESH and p["left"] in ("personal", "personal_global")
            and time_rows[p["left"]]["mean_ms"] < time_rows[FRESH]["mean_ms"]
            and any(p["difference"][metric]["interval"][0] > 0 for metric in ("ndcg@10", "recall@100"))]


def save(output, report, stream, ranks, masks, times, flags, results):
    output.mkdir(parents=True)
    users = stream["users"][stream["target_request"]]
    np.savez_compressed(output / "ranks.npz", users=users, event_ids=stream["target_event_ids"], **masks, **ranks)
    np.savez_compressed(output / "timing.npz", **times, **{k+"/flags":x for k,x in flags.items()})
    results.update(ranks_sha256=checksum(output / "ranks.npz"), timing_sha256=checksum(output / "timing.npz"))
    write(report, results)
    print("Finished", results["requests"], "requests and", results["targets"], "targets", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/personal-baselines")
    parser.add_argument("--report", type=Path, default=REPORT / "personal-baselines/results.json")
    args = parser.parse_args()
    if args.report.exists() or args.output.exists():
        parser.error("Choose unused outputs")
    torch.set_num_threads(4)
    h16 = ROOT / "data/runs/continuous-service/history.npz"
    h19 = ROOT / "data/runs/personal-continuations/ranks.npz"
    prior = read(REPORT / "personal-continuations/results.json")
    if checksum(h16) != prior["reference_sha256"] or checksum(h19) != prior["ranks_sha256"]:
        raise ValueError("Reference actions or results changed")
    raw, _, data, proof = load_development(args.inputs)
    stream, _, _ = substream(raw, PV_START, PV_END)
    lookup = Lookup.from_train(data)
    seeds, observed, _ = prepare(data, proof, stream)
    prefix = activity_prefix(raw, data, PV_START)
    informed = next(k for k in prior if k.startswith("informed/"))
    ranks, times, flags, benchmark = replay(stream, prefix, lookup, seeds, observed, informed)
    with np.load(h16) as actions, np.load(h19) as archive:
        np.testing.assert_array_equal(stream["target_event_ids"], archive["event_ids"])
        for key, name in ((FRESH, "always"), (ADAPTIVE, informed)):
            np.testing.assert_array_equal(archive[name+"/larger"], ranks[key])
            np.testing.assert_array_equal(actions[name+"/flags"], flags[key])
    files = [f"events/{k}.parquet" for k in ("train", "model_valid", "controller_train", "policy_valid")]
    groups = labels(data, files, stream)
    plan = design()
    result = summarize(stream, groups, ranks, benchmark, plan)
    result.update(split="policy_valid", design=plan, transfer_gate=allowed_transfer(result),
                  h16_actions_match=True, h19_ranks_match=True)
    save(args.output, args.report, stream, ranks, groups, times, flags, result)


if __name__ == "__main__":
    main()
