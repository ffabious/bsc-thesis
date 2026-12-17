#!/usr/bin/env python3
"""Measure predeclared profile corrections on two live H11 schedules after the PV quality check."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blend_sasrec import checksum
from cache_informed_controller import HistoryRanker, activity_prefix, substream
from cache_ranker import Lookup, REPORT, load_development, read
from cached_candidates import ranks_from_list
from continuous_service import Service, timings
from evaluate_cache_informed import controllers_for
from evaluate_cache_ranker import frozen_rankers
from personal_continuations import PV_END, PV_START, initialize, prepare
from protected_positions import protected_list
from run_sasrec import ROOT, write

MODES = ("original", "full_memory", "novel", "strict")


def measure(name, inputs, references):
    stream, prefix, lookup, seeds, observed = inputs
    flags, ranks = references
    models, thresholds, _ = controllers_for("history")
    ranker = HistoryRanker(lookup, frozen_rankers()["history"])

    def fresh(i):
        return ranker(stream["queries"][i:i+1])[0]

    def start(mode):
        service = Service(name, stream, fresh, prefix, lookup, models, thresholds)
        return service, initialize(seeds, 512) if mode != "original" else None

    def serve(i, mode, service, profiles):
        base, update = service.serve(i)
        if profiles is None:
            return base, update
        state = profiles[int(stream["users"][i])]
        window = stream["queries"][i]
        if mode == "full_memory":
            result = state.revise(base, window)[0]
        else:
            result = protected_list(state, base, window, freeze_recent=mode == "strict", add_tail=False)
        state.observe(int(observed[i]), int(stream["group_size"][i]))
        return result, update

    for mode in MODES:
        warm = start(mode)
        for i in range(64):
            serve(i, mode, *warm)
    del warm
    services = {m: start(m) for m in MODES}
    n = len(observed)
    rows = {m: np.empty((n, 100), dtype=np.int32) for m in MODES}
    times = {m: np.empty(n, dtype=np.int64) for m in MODES}
    actions = {m: np.empty(n, dtype=bool) for m in MODES}
    rng = np.random.default_rng(42)
    for begin in range(0, n, 256):
        for mode in rng.permutation(MODES).tolist():
            service, profiles = services[mode]
            for i in range(begin, min(n, begin+256)):
                t = time.perf_counter_ns()
                result, update = serve(i, mode, service, profiles)
                times[mode][i] = time.perf_counter_ns()-t
                actions[mode][i] = update
                rows[mode][i] = result
        if begin % 25600 == 0:
            print(name, min(n, begin+256), "/", n, flush=True)
    stats = {}
    for mode in MODES:
        np.testing.assert_array_equal(actions[mode], flags)
        actual = ranks_from_list(rows[mode]+2, stream["target_request"], stream["targets"])
        np.testing.assert_array_equal(actual, ranks[name+"/"+mode])
        stats[mode] = timings(times[mode], actions[mode])
    return stats, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--quality", type=Path, default=REPORT / "protected-positions/results.json")
    parser.add_argument("--ranks", type=Path, default=ROOT / "data/runs/protected-positions/ranks.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/protected-positions/timing.npz")
    parser.add_argument("--report", type=Path, default=REPORT / "protected-positions/timing.json")
    args = parser.parse_args()
    if args.report.exists() or args.output.exists():
        parser.error("Choose unused outputs")
    source = args.quality
    h16 = ROOT / "data/runs/continuous-service/history.npz"
    h22 = args.ranks
    quality = read(source)
    if not quality["timing_gate"] or checksum(h22) != quality["ranks_sha256"]:
        raise ValueError("The quality check did not pass or the replay changed")
    if checksum(h16) != read(REPORT / "continuous-service/history.json")["trace_sha256"]:
        raise ValueError("H16 actions changed")
    torch.set_num_threads(4)
    raw, _, data, proof = load_development(args.inputs)
    stream, _, _ = substream(raw, PV_START, PV_END)
    lookup = Lookup.from_train(data)
    seeds, observed, _ = prepare(data, proof, stream)
    prefix = activity_prefix(raw, data, PV_START)
    result, samples = {}, {}
    with np.load(h16) as trace, np.load(h22) as ranks:
        np.testing.assert_array_equal(stream["target_event_ids"], ranks["event_ids"])
        for name in ("always", next(k for k in quality if k.startswith("informed/"))):
            flags = trace[name+"/flags"]
            stats, times = measure(name, (stream, prefix, lookup, seeds, observed), (flags, ranks))
            result[name] = stats
            samples[name+"/flags"] = flags
            samples.update({name+"/"+k: v for k,v in times.items()})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output, **samples)
    result.update(split="policy_valid", inputs_sha256=checksum(source), timing_sha256=checksum(args.output),
                  requests=len(observed), seed=42, threads=4, warmup=64, block=256,
                  complete_action_match=True, complete_rank_match=True)
    write(args.report, result)


if __name__ == "__main__":
    main()
