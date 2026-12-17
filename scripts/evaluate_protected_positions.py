#!/usr/bin/env python3
"""Evaluate list updates restricted to certified prior tracks in the development stream."""

import argparse
from pathlib import Path

import numpy as np

from blend_sasrec import checksum
from cache_informed_controller import history_rankings, substream
from cache_ranker import Lookup, REPORT, load_development, read
from cached_candidates import ranks_from_list
from evaluate_cache_informed import Paired
from evaluate_memory_transfer import labels
from evaluate_personal_continuations import differential
from personal_continuations import PV_END, PV_START, initialize, prepare
from protected_positions import protected_list
from replay_sasrec import quality
from run_sasrec import ROOT, write

MODES = {"novel": (False, False), "strict": (True, False),
         "novel_tail": (False, True), "strict_tail": (True, True)}


def retrieve(stream, fresh, flags):
    current = {}
    refs = np.empty(len(flags), dtype=np.int32)
    for i, user in enumerate(stream["users"]):
        if flags[i]:
            current[user] = i
        refs[i] = current[user]
    return fresh[refs]


def evaluate(stream, base, observation, seeds, name, original, groups, bootstrap):
    profiles = initialize(seeds, 512)
    targets, req = stream["targets"], stream["target_request"]
    reference = original[name + "/original"]
    np.testing.assert_array_equal(reference, ranks_from_list(base+2, req, targets))
    updated = {key: np.empty_like(base) for key in MODES}
    for i, before in enumerate(base):
        state = profiles[int(stream["users"][i])]
        window = stream["queries"][i]
        if state.last != window[-1]:
            raise ValueError("The continuation state and history disagree")
        for key, (lock, tail) in MODES.items():
            updated[key][i] = protected_list(state, before, window, freeze_recent=lock, add_tail=tail)
        state.observe(int(observation[i]), int(stream["group_size"][i]))
    ranks = {"original": reference, "full_memory": original[name + "/larger"]}
    summary = {}
    for key, result in updated.items():
        np.testing.assert_array_equal(result[:, 0], base[:, 0])
        if np.any(np.diff(np.sort(result, axis=1), axis=1) <= 0) or np.any(result < 0):
            raise ValueError("Invalid track returned")
        ranks[key] = ranks_from_list(result+2, req, targets)
        mask = groups["unseen"] | (groups["recent"] & MODES[key][0])
        np.testing.assert_array_equal(ranks[key][mask], reference[mask])
        if np.any((reference <= 10) & (ranks[key] > 100)):
            raise ValueError("An original top-ten target was removed")
        summary[key] = {"changed_top_10": int((result[:, :10] != base[:, :10]).any(1).sum()),
                        "changed_top_100": int((result != base).any(1).sum()),
                        "protected_targets": int(mask.sum()), "protected_rank_changes": 0}
    for key, row in ranks.items():
        stats = summary.setdefault(key, {})
        stats["overall"] = quality(row)
        stats["groups"] = {k: quality(row[v]) for k, v in groups.items() if k != "organic"}
        if key == "original":
            continue
        level = .975 if name == "always" and key == "strict" else .95
        delta = differential(row, reference, groups["recent"], bootstrap, level)
        stats["minus_original"] = delta
        print(name, key, stats["overall"], flush=True)
    return summary, ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path, default=REPORT / "protected-positions/results.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/protected-positions")
    args = parser.parse_args()
    if args.report.exists() or args.output.exists():
        parser.error("Choose unused outputs")
    h16 = ROOT / "data/runs/continuous-service/history.npz"
    h19 = ROOT / "data/runs/personal-continuations/ranks.npz"
    recorded = read(REPORT / "personal-continuations/results.json")
    if checksum(h16) != recorded["reference_sha256"] or checksum(h19) != recorded["ranks_sha256"]:
        raise ValueError("Prior validation artifacts changed")
    raw, _, data, proof = load_development(args.inputs)
    stream, _, _ = substream(raw, PV_START, PV_END)
    seeds, observed, _ = prepare(data, proof, stream)
    fresh = history_rankings(stream["queries"], Lookup.from_train(data))
    files = [f"events/{k}.parquet" for k in ("train", "model_valid", "controller_train", "policy_valid")]
    groups = labels(data, files, stream)
    users = stream["users"][stream["target_request"]]
    bootstrap = Paired(users, repeats=10_000)
    arrays = {"users": users, "event_ids": stream["target_event_ids"], **groups}
    result = {"split": "policy_valid", "seed": 42, "draws": 10000, "requests": len(observed),
              "targets": len(users), "target_users": len(np.unique(users)), "memory_capacity": 512,
              "groups": {k: int(v.sum()) for k,v in groups.items() if k != "organic"}}
    candidate = next(k for k in recorded if k.startswith("informed/"))
    with np.load(h16) as trace, np.load(h19) as original:
        np.testing.assert_array_equal(stream["target_event_ids"], original["event_ids"])
        np.testing.assert_array_equal(groups["recent"], original["in_window"])
        for name in ("always", candidate):
            base = retrieve(stream, fresh, trace[name+"/flags"])
            result[name], ranks = evaluate(stream, base, observed, seeds, name, original, groups, bootstrap)
            arrays.update({name+"/"+k: r for k,r in ranks.items()})
    result["timing_gate"] = any(all(result["always"][mode]["minus_original"][metric]["interval"][0] > 0
                                    for metric in ("ndcg@10", "recall@100")) for mode in ("strict", "novel"))
    args.output.mkdir(parents=True)
    path = args.output / "ranks.npz"
    np.savez_compressed(path, **arrays)
    result["ranks_sha256"] = checksum(path)
    write(args.report, result)


if __name__ == "__main__":
    main()
