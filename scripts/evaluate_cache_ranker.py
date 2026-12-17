#!/usr/bin/env python3
"""Compare frozen H10, H11 and H12 rankings, their candidate coverage and sensitivity to refresh."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from blend_sasrec import checksum
from cache_ranker import METHODS, PV_START, REPORT, TUNE_START, Lookup, load_development, read, score_requests
from compare_sasrec import paired_intervals
from history_candidates import history_stream
from replay_encoder_pairs import terms
from replay_sasrec import quality
from run_sasrec import ROOT, memory, write

SCHEDULES = ("always", "never", "events_2", "events_5", "events_10", "events_20", "events_50", "hybrid_2_300")


def frozen_rankers():
    result = {}
    for name in ("cache", "history"):
        folder = REPORT / f"{name}-ranker"
        spec = read(folder / "training.json")
        if (spec["fit_end"] != 23667205 or spec["tuning_start"] != TUNE_START
                or spec["policy_validation_start"] != PV_START or checksum(folder / "model.json") != spec["model_sha256"]):
            raise ValueError(f"{name} ranker no longer matches the CT record")
        result[name] = read(folder / "model.json")
    return result


def view_for_policy(stream, policies, name):
    idx, = [j for j, p in enumerate(policies) if p["name"] == name]
    return dict(stream, refs=stream["grid_refs"][idx], refresh=stream["grid_refresh"][idx],
                cached_ranks=stream["grid_ranks"][idx])


def decompose(a, b, groups):
    """Signed a minus b. Each group's contribution uses all targets in the denominator."""
    if not np.all(np.stack(list(groups.values())).sum(0) == 1):
        raise ValueError("Groups must partition the target set")
    left, right = terms(a), terms(b)
    result = {}
    for name, take in groups.items():
        stats = {"targets": int(take.sum())}
        for key in left:
            delta = left[key] - right[key]
            stats[key] = {"contribution": float(delta[take].sum() / len(a)),
                          "left": float(left[key][take].mean()) if take.any() else None,
                          "right": float(right[key][take].mean()) if take.any() else None}
        result[name] = stats
    for key in left:
        np.testing.assert_allclose(sum(r[key]["contribution"] for r in result.values()),
                                   (left[key] - right[key]).mean(), atol=1e-14)
    return result


def summarize(stream, selected, methods, reach):
    target_take = selected[stream["target_request"]]
    requested = stream["target_request"][target_take]
    users, targets = stream["users"][requested], stream["targets"][target_take]
    histories = stream["queries"][requested]
    seen = (histories == targets[:, None]).any(axis=1)
    last = targets == histories[:, -1]
    a, b = methods["events_10/learned"], methods["history/learned"]
    left, right = reach["events_10"], reach["history"]
    result = {"requests": int(selected.sum()), "targets": len(a), "users_with_target": len(np.unique(users)),
              "candidate_coverage": {k: float(r.mean()) for k, r in reach.items()},
              "quality": {k: quality(r) for k, r in methods.items()},
              "primary_cache_minus_history": paired_intervals(a, b, users, 42),
              "coverage_decomposition": decompose(a, b, {"both": left & right, "cache_only": left & ~right,
                                                         "history_only": right & ~left, "neither": ~left & ~right}),
              "target_decomposition": decompose(a, b, {"immediate": last, "other_in_window": ~last & seen,
                                                       "outside_window": ~seen}),
              "ablation": {}, "relative_to_fresh_readout": {}}
    combined = methods["fill_events_10/learned"]
    result["primary_fill_minus_history"] = paired_intervals(combined, b, users, 42)
    result["fill_decomposition"] = decompose(combined, b, {"immediate": last, "other_in_window": ~last & seen,
                                                          "outside_window": ~seen})
    result["fill_relative_to_fresh_readout"] = {}
    for model in ["events_10", "history"]:
        for baseline in METHODS[:-1]:
            result["ablation"][f"{model}/learned_minus_{baseline}"] = paired_intervals(
                methods[f"{model}/learned"], methods[f"{model}/{baseline}"], users, 42)
    for name in SCHEDULES:
        result["fill_relative_to_fresh_readout"][name] = paired_intervals(
            methods[f"fill_{name}/learned"], methods["fill_always/learned"], users, 42)
        result["relative_to_fresh_readout"][name] = paired_intervals(
            methods[f"{name}/learned"], methods["always/learned"], users, 42)
    return result


def evaluate(stream, policies, lookup, models, selected):
    methods, reach, counts = {}, {}, {}
    for name in [*SCHEDULES, "history"]:
        if name == "history":
            view = history_stream(stream, lookup)
        else:
            view = view_for_policy(stream, policies, name)
        model = models["history" if name == "history" else "cache"]
        ranks, available = score_requests(view, lookup, model, selected, name in ("events_10", "history"))
        methods.update({f"{name}/{k}": r for k, r in ranks.items()})
        reach[name] = available
        counts[name] = int(view["refresh"][selected].sum()) if name != "history" else None
        print(name, quality(ranks["learned"]), "recall ceiling", float(available.mean()), flush=True)
        if name != "history":
            filled = dict(view, keep_history=True)
            filled.pop("cached_ranks")
            reranked, eligible = score_requests(filled, lookup, models["history"], selected, detailed=False)
            methods[f"fill_{name}/learned"] = reranked["learned"]
            reach[f"fill_{name}"] = eligible
            print(f"fill_{name}", quality(reranked["learned"]), "recall ceiling", float(eligible.mean()), flush=True)
    result = summarize(stream, selected, methods, reach)
    result["long_refreshes"] = counts
    return result, methods, reach


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/cache-ranker-comparison")
    parser.add_argument("--report", type=Path, default=REPORT / "cache-ranker-comparison")
    parser.add_argument("--tuning-only", action="store_true")
    args = parser.parse_args()
    if args.report.exists() or args.output.exists():
        parser.error("Choose unused output directories")
    torch.set_num_threads(2)
    started = time.monotonic()
    models = frozen_rankers()
    stream, policies, data, proof = load_development(args.inputs, include_grid=True)
    lookup = Lookup.from_train(data)
    times = stream["timestamp"]
    splits = {"ct_tuning": (times >= TUNE_START) & (times < PV_START)}
    if not args.tuning_only:
        splits["policy_valid"] = times >= PV_START
    result = {"replay_sha256": proof["replay_sha256"], "lists_sha256": proof["top100_cache_sha256"],
              "model_sha256": {k: checksum(REPORT / f"{k}-ranker/model.json") for k in models},
              "policies": list(SCHEDULES), "seed": 42, "user_bootstrap_repeats": 2000, "splits": {}}
    args.output.mkdir(parents=True)
    for name, mask in splits.items():
        print(f"Evaluating {name}", flush=True)
        block, methods, reach = evaluate(stream, policies, lookup, models, mask)
        if name == "ct_tuning":
            for k, tag in [("cache", "events_10"), ("history", "history")]:
                expected = read(REPORT / f"{k}-ranker/training.json")["tune"]
                for method, quality_row in expected.items():
                    if block["quality"][f"{tag}/{method}"] != quality_row:
                        raise ValueError("Replayed CT quality differs from the training record")
        take = mask[stream["target_request"]]
        path = args.output / f"{name}.npz"
        np.savez_compressed(path, users=stream["users"][stream["target_request"][take]],
                            event_ids=stream["target_event_ids"][take], **methods,
                            **{f"reachable/{k}": v for k, v in reach.items()})
        block["ranks_sha256"] = checksum(path)
        result["splits"][name] = block
    result.update(seconds=time.monotonic() - started, **memory("cpu"))
    write(args.report / "results.json", result)


if __name__ == "__main__":
    main()
