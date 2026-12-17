#!/usr/bin/env python3
"""Train masked controllers and compare their timing of updates under identical block quotas."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from blend_sasrec import checksum
from cache_informed_controller import (CONFIG, EXTRA, FEATURES, CacheFeatures, activity_prefix, boundaries,
                                       history_rankings, substream, threshold_candidates)
from cache_ranker import PV_END, PV_START, REPORT, Lookup, load_development, read
from evaluate_cache_informed import Paired, RESULTS, TEMP
from matched_refresh_blocks import GROUPS, SLOTS, allocate, cached_score, complete_blocks, keep_columns, quota_check, ranks_for
from mlp_refresh_controller import fit_mlp
from refresh_controller import training_examples
from replay_encoder_pairs import terms
from replay_sasrec import quality
from run_sasrec import ROOT, memory, write


def fit_variants(system, stream, lists, previous, lookup, folder, data, raw):
    start, fit_end, tune_start, _ = boundaries(system)
    features = CacheFeatures(stream, *activity_prefix(raw, data, start), lookup, lists)
    times = stream["timestamp"]
    fit, early = [], []
    for bounds, destination in (((start, fit_end), fit), ((fit_end, tune_start), early)):
        mask = (times >= bounds[0]) & (times < bounds[1])
        values = training_examples(stream, previous[0], previous[1], mask)
        x = features.matrix(values["requests"], values["previous"])
        destination.extend((x, values["gain"], values["weights"]))
    config = dict(CONFIG, feature_names=FEATURES + EXTRA)
    cases = {}
    for group in GROUPS:
        active = keep_columns(group)
        if group == "all":
            meta = read(RESULTS / system / "training.json")["controllers"]["informed"]
            model = read(RESULTS / system / "informed.json")
            if checksum(RESULTS / system / "informed.json") != meta["model_sha256"]:
                raise ValueError("Full controller changed")
            thresholds = meta["thresholds"]
            train = {"reused_sha256": meta["model_sha256"], "best_validation_mse": meta["validation_mse"]}
        else:
            x, vx = fit[0] * active, early[0] * active
            model, train = fit_mlp(x, fit[1], fit[2], vx, early[1], early[2], config)
            thresholds = threshold_candidates(model, x, fit[2])
            del x, vx
            write(folder / f"{group}.json", model)
        cases[group] = {"thresholds": thresholds, "columns": int(active.sum()),
                        "model_sha256": checksum((RESULTS / system / "informed.json") if group == "all"
                                                 else (folder / f"{group}.json")),
                        "training": train}
        print(system, group, train["best_validation_mse"], flush=True)
    return cases


def row_stats(stream, lists, allowed, refs, updates):
    ranks = ranks_for(stream, lists, refs)
    selected = allowed[stream["target_request"]]
    result = {"complete": quality(ranks[selected]), "all": quality(ranks),
              "matched_refreshes": quota_check(stream["users"], updates, allowed),
              "all_refreshes": int(updates.sum())}
    return result, ranks


def score_key(row):
    return (-row["complete"]["ndcg@10"], -row["complete"]["recall@100"], row["quantile"])


def scores(system, stream, lists, features, variants, folder, fixed=None):
    users = stream["users"]
    selected = complete_blocks(users)
    rows, ranked, winners = {}, {}, {}
    for j, slot in enumerate(SLOTS):
        row, rank = row_stats(stream, lists, selected, *allocate(users, position=j))
        rows[slot] = dict(row, quantile=j+1)
        ranked[slot] = rank
    winners["fixed"] = min(SLOTS, key=lambda k: score_key(rows[k])) if fixed is None else fixed["fixed"]
    for group in GROUPS:
        spec = variants[group]
        path = (RESULTS / system / "informed.json") if group == "all" else (folder / f"{group}.json")
        if checksum(path) != spec["model_sha256"]:
            raise ValueError("Selected weights changed")
        score = cached_score(features, group, read(path))
        grid = spec["thresholds"] if fixed is None else [fixed[group]]
        curve = []
        for candidate in grid:
            decision = allocate(users, score, candidate["threshold"])
            row, ranks = row_stats(stream, lists, selected, *decision)
            curve.append(dict(row, **candidate))
            if fixed is not None:
                ranked[group] = ranks
        best = min(curve, key=score_key)
        winners[group] = {k: best[k] for k in ("name", "threshold", "quantile")}
        rows[group] = best
        if fixed is None:
            variants[group]["tuning"] = curve
        print(system, group, winners[group], rows[group]["complete"], flush=True)
    summary = {"requests": len(users), "targets": len(stream["targets"]),
               "users": len(np.unique(users)), "complete_requests": int(selected.sum()),
               "complete_targets": int(selected[stream["target_request"]].sum()), "results": rows, "chosen": winners}
    return summary, ranked, selected


def ct(system, raw, data, lookup, folder):
    start, _, cutoff, end = boundaries(system)
    stream, _, _ = substream(raw, start, end)
    original = read(RESULTS / system / "training.json")
    root = TEMP / system
    if checksum(root / "ct.npz") != original["workload_sha256"] or checksum(root / "lists.npy") != original["lists_sha256"]:
        raise ValueError("H13 fitting inputs changed")
    lists = np.load(root / "lists.npy", mmap_mode="r")
    with np.load(root / "ct.npz") as saved:
        refs = saved["simple_refs"]
    if system == "ce1k":
        target_ids = raw["timestamp"][raw["target_request"]] < end
        ranks = raw["grid_ranks"][:, target_ids]
    else:
        from list_cache import list_ranks
        ranks = list_ranks(lists, refs[:, stream["target_request"]], stream["targets"])
    variants = fit_variants(system, stream, lists, (ranks, refs), lookup, folder, data, raw)
    del ranks, refs
    tuning, subset, _ = substream(stream, cutoff, end)
    prefix = activity_prefix(raw, data, cutoff)
    features = CacheFeatures(tuning, *prefix, lookup, lists[subset])
    result, _, _ = scores(system, tuning, lists[subset], features, variants, folder)
    result["variants"] = variants
    result.update(source_ct_sha256=original["workload_sha256"], architecture="18-32-32-1", seed=42)
    write(folder / "selection.json", result)


def pv(system, raw, data, lookup, folder, output):
    path = folder / "selection.json"
    frozen = checksum(path)
    selection = read(path)
    stream, subset, _ = substream(raw, PV_START, PV_END)
    lists = raw["lists"][subset] if system == "ce1k" else history_rankings(stream["queries"], lookup)
    features = CacheFeatures(stream, *activity_prefix(raw, data, PV_START), lookup, lists)
    result, ranked, allowed = scores(system, stream, lists, features, selection["variants"], folder,
                                    selection["chosen"])
    if selection["chosen"] != result["chosen"] or checksum(path) != frozen:
        raise ValueError("Refitting on PV is forbidden")
    target_mask = allowed[stream["target_request"]]
    users = stream["users"][stream["target_request"]]
    comparisons = {}
    for name, take in (("complete", target_mask), ("all", np.ones_like(target_mask))):
        bootstrap = Paired(users[take])
        comparisons[name] = {k: bootstrap.difference(terms(ranked["all"][take]), terms(ranked[k][take]),
                                                    .975 if name == "complete" and k == "context" else .95)
                             for k in ("age", "context", "agreement", result["chosen"]["fixed"])}
    output.mkdir(parents=True)
    np.savez_compressed(output / "ranks.npz", users=users, included=target_mask, **ranked)
    result.update(selection_sha256=frozen, full_minus=comparisons,
                  ranks_sha256=checksum(output / "ranks.npz"), **memory("cpu"))
    write(folder / "policy-valid.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["tune", "validate"])
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path, default=REPORT / "matched-refresh-blocks")
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/matched-refresh-blocks")
    args = parser.parse_args()
    if args.phase == "tune" and args.report.exists():
        parser.error("Choose an unused tuning folder")
    if args.phase == "validate" and (args.output.exists() or any(args.report.glob("*/policy-valid.json"))):
        parser.error("Choose unused validation outputs")
    torch.set_num_threads(2)
    raw, _, data, _ = load_development(args.inputs, include_grid=args.phase == "tune")
    lookup = Lookup.from_train(data)
    for system in ("ce1k", "history"):
        start = time.monotonic()
        folder = args.report / system
        if args.phase == "tune":
            ct(system, raw, data, lookup, folder)
        else:
            pv(system, raw, data, lookup, folder, args.output / system)
        print(system, args.phase, "seconds", time.monotonic()-start, flush=True)


if __name__ == "__main__":
    main()
