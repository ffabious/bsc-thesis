#!/usr/bin/env python3
"""Check H17 against more bootstrap draws and four paired retrainings on development data."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blend_sasrec import checksum
from cache_informed_controller import CacheFeatures, activity_prefix, history_rankings, substream
from cache_ranker import Lookup, PV_END, PV_START, REPORT, load_development, read
from run_matched_refresh_blocks import ct, scores
from run_sasrec import ROOT, write

SEEDS = (7, 17, 73, 137)
SYSTEMS = ("ce1k", "history")
GROUPS = ("context", "all")
H17 = REPORT / "matched-refresh-blocks"
METRICS = ("ndcg@10", "recall@100")


def contributions(ranks, metric):
    if metric == "recall@100":
        return (ranks <= 100).astype(float)
    discounts = np.r_[0., 1 / np.log2(np.arange(2, 12)), 0.]
    return discounts[np.minimum(ranks, 11)]


def intervals(users, differences, repeats=100_000):
    """Resample users in small chunks. The first 2000 draws reproduce the original test."""
    ids, index = np.unique(users, return_inverse=True)
    counts = np.bincount(index)
    delta = np.stack([np.bincount(index, weights=d) for d in differences], axis=1)
    rng = np.random.default_rng(42)
    samples = np.empty((repeats, len(differences)))
    for i in range(0, repeats, 500):
        block = samples[i:i+500]
        draw = rng.integers(0, len(ids), (len(block), len(ids)))
        block[:] = delta[draw].sum(axis=1) / counts[draw].sum(axis=1)[:, None]
    return samples


def verify_results(system, ranks, meta):
    if checksum(H17 / system / "selection.json") != meta["selection_sha256"]:
        raise ValueError("Archived threshold selection changed")
    for kind in ("complete", "all"):
        take = ranks["included"] if kind == "complete" else np.ones(meta["targets"], dtype=bool)
        users = ranks["users"][take]
        diffs, expected = [], []
        for name, row in meta["results"].items():
            values = ranks[name][take]
            for metric in METRICS:
                x = contributions(values, metric)
                np.testing.assert_allclose(x.mean(), row[kind][metric], rtol=0, atol=1e-14)
                if name in meta["full_minus"][kind]:
                    diffs.append(contributions(ranks["all"][take], metric) - x)
                    expected.append(meta["full_minus"][kind][name][metric])
        draws = intervals(users, diffs, repeats=2000)
        for i, row in enumerate(expected):
            p = (1-row["level"])/2
            np.testing.assert_allclose(np.quantile(draws[:, i], [p, 1-p]), row["interval"], rtol=0, atol=1e-14)
            np.testing.assert_allclose(diffs[i].mean(), row["difference"], rtol=0, atol=1e-14)


def summarize(system, raw, data, lookup, temp):
    meta = read(H17 / system / "policy-valid.json")
    path = ROOT / f"data/runs/matched-refresh-blocks/{system}/ranks.npz"
    if checksum(path) != meta["ranks_sha256"]:
        raise ValueError("Original ranks changed")
    with np.load(path) as arrays:
        reference = dict(arrays)
    verify_results(system, reference, meta)
    stream, subset, _ = substream(raw, PV_START, PV_END)
    lists = raw["lists"][subset] if system == "ce1k" else history_rankings(stream["queries"], lookup)
    features = CacheFeatures(stream, *activity_prefix(raw, data, PV_START), lookup, lists)
    users = stream["users"][stream["target_request"]]
    np.testing.assert_array_equal(reference["users"], users)
    take = reference["included"]
    runs = []
    differences = []
    for seed in (42, *SEEDS):
        folder = H17 / system if seed == 42 else temp / system / str(seed)
        spec = read(folder / "selection.json")
        choice = spec["chosen"]
        if spec["seed"] != seed:
            raise ValueError("Mismatched training seed")
        variants = {group: spec["variants"][group] for group in GROUPS}
        result, ranked, allowed = scores(system, stream, lists, features, variants, folder, choice)
        np.testing.assert_array_equal(allowed[stream["target_request"]], take)
        selected = {}
        for group in GROUPS:
            row = result["results"][group]
            if row["matched_refreshes"] != meta["results"][group]["matched_refreshes"]:
                raise ValueError("Unmatched update count")
            if seed == 42:
                np.testing.assert_array_equal(ranked[group], reference[group])
            selected[group] = {**choice[group], "model_sha256": variants[group]["model_sha256"],
                               "quality": row["complete"], "matched_refreshes": row["matched_refreshes"]}
        deltas = {key: contributions(ranked["all"][take], key) - contributions(ranked["context"][take], key)
                  for key in METRICS}
        runs.append({"seed": seed, **selected, "difference": {k: float(v.mean()) for k, v in deltas.items()}})
        differences.append(deltas)
    summary = {}
    for key, level in zip(METRICS, (.975, .95)):
        pooled = np.mean([d[key] for d in differences], axis=0)
        estimates = intervals(users[take], [differences[0][key], pooled])
        p = (1-level)/2
        np.testing.assert_allclose(np.quantile(estimates[:2000, 0], [p, 1-p]),
                                   meta["full_minus"]["complete"]["context"][key]["interval"], atol=1e-14, rtol=0)
        summary[key] = {"level": level, "seed_42_interval": np.quantile(estimates[:, 0], [p, 1-p]).tolist(),
                        "mean_delta": float(pooled.mean()),
                        "mean_delta_interval": np.quantile(estimates[:, 1], [p, 1-p]).tolist()}
    return {"runs": runs, "users_with_target": len(np.unique(users[take])), "targets": int(take.sum()),
            "verified_original_intervals": 16, "draws": 100000, "bootstrap_seed": 42, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--temp", type=Path, default=ROOT / "data/runs/matched-refresh-seeds")
    parser.add_argument("--report", type=Path, default=H17 / "stability.json")
    args = parser.parse_args()
    if args.temp.exists() or args.report.exists():
        parser.error("Choose unused outputs")
    torch.set_num_threads(2)
    raw, _, data, _ = load_development(args.inputs, include_grid=True)
    lookup = Lookup.from_train(data)
    for system in SYSTEMS:
        for seed in SEEDS:
            ct(system, raw, data, lookup, args.temp / system / str(seed), seed, GROUPS)
            print(system, seed, "CT selection complete", flush=True)
    results = {system: summarize(system, raw, data, lookup, args.temp) for system in SYSTEMS}
    write(args.report, results)


if __name__ == "__main__":
    main()
