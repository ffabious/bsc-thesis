#!/usr/bin/env python3
"""Fit and replay age-only and list-aware refresh thresholds strictly within CT."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from blend_sasrec import checksum
from cache_informed_controller import (CONFIG, EXTRA, FEATURES, CacheFeatures, activity_prefix, boundaries,
                                       history_rankings, substream, threshold_candidates)
from cache_ranker import REPORT, Lookup, load_development, read
from list_cache import list_ranks
from mlp_refresh_controller import fit_mlp
from refresh_controller import HistoryFeatures, predict_matrix, rollout, training_examples
from replay_sasrec import quality
from replay_sasrec_policies import schedule
from run_sasrec import ROOT, memory, write


def policy_grid(stream, policies, lists):
    """Stream-local initialization, including a new cache at day ten for the history model."""
    refs, flags, ranks = [], [], []
    for p in policies:
        r, f = schedule(stream, p, int(stream["users"].max()) + 1)
        refs.append(r)
        flags.append(f)
        ranks.append(list_ranks(lists, r[stream["target_request"]][None], stream["targets"])[0])
    return np.stack(refs), np.stack(flags), np.stack(ranks)


def controller_fit(ranker, fit, early, folder):
    fit_examples, x = fit
    validation, vx = early
    results = {}
    for kind, width in [("age", len(FEATURES)), ("informed", len(FEATURES) + len(EXTRA))]:
        sample, valid = x[:, :width], vx[:, :width]
        labels, weights = fit_examples["gain"], fit_examples["weights"]
        started = time.monotonic()
        if ranker == "ce1k" and kind == "age":
            model = read(REPORT / "policy-transfer/ce1k-model.json")
            training = {"source": "frozen CE1k immediate MLP from policy-transfer"}
        else:
            co = dict(CONFIG, feature_names=(FEATURES + EXTRA)[:width])
            model, training = fit_mlp(sample, labels, weights, valid, validation["gain"], validation["weights"], co)
        predictions = predict_matrix(model, valid)
        mse = float(np.average((predictions - validation["gain"])**2, weights=validation["weights"]))
        if kind == "age" and ranker == "ce1k":
            expected = read(REPORT / "content-controller-probe/validation-gate.json")["reference_mse"]
            np.testing.assert_allclose(mse, expected, rtol=0, atol=1e-10)
        candidates = threshold_candidates(model, sample, weights)
        if ranker == "ce1k" and kind == "age":
            old = read(REPORT / "policy-transfer/ce1k-selection.json")
            for row in old["candidates"]:
                new = next(v for v in candidates if v["quantile"] == row["fit_quantile"])
                np.testing.assert_allclose(row["threshold"], new["threshold"], rtol=1e-6, atol=1e-10)
        write(folder / f"{kind}.json", model)
        results[kind] = {"model_sha256": checksum(folder / f"{kind}.json"), "parameters": model["parameters"],
                         "validation_mse": mse, "thresholds": candidates, "training": training,
                         "fit_and_selection_seconds": time.monotonic() - started}
        print(f"{kind}: {len(candidates)} candidates, early MSE {mse:.8f}", flush=True)
    return results


def prepare(ranker, raw, policies, data, lookup, proof, output, folder):
    started = time.monotonic()
    start, fit_end, tune_start, finish = boundaries(ranker)
    stream, sl, take = substream(raw, start, finish)
    if ranker == "ce1k":
        lists = raw["lists"][sl].astype(np.int32)
        refs, refresh, ranks = raw["grid_refs"][:, sl], raw["grid_refresh"][:, sl], raw["grid_ranks"][:, take]
        if sl.start != 0:
            raise ValueError("CE1k needs its original CT cache initialization")
    else:
        lists = history_rankings(stream["queries"], lookup)
        refs, refresh, ranks = policy_grid(stream, policies, lists)
        selected = stream["timestamp"][stream["target_request"]] >= start
        previous = read(REPORT / "history-ranker/training.json")["tune"]["learned"]
        if quality(ranks[0, selected]) != previous:
            raise ValueError("History model reference changed")
    if (not np.array_equal(refs[0], np.arange(len(lists))) or np.any(stream["users"][refs] != stream["users"])
            or np.any(refs > np.arange(len(lists))) or np.any(refs < 0)):
        raise ValueError("Invalid cached list references")
    prefix = activity_prefix(raw, data, start)
    informed = CacheFeatures(stream, *prefix, lookup, lists)
    age = HistoryFeatures(stream, *prefix)
    target_times = stream["timestamp"][stream["target_request"]]
    fit_mask = stream["timestamp"] < fit_end
    early_mask = (stream["timestamp"] >= fit_end) & (stream["timestamp"] < tune_start)
    tuning = stream["timestamp"] >= tune_start
    tune_targets = target_times >= tune_start
    fit_data = training_examples(stream, ranks, refs, fit_mask)
    early_data = training_examples(stream, ranks, refs, early_mask)
    for part, cutoff in [(fit_data, fit_end), (early_data, tune_start)]:
        if np.any(stream["timestamp"][part["requests"]] >= cutoff):
            raise ValueError("Labels crossed training boundary")
    del ranks
    x = informed.matrix(fit_data["requests"], fit_data["previous"])
    val = informed.matrix(early_data["requests"], early_data["previous"])
    sample = np.random.default_rng(42).choice(len(x), 512, replace=False)
    direct = np.stack([informed.row(fit_data["requests"][i], fit_data["previous"][i]) for i in sample])
    np.testing.assert_allclose(x[sample], direct, rtol=0, atol=1e-12)
    folder.mkdir(parents=True)
    output.mkdir(parents=True)
    print(f"{ranker}: {len(x)} fit contexts, {len(val)} early contexts.", flush=True)
    results = controller_fit(ranker, (fit_data, x), (early_data, val), folder)
    info = {"ranker": ranker, "boundaries": [start, fit_end, tune_start, finish],
            "requests": len(lists), "fit_contexts": len(x), "early_contexts": len(val),
            "fit_requests": int(fit_mask.sum()), "early_requests": int(early_mask.sum()),
            "tune_requests": int(tuning.sum()), "tune_targets": int(tune_targets.sum()),
            "fit_nonzero": float(np.average(fit_data["gain"] != 0, weights=fit_data["weights"])),
            "checks": {"row_matrix": len(sample), "max_delta": float(np.max(np.abs(x[sample] - direct)))},
            "source_replay_sha256": proof["replay_sha256"], "controllers": results,
            "fit_only_ct": True, "before_timing_or_pv_selection": True}
    del x, val, fit_data, early_data
    write(output / "fit.json", info)
    np.save(output / "lists.npy", lists)
    names, all_refs, flags, predictions = [], [], [], []
    for kind in ("age", "informed"):
        model = read(folder / f"{kind}.json")
        for choice in results[kind]["thresholds"]:
            name = kind + "/" + choice["name"]
            chosen, updates, _ = rollout(stream, informed if kind == "informed" else age,
                                         model, choice["threshold"])
            if np.any(stream["users"][chosen] != stream["users"]) or np.any(chosen > np.arange(len(chosen))):
                raise ValueError("Controller used an invalid cached list")
            r = list_ranks(lists, chosen[stream["target_request"]][None], stream["targets"])[0]
            print(name, int(updates[tuning].sum()), quality(r[tune_targets]), flush=True)
            names.append(name)
            all_refs.append(chosen)
            flags.append(updates)
            predictions.append(r)
    target = output / "ct.npz"
    np.savez_compressed(target, names=np.array(names), refs=np.array(all_refs), refresh=np.array(flags),
                        ranks=np.array(predictions), simple_refs=refs, simple_refresh=refresh)
    info.update(workload_sha256=checksum(target), lists_sha256=checksum(output / "lists.npy"),
                elapsed_seconds=time.monotonic() - started, **memory("cpu"))
    write(folder / "training.json", info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--ranker", choices=["ce1k", "history"], required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/cache-informed")
    parser.add_argument("--report", type=Path, default=REPORT / "cache-informed")
    args = parser.parse_args()
    output, report = args.output / args.ranker, args.report / args.ranker
    if output.exists() or report.exists():
        parser.error("Choose unused output directories")
    torch.set_num_threads(2)
    raw, policies, data, proof = load_development(args.inputs, include_grid=args.ranker == "ce1k")
    lookup = Lookup.from_train(data)
    prepare(args.ranker, raw, policies, data, lookup, proof, output, report)


if __name__ == "__main__":
    main()
