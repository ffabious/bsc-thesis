#!/usr/bin/env python3
"""Measure how a fresh recent branch changes the loss from a lagged long branch."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from blend_sasrec import checksum, select_alpha
from distill_sasrec import load_student
from replay_encoder_pairs import paired_effect, terms
from replay_hybrid_sasrec import mixed_ranks, naive_ranks, pair_keys
from replay_sasrec import encode_queries, quality, settings
from run_sasrec import ROOT, state_digest, write

REPORTS = ROOT / "reports/experiments"
PILOT = REPORTS / "sasrec-256-hybrid-ce"


def read(path):
    return json.loads(path.read_text())


def fresh_weight(selection):
    # The original pilot selected a different weight for each schedule. Only
    # the fresh schedule defines the model for this fixed-lag ablation.
    row, = (r for r in selection["policies"] if r["name"] == "always")
    if (selection["selected_on"] != "controller_train"
            or row["alpha"] != select_alpha(row["curve"]) or not 0 < row["alpha"] < 1):
        raise ValueError("Expected the frozen fresh mixture selected on controller_train")
    return row["alpha"]


def validation_rows(source, splits):
    if splits != ["controller_train", "policy_valid"]:
        raise ValueError("Only the development replay is allowed")
    take = source["split_idx"] == 2
    refs = source["refs"][:, take]
    users, timestamps = source["users"][take], source["timestamp"][take]
    if (not take.any() or not np.array_equal(source["source_row"][take], np.arange(take.sum()))
            or np.any(refs < 0) or not np.all(source["query_users"][refs] == users)
            or not np.all(source["query_last_timestamp"][refs]
                          < timestamps - source["lag_seconds"][:, take])):
        raise ValueError("Incomplete, noncausal or cross-user snapshot selection")
    return refs, users, source["targets"][take].astype(np.int64), source["ranks"][:, take]


@torch.inference_mode()
def score(models, queries, refs, targets, alpha, device, batch_size, epsilon):
    # Re-encode only distinct validation inputs. The short branch sees the
    # fresh prefix for every lag, including lags longer than its context.
    long_ids, long_rows = np.unique(refs, return_inverse=True)
    recent_ids, recent_rows = np.unique(refs[0], return_inverse=True)
    vectors = {
        "long": encode_queries(models["long"], queries[long_ids], device, batch_size)[0],
        "recent": encode_queries(models["recent"], queries[recent_ids, -2:], device, batch_size)[0],
    }
    width = models["long"].item.num_embeddings
    keys, inverse = pair_keys(long_rows.reshape(refs.shape), recent_rows, targets, len(long_ids), width)
    grid, _ = mixed_ranks(models, vectors, keys, len(long_ids), [alpha], device, batch_size, epsilon)
    return grid[0, inverse.reshape(refs.shape)], {
        "long_snapshots": len(long_ids), "recent_snapshots": len(recent_ids), "scored_pairs": len(keys)
    }


def pilot_ranks(inputs, cfg, event_ids):
    """Align the two published PV baselines by original event ID, not array offsets."""
    events_path = inputs / cfg["reference_replay"] / "replay.npz"
    ranks_path = "data/runs/sasrec-256-hybrid-ce/ranks.npz"
    digest = read(PILOT / "verification.json")["local_rank_artifacts_sha256"][ranks_path]
    if checksum(events_path) != cfg["reference_ranks_sha256"] or checksum(inputs / ranks_path) != digest:
        raise ValueError("Original pilot events or ranks changed")
    with np.load(events_path) as source:
        pv = source["split_idx"][source["target_request"]] == 2
        if not np.array_equal(source["target_event_ids"][pv], event_ids):
            raise ValueError("Pilot targets do not match validation replay")
    with np.load(inputs / ranks_path) as ranks:
        return ranks["hybrid"][0, pv], ranks["recent"][pv], digest


def effects(long, hybrid, recent, users, conditions, seed):
    rows = [dict(condition, long=quality(l), hybrid=quality(h))
            for condition, l, h in zip(conditions, long, hybrid, strict=True)]
    long_terms = terms(long)
    recent_terms = terms(recent)
    for name, values in terms(hybrid).items():
        long_loss = long_terms[name][[0]] - long_terms[name]
        hybrid_loss = values[[0]] - values
        for key, delta in (("long_loss", long_loss), ("hybrid_loss", hybrid_loss),
                           ("loss_reduction", long_loss - hybrid_loss),
                           ("hybrid_minus_recent", values - recent_terms[name])):
            for row, stat in zip(rows, paired_effect(delta, users, seed), strict=True):
                row.setdefault(key, {})[name] = stat
    return rows


def same_contributions(actual, expected):
    # At both cutoffs, verify each target rather than just aggregate metrics.
    return (np.array_equal(np.minimum(actual, 11), np.minimum(expected, 11))
            and np.array_equal(actual <= 100, expected <= 100))


def one_day_breakdown(long, hybrid, recent, histories, targets, conditions):
    """Track cutoff crossings and decompose the paired loss by fresh history."""
    day, = (i for i, c in enumerate(conditions) if c["unit"] == "seconds" and c["lag"] == 86400)
    if not (long.shape == hybrid.shape == (len(conditions), len(targets))
            and recent.shape == targets.shape and histories.shape[0] == len(targets)):
        raise ValueError("The breakdown requires aligned targets and model predictions")
    bands = np.searchsorted([10, 100], np.stack([recent, hybrid[day]]))
    transitions = np.bincount(3 * bands[0] + bands[1], minlength=9).reshape(3, 3)
    last = histories[:, -1] == targets
    seen = (histories == targets[:, None]).any(axis=1)
    long_ndcg = terms(long[[0, day]])["ndcg@10"]
    mix_ndcg = terms(hybrid[[0, day]])["ndcg@10"]
    reduction = (long_ndcg[0] - long_ndcg[1]) - (mix_ndcg[0] - mix_ndcg[1])
    strata = {}
    for label, group in (("last", last), ("other_in_window", seen & ~last), ("outside_window", ~seen)):
        strata[label] = {"targets": int(group.sum()),
                         "contribution_to_loss_reduction": float(reduction[group].sum() / len(targets))}
    return {"bands": ["1-10", "11-100", ">100"], "recent_rows_by_mixture_columns": transitions.tolist(),
            "ndcg_by_fresh_history": strata}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT, help="Checkout with the original local data/runs")
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/hybrid-staleness")
    parser.add_argument("--report", type=Path, default=REPORTS / "hybrid-staleness/results.json")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        parser.error("Choose unused output and report paths")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS unavailable")

    selection_path = PILOT / "selection.json"
    selection, pilot = read(selection_path), read(PILOT / "results.json")
    lag_config = read(ROOT / "configs/experiments/paired-staleness-replay.json")
    lag = read(REPORTS / "sasrec-256-replay/results.json")
    raw = args.inputs / lag_config["reference_replay"] / "replay.npz"
    if (checksum(raw) != lag_config["reference_arrays_sha256"]
            or checksum(selection_path) != pilot["selection_sha256"]
            or settings(lag_config) != lag["conditions"] or lag_config["splits"] != lag["config"]["splits"]
            or selection["sources"] != pilot["sources"]
            or lag["checkpoint_sha256"] != selection["sources"]["long"]["checkpoint_sha256"]):
        raise ValueError("The fixed-lag replay or the CT selection has changed")
    alpha = fresh_weight(selection)
    cfg = selection["config"]
    torch.set_num_threads(cfg["threads"])
    with np.load(raw) as source:
        refs, users, targets, long = validation_rows(source, lag_config["splits"])
        queries = source["queries"]
        event_ids = source["event_ids"][source["split_idx"] == 2]
    expected, recent, pilot_hash = pilot_ranks(args.inputs, cfg, event_ids)
    models, configs = {}, {}
    for role, src in selection["sources"].items():
        folder = args.inputs / src["run"] / "train-mps"
        if (checksum(folder / "best.pt") != src["checkpoint_sha256"]
                or src["data_manifest_sha256"] != lag["data_manifest_sha256"]):
            raise ValueError(f"Different {role} checkpoint or vocabulary")
        model, config = load_student(folder, args.device)
        if (config.get("context_keep", config["length"]) != {"long": 50, "recent": 2}[role]
                or model.item.num_embeddings - 2 != src["items"]
                or state_digest(model) != pilot["frozen_state_sha256"][role]):
            raise ValueError(f"Different {role} model")
        models[role], configs[role] = model, config

    hybrid, counts = score(models, queries, refs, targets, alpha, args.device, cfg["batch_size"], cfg["epsilon"])
    if any(state_digest(model) != pilot["frozen_state_sha256"][role] for role, model in models.items()):
        raise ValueError("Frozen weights changed")
    if (selection["policies"][0]["name"] != "always" or not same_contributions(hybrid[0], expected)
            or quality(hybrid[0]) != pilot["results"]["policy_valid"]["policies"][0]["hybrid_metrics"]
            or quality(recent) != pilot["results"]["policy_valid"]["recent_metrics"]
            or any(quality(row) != ref["metrics"] for row, ref in
                   zip(long, lag["results"]["policy_valid"]["conditions"], strict=True))):
        raise ValueError("Pilot endpoints differ")
    # Independent reference: no deduplication, padded recent inputs, CPU FP32.
    rng = np.random.default_rng(cfg["seed"])
    j, k = np.unravel_index(rng.choice(hybrid.size, 256, replace=False), hybrid.shape)
    cpu = {role: model.cpu() for role, model in models.items()}
    oracle = naive_ranks(cpu, configs, queries, refs[j, k], refs[0, k], targets[k],
                         np.full(len(k), alpha), "cpu", cfg["epsilon"])
    if not same_contributions(hybrid[j, k], oracle):
        raise ValueError("CPU mixture contributions differ")
    rows = effects(long, hybrid, recent, users, lag["conditions"], cfg["seed"])
    args.output.mkdir(parents=True)
    ranks_path = args.output / "ranks.npz"
    np.savez_compressed(ranks_path, long=long, hybrid=hybrid, users=users, event_ids=event_ids)
    report = {
        "split": "policy_valid", "targets": len(targets), "users": len(np.unique(users)),
        "catalog_items": selection["sources"]["long"]["items"], "alpha": alpha,
        "alpha_source": "controller_train, always", "sources": selection["sources"],
        "raw_sha256": lag_config["reference_arrays_sha256"], "selection_sha256": pilot["selection_sha256"],
        "pilot_ranks_sha256": pilot_hash, "ranks_sha256": checksum(ranks_path), "recent": quality(recent),
        "device": args.device, "torch": torch.__version__, "numpy": np.__version__, **counts,
        "fresh_contributions_matched": len(targets), "cpu_oracle_contributions_matched": len(k),
        "cpu_oracle_exact_ranks": int((oracle == hybrid[j, k]).sum()),
        "cpu_oracle_max_rank_difference": int(np.abs(oracle - hybrid[j, k]).max()),
        "bootstrap": {"unit": "user", "weighting": "event", "seed": cfg["seed"],
                      "draws": 2000, "interval": "pointwise 95% percentile"},
        "conditions": rows,
        "one_day": one_day_breakdown(long, hybrid, recent, queries[refs[0]], targets, lag["conditions"]),
    }
    write(args.report, report)
    print(f"Verified {len(rows)} conditions on {len(targets)} paired targets. Report saved to {args.report}")


if __name__ == "__main__":
    main()
