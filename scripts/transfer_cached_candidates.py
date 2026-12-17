#!/usr/bin/env python3
"""Transfer the frozen pilot candidate and fusion rules to the CE1k catalog on PV."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from blend_sasrec import checksum, normalize_scores, score_ranks
from cache_ranker import PV_START, REPORT, Lookup, load_development, read
from cached_candidates import CatalogStats, encode_lists, ranks_from_list
from compare_sasrec import paired_intervals
from distill_sasrec import load_student
from evaluate_cached_candidates import METHODS, SEED, rerank, subset_ids, time_paths, validate_subset
from list_cache import canonical_topk
from replay_sasrec import encode_queries, quality
from run_sasrec import ROOT, memory, state_digest, write

SHORT = ROOT / "data/runs/sasrec-1k-recent-2-full-ce/train-mps"


@torch.inference_mode()
def full_ranks(models, vectors, recent, mapping, target_request, targets, alpha, size=128):
    """Score only unique PV requests containing a target, never inserting the target into a subset."""
    items = torch.arange(2, models["long"].item.num_embeddings)
    requests, inverse = np.unique(target_request, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    offsets = np.searchsorted(inverse[order], np.arange(len(requests)+1))
    output = np.empty(len(targets), dtype=np.int32)
    for begin in range(0, len(requests), size):
        end = min(begin+size, len(requests))
        req = requests[begin:end]
        q1 = torch.from_numpy(vectors[mapping[req]])
        q2 = torch.from_numpy(recent[req])
        left = normalize_scores(q1 @ models["long"].item.weight[2:].T)
        right = normalize_scores(q2 @ models["recent"].item.weight[2:].T)
        scores = left.mul_(1-alpha).add_(right * alpha)
        ix = order[offsets[begin]:offsets[end]]
        for k in range(0, len(ix), size):
            j = ix[k:k+size]
            y = torch.as_tensor(targets[j], dtype=torch.long)
            output[j] = score_ranks(scores[torch.from_numpy(inverse[j]-begin)], items, y).numpy()
        if begin % (size * 128) == 0:
            print(f"Full-catalog reference {end}/{len(requests)}", flush=True)
    return output


@torch.inference_mode()
def verify_full(models, stats, long, recent, alpha):
    """Compare native z scores with the cheaper full-catalog moment implementation."""
    diffs = {"top10_order": 0, "top100_order": 0, "top100_membership": 0, "requests": len(long)}
    for start in range(0, len(long), 32):
        sl = slice(start, start+32)
        a = torch.from_numpy(long[sl])
        b = torch.from_numpy(recent[sl])
        x, y = models["long"].item.weight[2:].T, models["recent"].item.weight[2:].T
        native = canonical_topk((1-alpha)*normalize_scores(a @ x) + alpha*normalize_scores(b @ y))
        scaled_l = (1-alpha)/torch.from_numpy(stats["long"].scale(long[sl])[1])
        scaled_r = alpha/torch.from_numpy(stats["recent"].scale(recent[sl])[1])
        approx = canonical_topk((scaled_l*a) @ x + (scaled_r*b) @ y)
        diffs["top10_order"] += int(np.any(native[:, :10] != approx[:, :10], axis=1).sum())
        diffs["top100_order"] += int(np.any(native != approx, axis=1).sum())
        diffs["top100_membership"] += int(np.any(np.sort(native) != np.sort(approx), axis=1).sum())
    return diffs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--short", type=Path, default=SHORT)
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/cached-candidates-1k")
    parser.add_argument("--report", type=Path, default=REPORT / "cached-candidates-1k")
    args = parser.parse_args()
    if args.report.exists() or args.output.exists():
        parser.error("Choose unused output directories")
    torch.set_num_threads(4)
    start = time.monotonic()
    stream, _, data, proof = load_development(args.inputs)
    trained = read(args.short / "training.json")
    config = read(ROOT / "configs/experiments/sasrec-1k-recent-2-full-ce.json")
    if (trained.get("config") != config or trained["data_manifest_sha256"] != proof["data_manifest_sha256"]
            or config["context_keep"] != 2 or config["objective"] != "full_ce"
            or trained["best_epoch"] != max(trained["epochs"], key=lambda r: r["validation"]["ndcg@10"])["epoch"]):
        raise ValueError("Expected a complete validation-selected short CE1k run")
    old = args.inputs / proof["config"]["checkpoint"]
    if checksum(old) != proof["checkpoint_sha256"]:
        raise ValueError("CE1k reference changed")
    models = {"long": load_student(old.parent, "cpu")[0], "recent": load_student(args.short, "cpu")[0]}
    if any(m.item.num_embeddings != 244196 for m in models.values()):
        raise ValueError("Unexpected item vocabulary")
    states = {k: state_digest(m) for k, m in models.items()}
    stats = {k: CatalogStats(m.item.weight.numpy()) for k, m in models.items()}
    neighbors = Lookup.from_train(data).ids
    alpha = .6
    refs, refresh = stream["refs"], stream["refresh"]
    pv = stream["timestamp"] >= PV_START
    if not np.array_equal(pv, stream["split_idx"] == 2):
        raise ValueError("PV boundaries changed")
    target_mask = pv[stream["target_request"]]
    request = stream["target_request"][target_mask]
    users, targets = stream["users"][request], stream["targets"][target_mask]
    anchors = np.flatnonzero(refresh & pv)
    slot = np.full(len(pv), -1, dtype=np.int32)
    slot[anchors] = np.arange(len(anchors))
    mapping = slot[refs]
    if np.any(mapping[pv] < 0):
        raise ValueError("A cache crossed the PV boundary")
    vectors, lists = encode_lists(models["long"], stream["queries"][anchors], 128)
    old_lists = stream["lists"][anchors] + 2
    checks = {"long_order_changes": int((lists != old_lists).any(1).sum()),
              "long_set_changes": int((np.sort(old_lists) != np.sort(lists)).any(1).sum())}
    recent = np.zeros((len(pv), models["recent"].item.embedding_dim), dtype=np.float32)
    recent[pv] = encode_queries(models["recent"], stream["queries"][pv, -2:], "cpu", 512)[0].numpy()
    ranks = {"cached": ranks_from_list(lists, mapping[request], targets)}
    prior = stream["cached_ranks"][target_mask]
    checks["long_metric_changes"] = {
        "top10": int((np.minimum(prior, 11) != np.minimum(ranks["cached"], 11)).sum()),
        "top100": int(((prior <= 100) != (ranks["cached"] <= 100)).sum())}
    ranks["full_mixture"] = full_ranks(models, vectors, recent, mapping, request, targets, alpha)
    requested, target_row = np.unique(request, return_inverse=True)
    sample = np.random.default_rng(SEED).choice(np.flatnonzero(pv), 256, replace=False)
    checks["full_moments"] = verify_full(models, stats, vectors[mapping[sample]], recent[sample], alpha)
    access = {}
    for method in METHODS:
        returned = np.empty((len(requested), 100), dtype=np.int32)
        by_request = np.empty((len(requested), {"rerank": 100, "recent_ids": 102, "transitions": 118}[method]), dtype=np.int32)
        for begin in range(0, len(requested), 512):
            sl = slice(begin, begin + 512)
            q = requested[sl]
            ids = subset_ids(lists[mapping[q]], stream["queries"][q], neighbors, method)
            returned[sl] = rerank(stats, vectors[mapping[q]], recent[q], ids, alpha)
            by_request[sl] = ids
        access[method] = float((by_request[target_row] == targets[:, None]).any(axis=1).mean())
        ranks[method] = ranks_from_list(returned, target_row, targets)
        subset = subset_ids(lists[mapping[sample]], stream["queries"][sample], neighbors, method)
        checks[method] = validate_subset(models, stats, vectors[mapping[sample]], recent[sample], subset, alpha)
    if not np.array_equal(ranks["cached"] <= 100, ranks["rerank"] <= 100):
        raise ValueError("Reranking changed candidate membership")
    path = ROOT / "data/runs/cache-ranker-comparison/policy_valid.npz"
    recorded = read(REPORT / "cache-ranker-comparison/results.json")["splits"]["policy_valid"]
    if checksum(path) != recorded["ranks_sha256"]:
        raise ValueError("Fixed reference changed")
    with np.load(path) as r:
        np.testing.assert_array_equal(r["event_ids"], stream["target_event_ids"][target_mask])
        ranks.update(fresh_long=r["always/cached"], H10=r["events_10/learned"], H11=r["history/learned"],
                     H12=r["fill_events_10/learned"])
    metrics = {k: quality(r) for k, r in ranks.items()}
    effects = {k: paired_intervals(ranks["transitions"], r, users, 42)
               for k, r in ranks.items() if k != "transitions"}
    timings = time_paths(models, stats, stream, refs, refresh, mapping, vectors, lists, neighbors, alpha, 2,
                         with_moments=True)
    if any(state_digest(m) != states[k] for k, m in models.items()):
        raise ValueError("Frozen weights changed")
    args.output.mkdir(parents=True)
    target = args.output / "ranks.npz"
    np.savez_compressed(target, users=users, event_ids=stream["target_event_ids"][target_mask], **ranks)
    write(args.report / "training.json", trained)
    result = {"split": "policy_valid", "requests": int(pv.sum()), "targets": len(targets),
              "positive_users": len(np.unique(users)), "policy": "events_10", "refreshes": len(anchors),
              "recent_weight": alpha, "neighbors": neighbors.shape[1], "checks": checks, "quality": metrics,
              "transitions_minus": effects, "candidate_coverage": access, "timing": timings,
              "source_sha256": {"long": proof["checkpoint_sha256"], "recent": trained["checkpoint_sha256"],
                                "replay": proof["replay_sha256"]},
              "ranks_sha256": checksum(target), "seconds": time.monotonic()-start, **memory("cpu")}
    write(args.report / "results.json", result)
    print(metrics, timings["mean_ms"], flush=True)


if __name__ == "__main__":
    main()
