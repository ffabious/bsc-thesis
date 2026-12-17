#!/usr/bin/env python3
"""H9: condition a small long-branch list on the latest two plays, using fixed CE weights."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from blend_sasrec import checksum, normalize_scores, select_alpha
from cached_candidates import (CatalogStats, before_refresh, candidates, encode_lists, ranks_from_list,
                               top_list, train_successors)
from compare_sasrec import paired_intervals
from distill_sasrec import load_student
from list_cache import canonical_topk
from replay_sasrec import encode_queries, quality
from replay_sasrec_policies import schedule
from run_sasrec import ROOT, memory, state_digest, write

REPORTS = ROOT / "reports/experiments"
PILOT = REPORTS / "sasrec-256-hybrid-ce"
METHODS = ("rerank", "recent_ids", "transitions")
POLICY = "events_10"
SEED = 42


def read(path):
    return json.loads(path.read_text())


def subset_scores(stats, long, recent, ids, alpha):
    return (1 - alpha) * stats["long"].scores(long, ids) + alpha * stats["recent"].scores(recent, ids)


def subset_ids(base, history, neighbors, method):
    if method not in METHODS:
        raise ValueError(f"Unknown candidate rule {method}")
    return candidates(base, history, neighbors if method == "transitions" else None, method != "rerank")


def rerank(stats, long, recent, ids, alpha):
    return top_list(ids, subset_scores(stats, long, recent, ids, alpha))


@torch.inference_mode()
def validate_subset(models, stats, long, recent, ids, alpha):
    # Independent reference normalizes both complete catalogs before filtering.
    original = {}
    for key, q in [("long", long), ("recent", recent)]:
        raw = torch.from_numpy(q) @ models[key].item.weight[2:].T
        original[key] = normalize_scores(raw)
    scores = ((1 - alpha) * original["long"] + alpha * original["recent"]).numpy()
    selected = np.take_along_axis(scores, np.maximum(ids - 2, 0), axis=1)
    actual = subset_scores(stats, long, recent, ids, alpha)
    valid = ids >= 2
    np.testing.assert_allclose(actual[valid], selected[valid], atol=2e-5, rtol=1e-4)
    ordered = top_list(ids, actual)
    expected = []
    for row, values in zip(ids, scores, strict=True):
        known = row[row >= 2]
        expected.append(known[np.lexsort((known, -values[known - 2]))[:100]])
    expected = np.asarray(expected)
    if not np.array_equal(expected[:, :10], ordered[:, :10]) or not np.array_equal(
            np.sort(expected), np.sort(ordered)):
        raise ValueError("Subset ranking differs from complete-catalog normalization at a metric cutoff")
    return {"requests": len(ids), "valid_scores": int(valid.sum()),
            "max_absolute_score_error": float(np.max(np.abs(actual[valid] - selected[valid]))),
            "identical_top10_and_membership": True,
            "identical_top100_order": int((ordered == expected).all(axis=1).sum())}


def time_paths(models, stats, stream, refs, refresh, mapping, long_vectors, lists, neighbors, alpha, split,
               with_moments=False, seed=None, methods=None):
    """Direct CPU B=1 measurements. Input arrays are in memory like the previous replay."""
    rng = np.random.default_rng(SEED + split if seed is None else seed)
    blocks, steps = 8, 128
    n = blocks * steps
    pool = np.flatnonzero(stream["split_idx"] == split)
    count = round(n * refresh[pool].mean())
    sample = np.r_[rng.choice(pool[refresh[pool]], count),
                   rng.choice(pool[~refresh[pool]], n - count)]
    rng.shuffle(sample)
    prev = before_refresh(stream["users"], stream["split_idx"], refs)[sample]
    tokens = stream["queries"][sample]
    delta = stream["history"][sample].astype(np.int64)
    old = stream["history"][np.maximum(prev, 0)].astype(np.int64)
    flags = (prev < 0) | (delta - old >= 10)
    if not np.array_equal(flags, refresh[sample]):
        raise ValueError("Invalid sampled cache references")
    x = torch.as_tensor(tokens, dtype=torch.long)
    # Only cache hits read the prepared entry. Refreshes always replace it before use.
    long_model, short_model = models["long"], models["recent"]
    w1, w2 = long_model.item.weight[2:], short_model.item.weight[2:]
    methods = list(methods) if methods is not None else ["cached", *METHODS, "full_mixture", "fresh_long"]
    if with_moments:
        methods.append("full_moments")
    states = {name: (long_vectors[mapping[sample]], lists[mapping[sample]]) for name in methods}
    starts = {name: [] for name in methods}

    def serve(name, j):
        if name == "fresh_long":
            return canonical_topk(long_model(x[j:j+1]) @ w1.T)[0] + 2
        vectors, cache = states[name]
        update = prev[j] < 0 or delta[j] - old[j] >= 10
        if update:
            q = long_model(x[j:j+1])
            vectors[j] = q[0].numpy()
            if name not in ("full_mixture", "full_moments"):
                cache[j] = canonical_topk(q @ w1.T)[0] + 2
        if name == "cached":
            return cache[j].copy()
        recent = short_model(x[j:j+1, -2:])
        if name == "full_moments":
            # Row centering subtracts the same constant from every track.
            left = (1 - alpha) / float(stats["long"].scale(vectors[j:j+1])[1].item())
            right = alpha / float(stats["recent"].scale(recent.numpy())[1].item())
            scores = (left * torch.from_numpy(vectors[j:j+1])) @ w1.T
            scores += (right * recent) @ w2.T
            return canonical_topk(scores)[0] + 2
        if name == "full_mixture":
            s1 = normalize_scores(torch.from_numpy(vectors[j:j+1]) @ w1.T)
            s2 = normalize_scores(recent @ w2.T)
            return canonical_topk((1 - alpha) * s1 + alpha * s2)[0] + 2
        ids = subset_ids(cache[j:j+1], tokens[j:j+1], neighbors, name)
        return rerank(stats, vectors[j:j+1], recent.numpy(), ids, alpha)[0]

    for name in methods:
        for i in range(16):
            serve(name, i)
    for block in range(blocks):
        for name in rng.permutation(methods).tolist():
            begin = time.perf_counter_ns()
            for j in range(block * steps, (block + 1) * steps):
                serve(name, j)
            starts[name].append((time.perf_counter_ns() - begin) / steps / 1e6)
    return {"requests": n, "unique_requests": len(np.unique(sample)), "refreshes": count,
            "blocks": blocks, "steps_per_block": steps, "warmup": 16, "batch_size": 1,
            "mean_ms": {name: float(np.mean(times)) for name, times in starts.items()}, "blocks_ms": starts}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/cached-candidates")
    parser.add_argument("--report", type=Path, default=REPORTS / "cached-candidates/results.json")
    args = parser.parse_args()
    if args.report.exists() or args.output.exists():
        parser.error("Choose unused output paths")
    torch.set_num_threads(4)
    start = time.monotonic()
    proof, selection = read(PILOT / "results.json"), read(PILOT / "selection.json")
    cfg = selection["config"]
    reference = args.inputs / cfg["reference_replay"]
    if (checksum(PILOT / "selection.json") != proof["selection_sha256"]
            or checksum(reference / "results.json") != cfg["reference_results_sha256"]
            or checksum(reference / "replay.npz") != cfg["reference_ranks_sha256"]):
        raise ValueError("Different pilot selection or request stream")
    meta = read(reference / "results.json")
    if meta["config"]["splits"] != ["controller_train", "policy_valid"]:
        raise ValueError("Expected the development data only")
    model_path = {k: args.inputs / v["run"] / "train-mps" for k, v in selection["sources"].items()}
    models = {k: load_student(v, "cpu")[0] for k, v in model_path.items()}
    for key, model in models.items():
        if (state_digest(model) != proof["frozen_state_sha256"][key]
                or checksum(model_path[key] / "best.pt") != cfg["checkpoint_sha256"][key]):
            raise ValueError("Model changed")
    policy_id, = [j for j, p in enumerate(meta["policies"]) if p["name"] == POLICY]
    chosen = selection["policies"][policy_id]
    alpha = select_alpha(chosen["curve"])
    if chosen["name"] != POLICY or alpha != chosen["alpha"] or alpha != 0.6:
        raise ValueError("Expected the original CT-selected events10 weight")
    data = args.inputs / meta["config"]["data"]
    if checksum(data / "events/train.parquet") != meta["used_data_files_sha256"]["events/train.parquet"]:
        raise ValueError("Training data changed")
    with np.load(reference / "replay.npz") as source:
        stream = {k: source[k] for k in ("queries", "users", "timestamp", "history", "last_input_timestamp",
                                           "split_idx", "targets", "target_request", "target_event_ids")}
        refs, refresh = source["refs"][policy_id], source["refresh"][policy_id]
        base_rank, fresh_rank = source["ranks"][[policy_id, 0]]
    r, f = schedule(stream, meta["policies"][policy_id], 256)
    if (not np.array_equal(refs, r) or not np.array_equal(refresh, f)
            or np.any(stream["last_input_timestamp"] >= stream["timestamp"])):
        raise ValueError("Invalid replay chronology or decisions")
    ranks_path = "data/runs/sasrec-256-hybrid-ce/ranks.npz"
    if checksum(args.inputs / ranks_path) != read(PILOT / "verification.json")["local_rank_artifacts_sha256"][ranks_path]:
        raise ValueError("Different full-catalog mixture ranks")
    with np.load(args.inputs / ranks_path) as saved:
        full_rank = saved["hybrid"][policy_id]
    width = models["long"].item.num_embeddings
    neighbors, _, _ = train_successors(data, width)
    stats = {k: CatalogStats(model.item.weight.numpy()) for k, model in models.items()}
    # A full-catalog long score is needed only at events10 refreshes.
    anchors = np.flatnonzero(refresh)
    lookup = np.full(len(refs), -1, dtype=np.int32)
    lookup[anchors] = np.arange(len(anchors))
    mapping = lookup[refs]
    if np.any(mapping < 0):
        raise ValueError("Reference to a missing long state")
    x, request, targets = stream["queries"], stream["target_request"], stream["targets"]
    vectors, lists = encode_lists(models["long"], x[anchors])
    recent = encode_queries(models["recent"], x[:, -2:], "cpu", 512)[0].numpy()
    cached = ranks_from_list(lists, mapping[request], targets)
    if (not np.array_equal(np.minimum(cached, 11), np.minimum(base_rank, 11))
            or not np.array_equal(cached <= 100, base_rank <= 100)):
        raise ValueError("Cached top 100 disagrees with pilot decisions")
    print(f"Prepared {len(anchors)} long states and {len(recent)} short states", flush=True)
    ranks = {"cached": cached, "full_mixture": full_rank, "fresh_long": fresh_rank}
    checks = {}
    all_sizes = {}
    available = {}
    sample = np.random.default_rng(SEED).choice(len(x), 256, replace=False)
    for method in METHODS:
        available[method] = np.zeros(len(targets), dtype=bool)
        all_sizes[method] = np.zeros(len(x), dtype=np.int32)
        returned = np.empty((len(x), 100), dtype=np.int32)
        included = np.empty((len(x), {"rerank": 100, "recent_ids": 102, "transitions": 118}[method]), dtype=np.int32)
        for begin in range(0, len(x), 512):
            take = slice(begin, begin + 512)
            idx = mapping[take]
            ids = subset_ids(lists[idx], x[take], neighbors, method)
            included[take] = ids
            all_sizes[method][take] = (ids >= 2).sum(1)
            returned[take] = rerank(stats, vectors[idx], recent[take], ids, alpha)
        available[method] = (included[request] == targets[:, None]).any(axis=1)
        ranks[method] = ranks_from_list(returned, request, targets)
        checks[method] = validate_subset(models, stats, vectors[mapping[sample]], recent[sample], included[sample], alpha)
        if np.any((ranks[method] <= 100) & ~available[method]):
            raise ValueError("A target outside the candidates entered the output")
    if not np.array_equal(cached <= 100, ranks["rerank"] <= 100):
        raise ValueError("Permutation of the same top 100 changed membership")
    result = {"policy": POLICY, "recent_weight": alpha, "catalog_items": width - 2, "model_hashes": cfg["checkpoint_sha256"],
              "reference": cfg["reference_ranks_sha256"], "training_sha256": meta["used_data_files_sha256"]["events/train.parquet"],
              "neighbors_per_item": 16, "neighbor_bytes": neighbors.nbytes, "checks": checks, "splits": {},
              "bootstrap": {"seed": SEED, "repeats": 2000, "cluster": "user", "interval": "95% pointwise"},
              "device": "cpu", "threads": 4, "torch": torch.__version__, "numpy": np.__version__}
    for split, label in enumerate(meta["config"]["splits"], 1):
        pool = np.flatnonzero(stream["split_idx"] == split)
        take = stream["split_idx"][request] == split
        users = stream["users"][request[take]]
        rows = {k: quality(r[take]) for k, r in ranks.items()}
        for k in METHODS:
            rows[k].update(candidate_recall=float(available[k][take].mean()),
                           mean_candidates=float(all_sizes[k][pool].mean()))
        comparisons = {f"{a}_minus_{b}": paired_intervals(ranks[a][take], ranks[b][take], users, SEED)
                       for a, b in [("rerank", "cached"), ("recent_ids", "rerank"), ("transitions", "recent_ids"),
                                    ("transitions", "cached"), ("transitions", "full_mixture"), ("transitions", "fresh_long")]}
        timing = time_paths(models, stats, stream, refs, refresh, mapping, vectors, lists,
                            neighbors, alpha, split)
        recovery = (rows["transitions"]["ndcg@10"] - rows["cached"]["ndcg@10"]) / (
            rows["full_mixture"]["ndcg@10"] - rows["cached"]["ndcg@10"])
        relative = timing["mean_ms"]["transitions"] / timing["mean_ms"]["full_mixture"]
        result["splits"][label] = {
            "requests": len(pool), "refreshes": int(refresh[pool].sum()), "targets": int(take.sum()),
            "users_with_target": len(np.unique(users)), "quality": rows, "paired": comparisons,
            "timing": timing, "recovery_fraction": recovery, "time_fraction": relative,
        }
        print(json.dumps({label: rows, "recovery": recovery, "time_fraction": relative}), flush=True)
    result["gate_passed"] = (recovery >= .5 and relative <= .5
                             and comparisons["transitions_minus_cached"]["ndcg@10"]["cluster_bootstrap_95ci"][0] > 0)
    if any(state_digest(m) != proof["frozen_state_sha256"][k] for k, m in models.items()):
        raise ValueError("The encoder state changed")
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "ranks.npz", **ranks, users=stream["users"][request],
                        event_ids=stream["target_event_ids"], split_idx=stream["split_idx"][request])
    result.update(seconds=time.monotonic() - start, ranks_sha256=checksum(args.output / "ranks.npz"), **memory("cpu"))
    write(args.report, result)


if __name__ == "__main__":
    main()
