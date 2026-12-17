"""Small list reranker. The serving interface takes strictly historical inputs only."""

import json
from dataclasses import dataclass

import duckdb
import numpy as np
import torch

from blend_sasrec import checksum
from cached_candidates import candidates, ranks_from_list, top_list, train_successors
from history_candidates import fill_from_cache
from replay_sasrec_policies import schedule
from run_sasrec import ROOT

REPORT = ROOT / "reports/experiments"
PROOF = REPORT / "policy-transfer/ce1k-reference.json"
SPLIT_START = 22_976_005
FIT_END = SPLIT_START + 8 * 86400
TUNE_START = FIT_END + 2 * 86400
PV_START = TUNE_START + 4 * 86400
PV_END = PV_START + 7 * 86400
FEATURES = [
    "cached", "discounted_cache_rank", "cache_top10", "cache_top1", "last", "penultimate",
    "was_in_window", "log_window_count", "recency", "prior_successors_in_window",
    "train_successor", "train_transition_rank", "log_transition_count", "transition_share",
    "log_source_total", "log_train_frequency", "log_elapsed_time", "log_unencoded_events",
]
METHODS = ("cached", "last_first", "successors_first", "order_only", "with_recent", "learned")


def read(path):
    return json.loads(path.read_text())


def load_development(inputs, *, include_grid=False):
    """Use only the original CE1k development cache, pinned separately from any holdout."""
    proof = read(PROOF)
    cfg = proof["config"]
    folder, data = inputs / cfg["output"], inputs / cfg["data"]
    checks = {
        folder / "replay.npz": proof["replay_sha256"],
        folder / "top100.npy": proof["top100_cache_sha256"],
        folder / "results.json": read(ROOT / "configs/experiments/controller-mlp-ce1k.json")["policy_results_sha256"],
        data / "manifest.json": proof["data_manifest_sha256"],
        data / "events/train.parquet": proof["used_data_files_sha256"]["events/train.parquet"],
        data / "items.parquet": proof["used_data_files_sha256"]["items.parquet"],
    }
    for path, digest in checks.items():
        if checksum(path) != digest:
            raise ValueError(f"Different CE1k input: {path.name}")
    if cfg["splits"] != ["controller_train", "policy_valid"]:
        raise ValueError("Only CT and PV are allowed")
    policies = read(folder / "results.json")["policies"]
    index, = [j for j, p in enumerate(policies) if p["name"] == "events_10"]
    with np.load(folder / "replay.npz") as raw:
        stream = {k: raw[k] for k in ("users", "queries", "timestamp", "history", "last_input_timestamp", "group_size",
                                      "split_idx", "targets", "target_request", "target_event_ids")}
        refs, refresh, ranks = raw["refs"], raw["refresh"], raw["ranks"]
        if include_grid:
            stream.update(grid_refs=refs, grid_refresh=refresh, grid_ranks=ranks)
        stream.update(refs=refs[index].copy(), refresh=refresh[index].copy(), cached_ranks=ranks[index].copy())
    times = stream["timestamp"]
    if (times.min() < SPLIT_START or times.max() >= PV_END or np.any(np.diff(times) < 0)
            or not np.array_equal(stream["split_idx"], 1 + (times >= PV_START))
            or np.any(stream["last_input_timestamp"] >= times)):
        raise ValueError("History or evaluation boundaries invalid")
    expected = schedule(stream, policies[index], 1000)
    if not np.array_equal(expected[0], stream["refs"]) or not np.array_equal(expected[1], stream["refresh"]):
        raise ValueError("Cache references do not reproduce the event-count rule")
    stream["lists"] = np.load(folder / "top100.npy", mmap_mode="r")
    return stream, policies, data, proof


@dataclass
class Lookup:
    ids: np.ndarray
    counts: np.ndarray
    totals: np.ndarray
    population: np.ndarray

    @classmethod
    def from_train(cls, data):
        width = read(data / "manifest.json")["candidate_items"] + 2
        ids, counts, totals = train_successors(data, width)
        with duckdb.connect(config={"threads": 2}) as db:
            items = db.execute("SELECT item_idx, train_events FROM read_parquet(?)",
                               [str(data / "items.parquet")]).fetchnumpy()
        population = np.zeros(width, dtype=np.int32)
        population[items["item_idx"]] = items["train_events"]
        return cls(ids, counts, totals, population)

    @property
    def nbytes(self):
        return sum(a.nbytes for a in vars(self).values())


def candidate_features(lookup, base, windows, elapsed, missed):
    """Build 18 bounded features for up to 118 distinct IDs per request."""
    recent = windows[:, -2:]
    last = recent[:, -1]
    successors = lookup.ids[last]
    joined = np.concatenate((base, recent, successors), axis=1)
    order = joined.argsort(axis=1, kind="stable")
    sorted_ids = np.take_along_axis(joined, order, axis=1)
    first = np.ones_like(sorted_ids, dtype=bool)
    first[:, 1:] = sorted_ids[:, 1:] != sorted_ids[:, :-1]
    group = np.maximum.accumulate(np.where(first, np.arange(joined.shape[1]), 0), axis=1)
    slot = np.empty_like(order)
    np.put_along_axis(slot, order, group, axis=1)
    ids = np.where(first & (sorted_ids >= 2), sorted_ids, 0)
    rank = np.zeros_like(ids)
    np.put_along_axis(rank, slot[:, :100], np.arange(1, 101), axis=1)
    transition = np.zeros_like(ids)
    freq = np.zeros_like(ids)
    np.put_along_axis(transition, slot[:, 102:], np.arange(1, successors.shape[1] + 1), axis=1)
    np.put_along_axis(freq, slot[:, 102:], lookup.counts[last], axis=1)
    transition[freq == 0] = 0

    eq = ids[:, :, None] == windows[:, None, ::-1]
    matches = eq.sum(axis=2)
    distance = eq.argmax(axis=2)
    # Only past adjacent pairs can contribute. A pair within a timestamp group
    # follows the same deterministic file order as the encoder's input.
    observed = (eq[:, :, :-1] & (windows[:, None, -2::-1] == last[:, None, None])).sum(2)
    source = lookup.totals[last, None]
    features = np.empty((*ids.shape, len(FEATURES)), dtype=np.float32)
    for i, value in enumerate((
        rank > 0, (rank > 0) / np.log2(np.maximum(rank + 1, 2)), (rank > 0) & (rank <= 10), rank == 1,
        ids == last[:, None], ids == recent[:, :1], matches > 0, np.log1p(matches) / 4,
        (matches > 0) / (distance + 1), np.log1p(observed) / 4,
        transition > 0, (transition > 0) / np.maximum(transition, 1),
        np.log1p(freq) / 10, freq / np.maximum(source, 1), np.log1p(source) / 12,
        np.log1p(lookup.population[ids]) / 12, np.log1p(elapsed[:, None]) / 14,
        np.log1p(missed[:, None]) / 4,
    )):
        features[:, :, i] = value
    features[ids == 0] = 0
    return ids, features, rank, transition


def request_inputs(stream, rows):
    anchors = stream["refs"][rows]
    base = stream["lists"][anchors].astype(np.int32) + 2
    if stream.get("keep_history"):
        zeros = np.zeros(len(rows), dtype=np.int64)
        return fill_from_cache(base, stream["queries"][rows]), stream["queries"][rows], zeros, zeros
    return (base, stream["queries"][rows],
            stream["timestamp"][rows].astype(np.int64) - stream["timestamp"][anchors].astype(np.int64),
            stream["history"][rows].astype(np.int64) - stream["history"][anchors].astype(np.int64))


def fit_arrays(stream, lookup, target_rows):
    """Condition the loss on reachable targets only. Keep the denominator for selection."""
    targets = stream["targets"][target_rows]
    req = stream["target_request"][target_rows]
    base, windows, *ages = request_inputs(stream, req)
    # Select eligible training objects before building the more expensive features.
    allowed = candidates(base, windows, lookup.ids)
    present = (allowed == targets[:, None]).any(axis=1)
    batches = []
    selected = np.flatnonzero(present)
    for begin in range(0, len(selected), 512):
        take = selected[begin:begin+512]
        ids, features, _, _ = candidate_features(lookup, base[take], windows[take], *[a[take] for a in ages])
        labels = (ids == targets[take, None])
        if not (labels.sum(1) == 1).all():
            raise ValueError("Target membership changed in feature generation")
        batches.append((features, ids > 1, labels.argmax(1)))
    if not batches:
        raise ValueError("No accessible targets for training")
    return tuple(torch.from_numpy(np.concatenate(z)) for z in zip(*batches)), len(targets)


def predictor(model):
    if model["features"] != FEATURES:
        raise ValueError("Feature definitions changed")
    w1, b1, w2, b2 = [np.asarray(p, dtype=np.float32) for p in model["weights"]]
    return lambda x: (np.maximum(x @ w1.T + b1, 0) @ w2[0] + b2[0])


def rank_subsets(ids, features, rank, transition, predict):
    scored = predict(features)
    cached = rank > 0
    recent = features[:, :, 4].astype(bool) | features[:, :, 5].astype(bool)
    popularity = np.where(transition > 0, -transition, -100 - rank)
    return {
        "cached": top_list(ids, np.where(cached, -rank, -1000)),
        "last_first": top_list(ids, np.where(features[:, :, 4] > 0, 1, np.where(cached, -rank, -1000))),
        "successors_first": top_list(ids, np.where(cached | (transition > 0), popularity, -1000)),
        "order_only": top_list(ids, np.where(cached, scored, -np.inf)),
        "with_recent": top_list(ids, np.where(cached | recent, scored, -np.inf)),
        "learned": top_list(ids, scored),
    }


def score_requests(stream, lookup, model, selected_requests, detailed):
    predict = predictor(model)
    take = selected_requests[stream["target_request"]]
    req, inverse = np.unique(stream["target_request"][take], return_inverse=True)
    targets = stream["targets"][take]
    choices = METHODS if detailed else ("learned",)
    lists = {k: np.empty((len(req), 100), dtype=np.int32) for k in choices}
    access = np.empty((len(req), 118), dtype=np.int32)
    for begin in range(0, len(req), 512):
        sl = slice(begin, begin + 512)
        ins = request_inputs(stream, req[sl])
        ids, features, pos, tr = candidate_features(lookup, *ins)
        access[sl] = ids
        if detailed:
            for name, result in rank_subsets(ids, features, pos, tr, predict).items():
                lists[name][sl] = result
        else:
            lists["learned"][sl] = top_list(ids, predict(features))
    ranks = {k: ranks_from_list(rows, inverse, targets) for k, rows in lists.items()}
    reachable = np.any(access[inverse] == targets[:, None], axis=1)
    if np.any((ranks["learned"] <= 100) & ~reachable):
        raise ValueError("An unavailable target appeared in the recommendation list")
    if detailed:
        if not np.array_equal(ranks["cached"] <= 100, ranks["order_only"] <= 100):
            raise ValueError("Candidate order changed recall")
        if "cached_ranks" in stream and not np.array_equal(ranks["cached"], stream["cached_ranks"][take]):
            raise ValueError("Reference list ranks changed")
    elif "cached_ranks" in stream:
        ranks["cached"] = stream["cached_ranks"][take]
    return ranks, reachable


def evaluate_ranker(stream, lookup, model, selected_requests):
    ranks, _ = score_requests(stream, lookup, model, selected_requests, detailed=True)
    return ranks, selected_requests[stream["target_request"]]


def select_cost_control(rows, cap):
    """Fixed CT-only comparator. Costs are measured means for the same serving workload."""
    feasible = [r for r in rows if r["cost"]["estimated_ms_per_request"] <= cap]
    if not feasible:
        return None
    return min(feasible, key=lambda r: (-r["metrics"]["ndcg@10"], -r["metrics"]["recall@100"],
                                         r["cost"]["estimated_ms_per_request"], r["name"]))["name"]
