#!/usr/bin/env python3
"""Independent chronological and scoring checks on the CT stream for the small reranker."""

import argparse
import math
import sys
from pathlib import Path

import duckdb
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blend_sasrec import checksum
from cache_ranker import (FIT_END, PV_START, REPORT, TUNE_START, Lookup, candidate_features,
                          load_development, predictor, read, request_inputs)
from cached_candidates import top_list
from distill_sasrec import load_student
from run_sasrec import ROOT, write


def verify_train(data, lookup):
    """Independently recover the last strictly earlier item via timestamp binary search."""
    with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as db:
        events = db.execute("""
            SELECT user_idx, timestamp, item_idx, is_target
            FROM read_parquet(?) ORDER BY user_idx, timestamp, event_id
        """, [str(data / "events/train.parquet")]).fetchnumpy()
    users, times, items = (events[k] for k in ("user_idx", "timestamp", "item_idx"))
    starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1]])
    width = len(lookup.ids)
    all_keys = []
    for lo, hi in zip(starts, np.r_[starts[1:], len(users)]):
        pos = np.flatnonzero(events["is_target"][lo:hi]) + lo
        previous = np.searchsorted(times[lo:hi], times[pos], side="left") + lo - 1
        assert np.all(previous >= lo) and np.all(times[previous] < times[pos])
        all_keys.append(items[previous].astype(np.int64) * width + items[pos])
    keys, counts = np.unique(np.concatenate(all_keys), return_counts=True)
    order = np.lexsort((keys % width, -counts, keys // width))
    origins = keys[order] // width
    _, starts, sizes = np.unique(origins, return_index=True, return_counts=True)
    rank = np.arange(len(keys)) - np.repeat(starts, sizes)
    select = rank < lookup.ids.shape[1]
    coordinates = (origins[select], rank[select])
    np.testing.assert_array_equal(lookup.ids[coordinates], keys[order[select]] % width)
    np.testing.assert_array_equal(lookup.counts[coordinates], counts[order[select]])
    np.testing.assert_array_equal(lookup.totals, np.bincount(keys // width, weights=counts, minlength=width))
    assert np.count_nonzero(lookup.ids) == select.sum()
    return {"targets": int(counts.sum()), "edges": len(keys), "retained": int(select.sum())}


def verify_requests(data, stream, manifest):
    """Rebuild CT histories from source events without consulting history_size or ranks."""
    data_files = [f"events/{name}.parquet" for name in ("train", "model_valid", "controller_train")]
    for rel in data_files:
        assert checksum(data / rel) == manifest["used_data_files_sha256"][rel]
    with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as db:
        db.read_parquet([str(data / file) for file in data_files]).create_view("listens")
        data_rows = db.execute("""
            SELECT user_idx, item_idx, timestamp, event_id, played_ratio_pct
            FROM listens ORDER BY user_idx, timestamp, event_id
        """).fetchnumpy()
    users, times, items = (data_rows[k] for k in ["user_idx", "timestamp", "item_idx"])
    starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1]])
    ct = stream["timestamp"] < PV_START
    ids = np.flatnonzero(ct)
    first = np.lexsort((stream["timestamp"][ct], stream["users"][ct]))
    ids = ids[first]
    offset = 0
    events, targets, requests = [], [], []
    for a, b in zip(starts, np.r_[starts[1:], len(users)]):
        start = a + np.searchsorted(times[a:b], FIT_END - 8 * 86400)
        if start == b:
            continue
        groups, group_counts = np.unique(times[start:b], return_counts=True)
        req = ids[offset:offset+len(groups)]
        offset += len(req)
        cut = np.searchsorted(times[a:b], groups, side="left")
        assert np.all(stream["users"][req] == users[a])
        np.testing.assert_array_equal(stream["timestamp"][req], groups)
        np.testing.assert_array_equal(stream["history"][req], cut)
        slots = cut[:, None] - np.arange(50, 0, -1)
        expected = np.where(slots >= 0, items[a + slots.clip(min=0)], 0)
        np.testing.assert_array_equal(stream["queries"][req], expected)
        positive = data_rows["played_ratio_pct"][start:b] > 50
        events.append(data_rows["event_id"][start:b][positive])
        requests.append(np.repeat(req, group_counts)[positive])
        targets.append(items[start:b][positive])
    assert offset == len(ids)
    include = ct[stream["target_request"]]
    np.testing.assert_array_equal(stream["target_request"][include], np.concatenate(requests))
    np.testing.assert_array_equal(stream["target_event_ids"][include], np.concatenate(events))
    np.testing.assert_array_equal(stream["targets"][include], np.concatenate(targets))
    return {"ct_requests": len(ids), "ct_targets": int(include.sum())}


def scalar_features(lookup, cache, x, elapsed, missed):
    """Reference based on Python lists, without candidate batch indices."""
    last = x[-1]
    successors = list(lookup.ids[last])
    ids = sorted(set(cache + x[-2:] + successors) - {0, 1})
    source_count = int(lookup.totals[last])
    example = []
    for item in ids:
        rank = cache.index(item) + 1 if item in cache else 0
        pos = successors.index(item) + 1 if item in successors else 0
        count = int(lookup.counts[last, pos-1]) if pos else 0
        direct = sum(1 for a, b in zip(x, x[1:]) if (a, b) == (last, item))
        example.append([bool(rank), 1/math.log2(1+rank) if rank else 0., 0 < rank <= 10,
                        rank == 1, item == last, item == x[-2], item in x, math.log1p(x.count(item))/4,
                        1/(x[::-1].index(item)+1) if item in x else 0., math.log1p(direct)/4,
                        bool(pos), 1/pos if pos else 0., math.log1p(count)/10, count/max(source_count, 1),
                        math.log1p(source_count)/12, math.log1p(lookup.population[item])/12,
                        math.log1p(elapsed)/14, math.log1p(missed)/4])
    return np.array(ids), np.array(example, dtype=np.float64)


@torch.inference_mode()
def validate_model(stream, lookup, model, base_model):
    mask = (stream["timestamp"] >= TUNE_START) & (stream["timestamp"] < PV_START)
    selected = np.random.default_rng(42).choice(np.flatnonzero(mask), 512, replace=False)
    base, windows, elapsed, missed = request_inputs(stream, selected)
    ids, features, _, _ = candidate_features(lookup, base, windows, elapsed, missed)
    scores = predictor(model)(features)
    top = top_list(ids, scores)
    W, b, v, a = map(np.array, model["weights"])
    max_err, feature_err, ties = 0., 0., 0
    for j in range(len(base)):
        known, x = scalar_features(lookup, base[j].tolist(), windows[j].tolist(), int(elapsed[j]), int(missed[j]))
        valid = ids[j] > 1
        np.testing.assert_array_equal(known, ids[j, valid])
        feature_err = max(feature_err, float(np.max(np.abs(x - features[j, valid]))))
        true = (np.maximum(x @ W.T + b, 0) @ v.T + a).ravel()
        max_err = max(max_err, float(np.max(np.abs(true - scores[j, valid]))))
        canonical = known[np.lexsort((known, -true))[:100]]
        if not np.array_equal(canonical, top[j]):
            ties += 1
        assert np.array_equal(canonical[:10], top[j, :10]) and np.array_equal(np.sort(canonical), np.sort(top[j]))
    assert feature_err < 1e-6 and max_err < 1e-5
    # Re-encode real anchor histories and independently order all full-catalog scores on CPU.
    changed, membership = 0, 0
    for start in range(0, len(selected), 32):
        sl = slice(start, start+32)
        state = base_model(torch.as_tensor(stream["queries"][stream["refs"][selected[sl]]], dtype=torch.long))
        logits = (state @ base_model.item.weight[2:].T).numpy()
        for row, original in zip(logits, base[sl], strict=True):
            threshold = np.partition(row, -100)[-100]
            cols = np.flatnonzero(row >= threshold)
            direct = cols[np.lexsort((cols, -row[cols]))[:100]] + 2
            changed += int(not np.array_equal(direct, original))
            membership += int(not np.array_equal(np.sort(direct), np.sort(original)))
    return {"requests": len(base), "max_feature_error": feature_err, "max_score_error": max_err,
            "mlp_order_differences": ties, "mlp_top10_or_top100_set_differences": 0,
            "reencoded_long_order_differences": changed, "reencoded_long_set_differences": membership}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path, default=REPORT / "cache-ranker/audit.json")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose an unused report path")
    torch.set_num_threads(2)
    stream, _, data, proof = load_development(args.inputs)
    lookup = Lookup.from_train(data)
    folder = REPORT / "cache-ranker"
    model = read(folder / "model.json")
    info = read(folder / "training.json")
    assert checksum(folder / "model.json") == info["model_sha256"]
    checkpoint = args.inputs / proof["config"]["checkpoint"]
    assert checksum(checkpoint) == proof["checkpoint_sha256"]
    base, _ = load_student(checkpoint.parent, "cpu")
    result = {"transitions": verify_train(data, lookup), "histories": verify_requests(data, stream, proof),
              "scoring": validate_model(stream, lookup, model, base),
              "model_sha256": info["model_sha256"], "only_train_model_valid_ct_source_events": True}
    print(result, flush=True)
    write(args.report, result)


if __name__ == "__main__":
    main()
