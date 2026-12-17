#!/usr/bin/env python3
"""Measure the frozen memory-by-schedule comparison once on previously unused listeners."""

import argparse
import time
from pathlib import Path

import duckdb
import numpy as np
import torch

from blend_sasrec import checksum
from cache_informed_controller import CacheFeatures, DAY, history_rankings
from cache_ranker import Lookup, read
from cached_candidates import ranks_from_list
from evaluate_cache_informed import Paired, controllers_for
from evaluate_personal_continuations import differential, direct
from memory_transfer import LOCAL, SOURCE, verify
from personal_continuations import prepare_period
from refresh_controller import rollout
from replay_encoder_pairs import terms
from replay_sasrec import quality
from replay_sasrec_policies import request_stream, schedule
from run_sasrec import ROOT, memory, write


def labels(folder, files, stream):
    """Analysis only. Repetitions within the target timestamp never count as previous listens."""
    with duckdb.connect(config={"threads": 3, "memory_limit": "2GB"}) as db:
        db.read_parquet([str(folder / f) for f in files]).create_view("observations")
        db.read_parquet(str(folder / files[-1])).create_view("evaluation")
        table = db.sql("""
            WITH targets AS (
                SELECT event_id, user_idx, item_idx, timestamp, is_organic FROM evaluation WHERE is_target
            ), first_play AS (
                SELECT user_idx, item_idx, min(timestamp) AS debut
                FROM observations SEMI JOIN targets USING (user_idx, item_idx) GROUP BY user_idx, item_idx
            )
            SELECT event_id, user_idx, item_idx, timestamp, is_organic, debut < timestamp AS seen
            FROM targets JOIN first_play USING (user_idx, item_idx) ORDER BY event_id
        """).fetchnumpy()
    index = np.searchsorted(table["event_id"], stream["target_event_ids"])
    request = stream["target_request"]
    for key, expected in (("event_id", stream["target_event_ids"]), ("timestamp", stream["timestamp"][request]),
                          ("user_idx", stream["users"][request]), ("item_idx", stream["targets"])):
        np.testing.assert_array_equal(table[key][index], expected)
    recent = (stream["queries"][request] == stream["targets"][:, None]).any(axis=1)
    seen = table["seen"][index]
    if np.any(recent & ~seen):
        raise ValueError("A previous window contained a track identified as unseen")
    return {"recent": recent, "older": seen & ~recent, "unseen": ~seen, "organic": table["is_organic"][index].astype(bool)}


def reference_actions(stream, prefix, lookup, plan):
    lists = history_rankings(stream["queries"], lookup)
    informed = plan["policies"][-1]
    models, thresholds, _ = controllers_for("history")
    if thresholds[informed] != plan["threshold"]:
        raise ValueError("Invalid frozen threshold")
    features = CacheFeatures(stream, *prefix, lookup, lists)
    n = len(lists)
    fixed = {"family": "events", "events": 3, "seconds": 0}
    steps = schedule(stream, fixed, int(stream["users"].max())+1)
    chosen = rollout(stream, features, models["informed"], plan["threshold"])
    actions = {"always": (np.arange(n), np.ones(n, dtype=bool)), "events_3": steps, informed: chosen[:2]}
    flags, positions = {}, {}
    for name, (refs, updates) in actions.items():
        flags[name+"/flags"] = updates
        if np.any(refs > np.arange(n)) or np.any(stream["users"][refs] != stream["users"]):
            raise ValueError("Invalid cached list")
        positions[name] = ranks_from_list(lists+2, refs[stream["target_request"]], stream["targets"])
    return flags, positions


def rank_paths(rows, stream, reference):
    ranks = {}
    for name, lists in rows.items():
        original = name.split("+")[0]
        if lists.min() < 0 or np.any(np.diff(np.sort(lists, axis=1), axis=1) <= 0):
            raise ValueError("Unknown ID or duplicate recommendation")
        if not np.array_equal(lists[:, 0], rows[original][:, 0]):
            raise ValueError("Memory changed the first position")
        ranks[name] = ranks_from_list(lists+2, stream["target_request"], stream["targets"])
        if name == original:
            np.testing.assert_array_equal(np.minimum(reference[name], 101), np.minimum(ranks[name], 101))
    return ranks


def metrics(ranks, masks, users, plan):
    distinct, inverse, counts = np.unique(users, return_inverse=True, return_counts=True)
    groups = {**masks, "recommended": ~masks["organic"]}
    separate = ("recent", "older", "unseen")
    if not np.all(sum(masks[k].astype(int) for k in separate) == 1):
        raise ValueError("Groups do not partition the outcome stream")
    paths = {}
    for name, row in ranks.items():
        per_user = {k: float(np.mean(np.bincount(inverse, weights=x)/counts)) for k, x in terms(row).items()}
        paths[name] = {"overall": quality(row), "user_macro": per_user,
                       "groups": {k: quality(row[m]) if m.any() else None for k, m in groups.items()}}
    boot = Paired(users, repeats=plan["bootstrap_draws"], seed=plan["seed"])
    pairs = []
    for family in ("primary", "secondary"):
        level = plan["confidence"] if family == "primary" else plan["secondary_confidence"]
        for left, right in plan[family]:
            a, b = ranks[left], ranks[right]
            diff = differential(a, b, groups["recent"], boot, level)
            contributions = {}
            for key, x in terms(a).items():
                delta = x - terms(b)[key]
                contributions[key] = {k: float(delta[groups[k]].sum()/len(delta)) for k in separate}
                np.testing.assert_allclose(sum(contributions[key].values()), diff[key]["difference"], atol=1e-14)
            pairs.append({"family": family, "left": left, "right": right, "difference": diff,
                          "contributions": contributions})
    return {"users_with_targets": len(distinct), "targets": len(users), "groups": {k: int(v.sum()) for k,v in groups.items()},
            "paths": paths, "comparisons": pairs}


def evaluate(inputs, plan, commit):
    folder, output = LOCAL / "dataset", LOCAL / "evaluation"
    report = SOURCE / "results.json"
    if output.exists() or report.exists():
        raise FileExistsError("This test has already been evaluated")
    manifest = read(folder / "manifest.json")
    if (manifest != read(SOURCE / "coverage.json") or manifest["freeze_commit"] != commit
            or manifest["protocol_sha256"] != checksum(SOURCE / "protocol.json")):
        raise ValueError("This data does not follow the committed protocol")
    files = [f"events/{p['split']}.parquet" for p in plan["periods"]]
    if any(checksum(folder / k) != manifest["files"][k] for k in files):
        raise ValueError("Prepared events changed")
    torch.set_num_threads(plan["threads"])
    start, end = plan["periods"][-1]["start"], plan["periods"][-1]["end"]
    stream = request_stream(folder, ["test"], 50)
    coverage = manifest["coverage"]["test"]
    if (stream["timestamp"].min() < start or stream["timestamp"].max() >= end
            or len(stream["targets"]) != coverage["targets"] or stream["group_size"].sum() != coverage["listens"]
            or len(np.unique(stream["users"])) != coverage["users"]):
        raise ValueError("Invalid test stream")
    lookup = Lookup.from_train(inputs / plan["catalog"])
    if len(lookup.ids) != plan["candidates"] + 2:
        raise ValueError("Catalog size mismatch")
    with duckdb.connect(config={"threads": 2}) as db:
        prefix = db.execute("SELECT user_idx,timestamp FROM read_parquet(?) WHERE timestamp >= ? AND timestamp < ?",
                            [str(folder / files[-2]), start-DAY, start]).fetchnumpy()
    prefix = prefix["user_idx"], prefix["timestamp"]
    seeds, observed, elapsed = prepare_period(folder, files, stream, start, time.perf_counter(), singleton_check=False)
    actions, base = reference_actions(stream, prefix, lookup, plan)
    rows, duration, benchmark = direct(stream, prefix, lookup, seeds, observed, plan["policies"],
                                       actions, tuple(plan["capacities"]))
    ranks = rank_paths(rows, stream, base)
    del rows
    masks = labels(folder, files, stream)
    users = stream["users"][stream["target_request"]]
    output.mkdir()
    np.savez_compressed(output / "ranks.npz", users=users, event_ids=stream["target_event_ids"], **masks, **ranks)
    np.savez_compressed(output / "timing.npz", **duration, **actions)
    result = metrics(ranks, masks, users, plan)
    if result["users_with_targets"] != coverage["positive_users"]:
        raise ValueError("Eligible listener count changed")
    result.update(freeze_commit=commit, protocol_sha256=manifest["protocol_sha256"], benchmark=benchmark,
                  users=coverage["users"], requests=len(observed), prefix_preparation_seconds=elapsed,
                  action_mismatches=0, matched_original_paths=len(base), trace_sha256=checksum(output / "timing.npz"),
                  ranks_sha256=checksum(output / "ranks.npz"), **memory("cpu"))
    write(report, result)
    print("Completed", len(ranks), "variants,", result["targets"], "targets,", len(result["comparisons"]), "pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    args = parser.parse_args()
    evaluate(args.inputs, *verify(args.inputs))


if __name__ == "__main__":
    main()
