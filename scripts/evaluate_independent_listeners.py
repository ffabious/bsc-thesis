#!/usr/bin/env python3
"""Evaluate frozen rankers and CT decisions on the selected listeners without refitting."""

import argparse
import time
from pathlib import Path

import duckdb
import numpy as np
import torch

from blend_sasrec import checksum
from cache_informed_controller import DAY, history_rankings
from cache_ranker import Lookup, read, score_requests
from cache_workload import Workload, correction_cases
from cached_candidates import CatalogStats, encode_lists, ranks_from_list
from distill_sasrec import load_student
from evaluate_cache_informed import Paired, controllers_for, contrast, summary_rows, validated_cases
from evaluate_cache_ranker import frozen_rankers
from evaluate_cached_candidates import rerank, subset_ids, time_paths
from history_candidates import history_stream
from independent_listeners import LOCAL, PRIOR, SHORT, SOURCE, verify
from list_cache import list_ranks
from replay_encoder_pairs import terms
from replay_sasrec import encode_queries, quality
from replay_sasrec_policies import request_stream
from run_sasrec import ROOT, memory, state_digest, write


def event_data(folder, protocol, commit):
    manifest = read(folder / "manifest.json")
    if manifest["freeze_commit"] != commit or manifest["protocol_sha256"] != checksum(SOURCE / "protocol.json"):
        raise ValueError("This dataset did not follow the committed evaluation protocol")
    for name, digest in manifest["files"].items():
        if checksum(folder / name) != digest:
            raise ValueError(f"Different prepared events in {name}")
    stream = request_stream(folder, ["test"], 50)
    start, end = protocol["periods"][-1]["start"], protocol["periods"][-1]["end"]
    if stream["timestamp"].min() < start or stream["timestamp"].max() >= end or np.any(stream["split_idx"] != 1):
        raise ValueError("Invalid test clock")
    with duckdb.connect(config={"threads": 2}) as db:
        history = db.execute("SELECT user_idx,timestamp FROM read_parquet(?) WHERE timestamp>=? AND timestamp<?",
                             [str(folder / "events/policy_valid.parquet"), start-DAY, start]).fetchnumpy()
        labels = db.execute("SELECT event_id, item_idx, is_organic FROM read_parquet(?) WHERE is_target ORDER BY event_id",
                            [str(folder / "events/test.parquet")]).fetchnumpy()
    pos = np.searchsorted(labels["event_id"], stream["target_event_ids"])
    np.testing.assert_array_equal(labels["event_id"][pos], stream["target_event_ids"])
    np.testing.assert_array_equal(labels["item_idx"][pos], stream["targets"])
    if len(pos) != manifest["coverage"]["test"]["targets"]:
        raise ValueError("Changed evaluation denominator")
    return stream, (history["user_idx"], history["timestamp"]), labels["is_organic"][pos].astype(bool)


def score_short(stream, vectors, long_lists, base, lookup, refs, refresh, seed):
    short = load_student(SHORT.parent, "cpu")[0]
    state = state_digest(short)
    models = {"long": base, "recent": short}
    stats = {k: CatalogStats(m.item.weight.numpy()) for k, m in models.items()}
    needed, inverse = np.unique(stream["target_request"], return_inverse=True)
    windows = stream["queries"]
    recent = encode_queries(short, windows[needed, -2:], "cpu", 512)[0].numpy()
    returned = np.empty((len(needed), 100), dtype=np.int32)
    for begin in range(0, len(needed), 512):
        sl = slice(begin, begin + 512)
        rows = needed[sl]
        candidates = subset_ids(long_lists[refs[rows]] + 2, windows[rows], lookup.ids, "transitions")
        returned[sl] = rerank(stats, vectors[refs[rows]], recent[sl], candidates, .6)
    ranks = ranks_from_list(returned, inverse, stream["targets"])
    timing = time_paths(models, stats, stream, refs, refresh, refs, vectors, long_lists + 2, lookup.ids,
                        .6, 1, seed=seed, methods=("cached", "transitions"))
    if state_digest(short) != state:
        raise ValueError("Short model changed")
    return ranks, timing


def secondary_groups(stream, organic, records):
    request = stream["target_request"]
    users, targets = stream["users"][request], stream["targets"]
    x = stream["queries"][request]
    last = x[:, -1] == targets
    seen = (x == targets[:, None]).any(axis=1)
    groups = {"immediate": last, "other_in_window": ~last & seen, "outside_window": ~seen,
              "organic": organic, "recommended": ~organic}
    ids, inverse = np.unique(users, return_inverse=True)
    counts = np.bincount(inverse)
    result = {}
    for method, ranks in records.items():
        stats = {k: {"targets": int(idx.sum()), "quality": quality(ranks[idx]) if idx.any() else None}
                 for k, idx in groups.items()}
        stats["user_macro"] = {metric: float((np.bincount(inverse, weights=v) / counts).mean())
                               for metric, v in terms(ranks).items()}
        result[method] = stats
    return result


def frozen_system(system, stream, lists, prefix, lookup, rankers, model, protocol, boot):
    selection = protocol["decisions"][system]
    policies = read(PRIOR)["policies"]
    controllers, thresholds, _ = controllers_for(system)
    if any(thresholds[k] != t for k, t in selection["thresholds"].items()):
        raise ValueError("A controller no longer matches the frozen thresholds")
    cases = validated_cases(system, stream, lists, policies, prefix, lookup, controllers, selection)
    req, targets = stream["target_request"], stream["targets"]
    ranks = {case["name"]: list_ranks(lists, case["refs"][req][None], targets)[0] for case in cases}
    more = {}
    if system == "ce1k":
        reference = next(case for case in cases if case["name"] == "events_10")
        for extra in correction_cases(cases):
            name = extra["name"]
            if name == "H11" or (name == "H10" and not protocol["include_cache_ranker"]):
                continue
            view = dict(stream, refs=reference["refs"], lists=lists, keep_history=name == "H12")
            model_key = "cache" if name == "H10" else "history"
            variants, reachable = score_requests(view, lookup, rankers[model_key], np.ones(len(lists), bool), True)
            ranks[name] = variants["learned"]
            more[name] = {"candidate_coverage": float(reachable.mean()),
                          "ablations": {k: quality(r) for k, r in variants.items()}}
            cases.append(extra)
    else:
        plain = history_stream(stream, lookup)
        variants, reachable = score_requests(plain, lookup, rankers["history"], np.ones(len(lists), bool), True)
        np.testing.assert_array_equal(variants["learned"], ranks["always"])
        more["H11"] = {"candidate_coverage": float(reachable.mean()),
                       "ablations": {k: quality(r) for k, r in variants.items()}}
    bench = Workload(stream, lists, prefix, lookup, rankers, model, system, controllers)
    cfg = protocol["config"]
    timing = bench.measure(cases, np.arange(len(lists)), seed=cfg["benchmark_seed"],
                           blocks=cfg["benchmark_blocks"], steps=cfg["requests_per_block"])
    costs = {key: stats["mean_ms"] for key, stats in timing.items()}
    metrics = {k: quality(r) for k, r in ranks.items()}
    pairs = {entry["kind"]: contrast(entry["selection"], ranks, costs, boot,
                                    protocol["primary_level"] if entry["kind"] == "informed" else .95)
             for entry in selection["budgets"]}
    if "correction" in selection:
        pairs["correction"] = contrast(selection["correction"], ranks, costs, boot, protocol["primary_level"])
    if pairs.get("informed"):
        informed = pairs["informed"]["candidate"]
        extra_refs = {"common_ceiling": selection["budget_rule"]}
        if pairs.get("age"):
            extra_refs["age_only"] = pairs["age"]["candidate"]
        if pairs["informed"].get("mixture"):
            extra_refs["upper_mixture_endpoint"] = pairs["informed"]["mixture"][1]
        pairs["supplementary"] = {k: {"control": name, "control_ms": costs[name],
                                        "paired": boot.difference(terms(ranks[informed]), terms(ranks[name]))}
                                  for k, name in extra_refs.items()}
    relative = {k: boot.difference(terms(r), terms(ranks["always"])) for k, r in ranks.items() if k != "always"}
    return {"summary": summary_rows(cases, metrics, timing), "timings": timing, "comparisons": pairs,
            "versus_fresh": relative, "candidate_sets": more}, ranks, cases


@torch.inference_mode()
def evaluate(inputs, protocol, commit):
    start_time = time.monotonic()
    cfg = protocol["config"]
    torch.set_num_threads(4)
    stream, prefix, organic = event_data(LOCAL / "dataset", protocol, commit)
    req, targets = stream["target_request"], stream["targets"]
    users = stream["users"][req]
    boot = Paired(users, cfg["bootstrap_repeats"], cfg["bootstrap_seed"])
    base = load_student((inputs / protocol["long_checkpoint"]).parent, "cpu")[0]
    state = state_digest(base)
    rankers = frozen_rankers()
    lookup = Lookup.from_train(inputs / cfg["catalog"])
    vectors, raw_lists = encode_lists(base, stream["queries"], 128)
    lists = raw_lists - 2
    print("Computed frozen CE1k rankings", flush=True)
    ce, ce_ranks, cases = frozen_system("ce1k", stream, lists, prefix, lookup, rankers, base, protocol, boot)
    history_lists = history_rankings(stream["queries"], lookup)
    print("Computed frozen H11 rankings", flush=True)
    history, h_ranks, _ = frozen_system("history", stream, history_lists, prefix, lookup, rankers, None, protocol, boot)
    primary = {"H11_minus_fresh_CE1k": boot.difference(terms(h_ranks["always"]), terms(ce_ranks["always"]),
                                                       protocol["primary_level"])}
    for system, result in [("ce1k", ce), ("history", history)]:
        row = result["comparisons"]["informed"]
        primary[system + "_informed_minus_simple"] = None if not row else row.get("minus_simple")
    if protocol["include_cache_ranker"]:
        primary["H10_minus_simple"] = ce["comparisons"]["correction"]["minus_simple"]
    secondary = {}
    for k in ("H10", "H12"):
        if k in ce_ranks:
            secondary[k+"_minus_H11"] = boot.difference(terms(ce_ranks[k]), terms(h_ranks["always"]))
    if protocol["include_short_transfer"]:
        case = next(c for c in cases if c["name"] == "events_10")
        short_rank, times = score_short(stream, vectors, lists, base, lookup, case["refs"], case["flags"],
                                        cfg["benchmark_seed"])
        ce_ranks["H9"] = short_rank
        secondary["short_transfer"] = {"quality": quality(short_rank), "timings": times,
                                       "minus_cache": boot.difference(terms(short_rank), terms(ce_ranks["events_10"])),
                                       "minus_fresh": boot.difference(terms(short_rank), terms(ce_ranks["always"]))}
    chosen = {"CE1k": ce_ranks["always"], "H11": h_ranks["always"], "H12": ce_ranks["H12"]}
    if "H10" in ce_ranks:
        chosen["H10"] = ce_ranks["H10"]
    groups = secondary_groups(stream, organic, chosen)
    if state_digest(base) != state or verify(inputs)[1] != commit:
        raise ValueError("Evaluation inputs changed during replay")
    result = {"freeze_commit": commit, "protocol_sha256": checksum(SOURCE / "protocol.json"),
              "selected_users": cfg["users"], "users_active": len(np.unique(stream["users"])),
              "users_with_target": len(np.unique(users)), "requests": len(stream["queries"]),
              "targets": len(targets), "candidate_items": protocol["candidates"],
              "primary": primary, "secondary": secondary, "systems": {"ce1k": ce, "history": history},
              "groups": groups, "verified_intervals": boot.checked, "no_refit_or_retuning": True,
              "duration_seconds": time.monotonic()-start_time, "torch": torch.__version__, **memory("cpu")}
    folder = LOCAL / "evaluation"
    folder.mkdir()
    np.savez_compressed(folder / "ranks.npz", users=users, event_ids=stream["target_event_ids"],
                        **{"ce1k/"+k: v for k, v in ce_ranks.items()}, **{"history/"+k: v for k, v in h_ranks.items()})
    result["ranks_sha256"] = checksum(folder / "ranks.npz")
    write(SOURCE / "results.json", result)
    print("Completed independent evaluation", len(targets), "targets", boot.checked, "intervals", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    args = parser.parse_args()
    if (LOCAL / "evaluation").exists() or (SOURCE / "results.json").exists():
        raise FileExistsError("Independent evaluation has already run")
    protocol, commit = verify(args.inputs)
    evaluate(args.inputs, protocol, commit)


if __name__ == "__main__":
    main()
