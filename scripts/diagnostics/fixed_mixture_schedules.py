#!/usr/bin/env python3
"""Compare causal long-branch refresh decisions with one fixed two-encoder mixture on the pilot."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blend_sasrec import checksum, normalize_scores
from cache_informed_controller import (CONFIG, EXTRA, FEATURES, CacheFeatures, activity_prefix,
                                       substream, threshold_candidates)
from cache_ranker import FIT_END, PV_END, PV_START, REPORT, SPLIT_START, TUNE_START, Lookup, read
from continuous_service import Activity, features, timings
from distill_sasrec import load_student
from evaluate_cache_informed import Paired
from list_cache import canonical_topk
from matched_refresh_blocks import (SLOTS, allocate, cached_score, complete_blocks, keep_columns, quota_check)
from mlp_refresh_controller import fit_mlp
from profile_sasrec_hybrid import Serving
from refresh_controller import make_predictor, training_examples
from replay_encoder_pairs import terms
from replay_hybrid_lags import PILOT, fresh_weight, pilot_ranks, same_contributions, score
from replay_hybrid_sasrec import naive_ranks, pair_keys
from replay_sasrec import quality
from replay_sasrec_policies import schedule
from run_sasrec import ROOT, state_digest, write

GROUPS = ("age", "all")
CONTROLS = ("always", "never", "hybrid_2_300")


def setup(inputs, phase):
    source, recorded = read(PILOT / "selection.json"), read(PILOT / "results.json")
    cfg = source["config"]
    if (checksum(PILOT / "selection.json") != recorded["selection_sha256"] or source["sources"] != recorded["sources"]
            or fresh_weight(source) != .4 or cfg["splits"] != ["controller_train", "policy_valid"]):
        raise ValueError("Unexpected pilot selection")
    reference = inputs / cfg["reference_replay"]
    if (checksum(reference / "replay.npz") != cfg["reference_ranks_sha256"]
            or checksum(reference / "results.json") != cfg["reference_results_sha256"]):
        raise ValueError("Pilot replay changed")
    old = read(reference / "results.json")
    data = inputs / old["config"]["data"]
    for path, digest in old["used_data_files_sha256"].items():
        if checksum(data / path) != digest:
            raise ValueError("Pilot data changed")
    if checksum(data / "manifest.json") != old["data_manifest_sha256"]:
        raise ValueError("Pilot manifest changed")
    models, configs = {}, {}
    for key, info in source["sources"].items():
        folder = inputs / info["run"] / "train-mps"
        if checksum(folder / "best.pt") != info["checkpoint_sha256"]:
            raise ValueError("Encoder changed")
        models[key], configs[key] = load_student(folder, "cpu")
        if state_digest(models[key]) != recorded["frozen_state_sha256"][key]:
            raise ValueError("Loaded weights differ from the original pilot")
    with np.load(reference / "replay.npz") as original:
        stream = {k: original[k] for k in ("users", "timestamp", "queries", "group_size", "history",
                                            "last_input_timestamp", "target_request", "targets", "target_event_ids",
                                            "split_idx")}
        if phase == "tune":
            stream["refs"] = original["refs"]
    if (not np.array_equal(stream["split_idx"], 1 + (stream["timestamp"] >= PV_START))
            or np.any(stream["timestamp"] < SPLIT_START) or np.any(stream["timestamp"] >= PV_END)
            or np.any(stream["last_input_timestamp"] >= stream["timestamp"])):
        raise ValueError("Unexpected split or history cutoff")
    return cfg, old["policies"], data, models, configs, stream


def labels(inputs, raw, stream, width, alpha):
    rel = "data/runs/sasrec-256-hybrid-ce/controller_train-mixtures.npz"
    digest = read(PILOT / "verification.json")["local_rank_artifacts_sha256"][rel]
    if checksum(inputs / rel) != digest:
        raise ValueError("Archived training labels changed")
    n = len(stream["users"])
    refs = raw["refs"][:, :n]
    q = stream["target_request"]
    if (refs.shape != (100, n) or not np.array_equal(refs[0], np.arange(n)) or np.any(refs > np.arange(n))
            or np.any(refs < 0) or not np.array_equal(stream["users"][refs], np.tile(stream["users"], (100, 1)))):
        raise ValueError("Noncausal training cache")
    keys, inverse = pair_keys(refs[:, q], q, stream["targets"], len(raw["users"]), width)
    with np.load(inputs / rel) as saved:
        idx, = np.flatnonzero(saved["alphas"] == alpha)
        np.testing.assert_array_equal(saved["keys"], keys)
        np.testing.assert_array_equal(saved["inverse"], inverse.reshape(100, -1))
        ranks = saved["ranks"][idx][inverse].reshape(100, -1)
    if np.any(ranks < 1):
        raise ValueError("Incomplete fixed-weight training ranks")
    return ranks, refs, digest


@torch.inference_mode()
def fresh_lists(models, queries, alpha):
    result = np.empty((len(queries), 100), dtype=np.int32)
    for begin in range(0, len(queries), 128):
        part = slice(begin, begin + 128)
        inputs = torch.as_tensor(queries[part], dtype=torch.long)
        values = []
        for role, x in (("long", inputs), ("recent", inputs[:, -2:])):
            model = models[role]
            scores = model(x) @ model.item.weight[2:].T
            normalize_scores(scores)
            values.append(scores)
        result[part] = canonical_topk((1-alpha)*values[0] + alpha*values[1])
        if begin % 12800 == 0:
            print("CT lists", min(len(queries), begin+128), "/", len(queries), flush=True)
    return result


def quota_curves(stream, lookup, lists, prefix, models, cfg, candidates, folder):
    allowed = complete_blocks(stream["users"])
    take = allowed[stream["target_request"]]
    inputs = CacheFeatures(stream, *prefix, lookup, lists)
    records, refs = [], []
    def add(group, spec, decision):
        ref, action = decision
        count = quota_check(stream["users"], action, allowed)
        records.append(dict(spec, group=group, updates=count))
        refs.append(ref[stream["target_request"]])
    for j,key in enumerate(SLOTS):
        add("fixed", {"name": key, "quantile": j}, allocate(stream["users"], position=j))
    for group in GROUPS:
        fn = cached_score(inputs, group, read(folder / f"{group}.json"))
        for choice in candidates[group]:
            add(group, choice, allocate(stream["users"], fn, choice["threshold"]))
    fresh = stream["target_request"]
    matrix = np.vstack((fresh, refs))
    ranking, info = score(models, stream["queries"], matrix, stream["targets"], .4, "cpu", 128, cfg["epsilon"])
    for row, rank in zip(records, ranking[1:], strict=True):
        row["quality"] = quality(rank[take])
    chosen = {}
    for group in ("fixed", *GROUPS):
        options = [r for r in records if r["group"] == group]
        chosen[group] = min(options, key=lambda x:(-x["quality"]["ndcg@10"], -x["quality"]["recall@100"], x["quantile"]))
    return {"chosen": chosen, "curves": records, "unique_scoring": info, "targets": int(take.sum()),
            "requests": int(allowed.sum()), "fresh": quality(ranking[0, take])}


def tune(inputs, folder):
    cfg, _, data, models, _, raw = setup(inputs, "tune")
    stream, _, _ = substream(raw, SPLIT_START, PV_START)
    ranks, refs, digest = labels(inputs, raw, stream, models["long"].item.num_embeddings, .4)
    print("CT archived ranks", ranks.shape, flush=True)
    lists = fresh_lists(models, stream["queries"], .4)
    lookup = Lookup.from_train(data)
    combined = CacheFeatures(stream, *activity_prefix(raw, data, SPLIT_START), lookup, lists)
    parts = []
    for lo, hi in ((SPLIT_START, FIT_END), (FIT_END, TUNE_START)):
        mask = (stream["timestamp"] >= lo) & (stream["timestamp"] < hi)
        examples = training_examples(stream, ranks, refs, mask)
        x = combined.matrix(examples["requests"], examples["previous"])
        parts.append((x, examples["gain"], examples["weights"]))
    del refs, ranks
    (x, y, w), (vx, vy, vw) = parts
    candidates, training = {}, {}
    for group in GROUPS:
        active = keep_columns(group)
        model, curve = fit_mlp(x*active, y, w, vx*active, vy, vw, dict(CONFIG, feature_names=FEATURES+EXTRA))
        write(folder / f"{group}.json", model)
        candidates[group] = threshold_candidates(model, x*active, w)
        training[group] = {"curve": curve, "sha256": checksum(folder / f"{group}.json")}
    tuning, subset, _ = substream(stream, TUNE_START, PV_START)
    result = quota_curves(tuning, lookup, lists[subset], activity_prefix(raw, data, TUNE_START),
                          models, cfg, candidates, folder)
    result.update(alpha=.4, training=training, training_arrays_sha256=digest, fit_contexts=len(x),
                  early_contexts=len(vx), reference_sha256=cfg["reference_ranks_sha256"])
    write(folder / "selection.json", result)
    print("CT selection", result["chosen"], flush=True)


class FixedMixture:
    """Reuse only the long vector for scoring. Cache the last fresh list for features if needed."""

    def __init__(self, base, stream, prefix, lookup, selection, weights, name):
        self.base = base
        self.stream = stream
        self.cache = {}
        self.counts = {}
        self.used = {}
        self.lookup = lookup
        self.key = name
        self.alpha = selection["alpha"]
        if name in GROUPS:
            self.threshold = selection["chosen"][name]["threshold"]
            self.predict = make_predictor(weights[name])
            self.clock = Activity(prefix)
        elif name == "fixed":
            self.slot = SLOTS.index(selection["chosen"]["fixed"]["name"])
        elif name not in CONTROLS:
            raise ValueError(f"Unknown policy: {name}")

    def serve(self, i):
        stream = self.stream
        u = int(stream["users"][i])
        previous = self.cache.get(u)
        count = self.counts.get(u, 0)
        if previous is None or self.key == "always":
            refresh = True
        elif self.key == "never":
            refresh = False
        elif self.key == "hybrid_2_300":
            j = previous[0]
            refresh = (int(stream["history"][i])-int(stream["history"][j]) >= 2
                       or int(stream["timestamp"][i])-int(stream["timestamp"][j]) >= 300)
        else:
            slot = (count-1) % 3
            if self.key == "fixed":
                refresh = slot == self.slot
            else:
                if slot == 0:
                    self.used[u] = False
                if self.used[u]:
                    refresh = False
                elif slot == 2:
                    refresh = True
                else:
                    args = self.clock, stream, i, previous[0], previous[2]
                    if self.key == "all":
                        row = features(*args, self.lookup)
                    else:
                        row = np.zeros(18)
                        row[:len(FEATURES)] = features(*args)
                    refresh = self.predict(row) > self.threshold
                if refresh:
                    self.used[u] = True
        # The short vector and combined full-catalog scores are computed on every request.
        vector = np.empty((1, 64), dtype=np.float32) if previous is None else previous[1]
        scores = self.base.scores(stream["queries"][i:i+1], vector, refresh, self.alpha)
        result = canonical_topk(scores)[0].astype(np.int32)
        if refresh:
            self.cache[u] = (i, vector, result.copy() if self.key == "all" else None)
        if self.key in GROUPS:
            self.clock.add(u, int(stream["timestamp"][i]), int(stream["group_size"][i]))
        if self.key not in CONTROLS:
            self.counts[u] = count+1
        return result, bool(refresh), self.cache[u][0]


@torch.inference_mode()
def live(base, stream, prefix, lookup, selection, weights, output):
    names = (*CONTROLS, "fixed", *GROUPS)
    n = len(stream["users"])
    constructor = lambda key: FixedMixture(base, stream, prefix, lookup, selection, weights, key)
    for name in names:
        warm = constructor(name)
        for i in range(64):
            warm.serve(i)
    services = {k: constructor(k) for k in names}
    rows = {k: np.empty((n, 100), dtype=np.int32) for k in names}
    actions = {k: np.empty(n, dtype=bool) for k in names}
    duration = {k: np.empty(n, dtype=np.int64) for k in names}
    refs = {k: np.empty(n, dtype=np.int32) for k in names}
    rng = np.random.default_rng(42)
    for begin in range(0, n, 256):
        for key in rng.permutation(names).tolist():
            service = services[key]
            for i in range(begin, min(n, begin+256)):
                t = time.perf_counter_ns()
                result, refresh, j = service.serve(i)
                duration[key][i] = time.perf_counter_ns()-t
                rows[key][i] = result
                actions[key][i] = refresh
                refs[key][i] = j
        if begin % 2560 == 0:
            print("service", min(begin+256,n), "/", n, flush=True)
    output.mkdir(parents=True)
    trace = {k+"/"+field: data[k] for field, data in
             (("returned", rows), ("actions", actions), ("ns", duration), ("refs", refs)) for k in names}
    np.savez_compressed(output / "trace.npz", **trace)
    return rows, actions, duration, refs


def verify_service(stream, policies, prefix, lookup, selection, weights, rows, actions, refs):
    reference = CacheFeatures(stream, *prefix, lookup, rows["always"])
    users = stream["users"]
    checks = {}
    for key in rows:
        if key in CONTROLS:
            policy, = [v for v in policies if v["name"] == key]
            before, update = schedule(stream, policy, int(users.max())+1)
        elif key == "fixed":
            before, update = allocate(users, position=SLOTS.index(selection["chosen"]["fixed"]["name"]))
        else:
            fn = cached_score(reference, key, weights[key])
            before, update = allocate(users, fn, selection["chosen"][key]["threshold"])
        np.testing.assert_array_equal(before, refs[key])
        np.testing.assert_array_equal(update, actions[key])
        np.testing.assert_array_equal(rows[key][update], rows["always"][update])
        if np.any(np.diff(np.sort(rows[key],axis=1),axis=1) <= 0):
            raise ValueError("Nonunique list")
        changed = np.any(rows[key] != rows[key][before], axis=1)
        checks[key] = {"hits_with_different_output": int((changed & ~update).sum()),
                       "hits": int((~update).sum()), "verified_actions": len(update)}
    return checks


def validate(inputs, folder, output):
    from cached_candidates import ranks_from_list
    path = folder / "selection.json"
    frozen = checksum(path)
    selection = read(path)
    cfg, policies, data, models, configs, raw = setup(inputs, "validate")
    if selection["reference_sha256"] != cfg["reference_ranks_sha256"] or selection["alpha"] != .4:
        raise ValueError("The fixed-weight protocol changed")
    weights = {}
    for group in GROUPS:
        model = folder / f"{group}.json"
        if checksum(model) != selection["training"][group]["sha256"]:
            raise ValueError("Frozen weights changed")
        weights[group] = read(model)
    stream, _, _ = substream(raw, PV_START, PV_END)
    expected, recent, _ = pilot_ranks(inputs, cfg, stream["target_event_ids"])
    prefix = activity_prefix(raw, data, PV_START)
    lookup = Lookup.from_train(data)
    base = Serving(models, configs, "cpu", recent_input_length=2)
    rows, flags, duration, refs = live(base, stream, prefix, lookup, selection, weights, output)
    checks = verify_service(stream, policies, prefix, lookup, selection, weights, rows, flags, refs)
    req, labels = stream["target_request"], stream["targets"]
    users = stream["users"][req]
    matched = complete_blocks(stream["users"])
    take = matched[req]
    ranks, metrics = {}, {}
    for name, result in rows.items():
        rank = ranks_from_list(result+2, req, labels)
        ranks[name] = rank
        if name not in CONTROLS:
            quota_check(stream["users"], flags[name], matched)
        metrics[name] = {"complete": quality(rank[take]), "all": quality(rank),
                         "matched_updates": int((flags[name]&matched).sum()), "time": timings(duration[name], flags[name])}
    if not same_contributions(ranks["always"], expected):
        raise ValueError("Fresh contributions failed the pilot check")
    keys = list(rows)
    rng = np.random.default_rng(42)
    ix = rng.integers(0, len(req), size=(len(keys), 64))
    for k,j in zip(keys, ix, strict=True):
        direct = naive_ranks(models, configs, stream["queries"], refs[k][req[j]], req[j], labels[j],
                             np.full(len(j), .4), "cpu", cfg["epsilon"])
        if not same_contributions(ranks[k][j], direct):
            raise ValueError("Padded-input oracle failed")
    condition = Paired(users[take],repeats=10000)
    full = Paired(users,repeats=10000)
    comparisons = {k: condition.difference(terms(ranks["all"][take]), terms(ranks[k][take]), .975)
                   for k in ("age","fixed")}
    secondary = {k: full.difference(terms(v), terms(ranks["always"])) for k,v in ranks.items() if k != "always"}
    if checksum(path) != frozen:
        raise ValueError("The selection changed during evaluation")
    np.savez_compressed(output / "ranks.npz", users=users, event_ids=stream["target_event_ids"],
                        included=take, recent=recent, **ranks)
    result = {"split":"policy_valid", "alpha":.4, "requests":len(matched), "targets":len(users),
              "users":len(np.unique(stream["users"])), "target_users":len(np.unique(users)),
              "matched_requests":int(matched.sum()), "matched_targets":int(take.sum()),
              "matched_users":len(np.unique(users[take])), "chosen":selection["chosen"],
              "paths":metrics, "extended_minus":comparisons, "minus_always":secondary,
              "verification":checks, "fresh_contributions_matched":len(expected), "padded_oracle":int(ix.size),
              "selection_sha256":frozen, "trace_sha256":checksum(output / "trace.npz"),
              "ranks_sha256":checksum(output / "ranks.npz"), "bootstrap_draws":10000, "seed":42,
              "block":256,"warmup":64,"threads":4}
    write(folder / "policy-valid.json", result)
    print("Fixed mixture: all integrity checks passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("tune", "validate"))
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--folder", type=Path, default=REPORT / "fixed-mixture-schedules")
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/fixed-mixture-schedules")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.phase == "tune":
        if args.folder.exists():
            parser.error("Choose an unused tuning folder")
        tune(args.inputs, args.folder)
    else:
        if args.output.exists() or (args.folder / "policy-valid.json").exists():
            parser.error("Choose unused validation outputs")
        validate(args.inputs, args.folder, args.output)


if __name__ == "__main__":
    main()
