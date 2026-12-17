"""Common serial CPU workload for fixed rules, decision networks and list corrections."""

import hashlib
import time

import numpy as np
import torch

from cache_informed_controller import CacheFeatures, HistoryRanker
from cache_ranker import candidate_features, predictor, select_cost_control
from cached_candidates import top_list
from history_candidates import fill_from_cache
from list_cache import canonical_topk
from refresh_controller import HistoryFeatures, make_predictor
from report_student_maintenance import cost_matched_mixture


def predecessor(stream):
    users, split = stream["users"], stream["split_idx"]
    order = np.lexsort((np.arange(len(users)), split, users))
    before = np.full(len(users), -1, dtype=np.int32)
    a, b = order[:-1], order[1:]
    same = (users[a] == users[b]) & (split[a] == split[b])
    before[b[same]] = a[same]
    return before


def stratified_sample(pool, flags, n, seed):
    rng = np.random.default_rng(seed)
    update = flags[pool]
    k = round(n * update.mean())
    chosen = np.concatenate((rng.choice(pool[update], size=k, replace=True),
                             rng.choice(pool[~update], size=n-k, replace=True)))
    rng.shuffle(chosen)
    return chosen


def grid_cases(policies, refs, flags):
    return [{"name": p["name"], "policy": p, "refs": refs[i], "flags": flags[i]}
            for i, p in enumerate(policies)]


def correction_cases(grid):
    reference = next(c for c in grid if c["name"] == "events_10")
    fresh = next(c for c in grid if c["name"] == "always")
    return [dict(reference, name="H10", correction="cache"),
            dict(fresh, name="H11", correction="history"),
            dict(reference, name="H12", correction="fill")]


def score_key(row):
    return (-row["metrics"]["ndcg@10"], -row["metrics"]["recall@100"],
            row["cost"]["estimated_ms_per_request"], row["name"])


def select_controls(simple_rows, candidate):
    """Choose one cost-feasible simple rule and one expected mixture from CT only."""
    cap = candidate["cost"]["estimated_ms_per_request"]
    return {"candidate": candidate["name"], "cap_ms": cap, "simple": select_cost_control(simple_rows, cap),
            "mixture": cost_matched_mixture(simple_rows, cap)}


def select_budgets(rows, simple_names):
    simple = [row for row in rows if row["name"] in simple_names]
    always, = [r for r in simple if r["name"] == "always"]
    budgets = []
    for fraction in (.25, .50, .75):
        cap = fraction * always["cost"]["estimated_ms_per_request"]
        for kind in ("age", "informed"):
            feasible = [row for row in rows if row["name"].startswith(kind + "/")
                        and row["cost"]["estimated_ms_per_request"] <= cap]
            selection = select_controls(simple, min(feasible, key=score_key)) if feasible else None
            budgets.append({"fraction": fraction, "kind": kind, "selection": selection})
    return budgets


class Workload:
    """The cache at a sampled request contains only the previous refresh, never its future result."""

    def __init__(self, stream, lists, prefix, lookup, rankers, base_model, system, controllers):
        if system not in ("ce1k", "history"):
            raise ValueError(f"Unknown service {system}")
        self.system = system
        self.stream = stream
        self.queries = torch.as_tensor(stream["queries"], dtype=torch.long)
        self.lists = lists
        self.lookup = lookup
        self.base_model = base_model
        self.history = HistoryRanker(lookup, rankers["history"])
        self.predict = {key: predictor(value) for key, value in rankers.items()}
        self.features = {"age": HistoryFeatures(stream, *prefix),
                         "informed": CacheFeatures(stream, *prefix, lookup, lists)}
        self.controllers = {k: make_predictor(v) for k, v in controllers.items()}
        self.previous = predecessor(stream)

    def fresh(self, i):
        if self.system == "history":
            return self.history(self.stream["queries"][i:i+1])[0]
        vector = self.base_model(self.queries[i:i+1])
        return canonical_topk(vector @ self.base_model.item.weight[2:].T)[0].astype(np.int32)

    def operation(self, case, sample):
        stream = self.stream
        prior_request = self.previous[sample]
        prior = np.where(prior_request < 0, -1, case["refs"][prior_request])
        # A first request always overwrites its empty cache before reading any list.
        cache = np.zeros((len(sample), 100), dtype=np.int32)
        available = prior >= 0
        if np.any(available):
            cache[available] = self.lists[prior[available]]
        if (np.any(prior[available] >= sample[available])
                or np.any(stream["users"][sample[available]] != stream["users"][prior[available]])
                or np.any(stream["split_idx"][sample[available]] != stream["split_idx"][prior[available]])):
            raise ValueError("Invalid sampled cache initialization")
        correction = case.get("correction")
        if correction == "history":
            def history_call(j):
                i = sample[j]
                return self.history(stream["queries"][i:i+1])[0]
            return history_call
        kind = case.get("kind")
        if kind is not None:
            decide, threshold = self.controllers[kind], case["threshold"]
            get_row = self.features[kind].row
        else:
            policy = case["policy"]
            always, n, t = policy["family"] == "always", policy["events"], policy["seconds"]
        clock, history = stream["timestamp"], stream["history"]

        def serve(j):
            i, c = sample[j], prior[j]
            if c < 0:
                update = True
            elif kind is not None:
                row = get_row(i, c, cache[j]) if kind == "informed" else get_row(i, c)
                update = decide(row) > threshold
            else:
                update = always or (n > 0 and history[i] - history[c] >= n) or (t > 0 and clock[i] - clock[c] >= t)
            if update != case["flags"][i]:
                raise ValueError(f"Sample disagrees with replay in {case['name']}")
            if update:
                cache[j] = self.fresh(i)
                c = i
            if correction is None:
                return cache[j].copy()
            base, x = cache[j:j+1] + 2, stream["queries"][i:i+1]
            if correction == "fill":
                base = fill_from_cache(base, x)
                elapsed = missed = np.zeros(1, dtype=np.int64)
                predict = self.predict["history"]
            else:
                elapsed, missed = np.array([clock[i] - clock[c]]), np.array([history[i] - history[c]])
                predict = self.predict["cache"]
            ids, features, _, _ = candidate_features(self.lookup, base, x, elapsed, missed)
            return top_list(ids, predict(features))[0] - 2
        return serve

    @torch.inference_mode()
    def measure(self, cases, pool, seed=42, blocks=8, steps=128, warmup=16):
        if len(set(c["name"] for c in cases)) != len(cases):
            raise ValueError("Duplicate benchmark names")
        total = blocks * steps
        functions, report = {}, {}
        # The same rule gets the same indices with or without a correction.
        for case in cases:
            name = case["name"]
            sample = stratified_sample(pool, case["flags"], total, seed)
            # A refresh writes the sampled list. Warm-up must not give a later
            # decision the freshly computed result for that same request.
            prime = self.operation(case, np.resize(sample, warmup))
            for i in range(warmup):
                ids = prime(i)
                if len(np.unique(ids)) != 100 or np.any(ids < 0):
                    raise ValueError("Expected 100 distinct known recommendations")
            functions[name] = self.operation(case, sample)
            report[name] = {"sample_requests": total, "unique_requests": len(np.unique(sample)),
                            "sample_refreshes": int(case["flags"][sample].sum()),
                            "sample_sha256": hashlib.sha256(sample.astype("<i8").tobytes()).hexdigest(),
                            "actual_refresh_fraction": float(case["flags"][pool].mean()), "block_ms": []}
        rng = np.random.default_rng(seed)
        for block in range(blocks):
            for name in rng.permutation(list(functions)).tolist():
                run = functions[name]
                started = time.perf_counter_ns()
                for j in range(block * steps, (block + 1) * steps):
                    run(j)
                report[name]["block_ms"].append((time.perf_counter_ns() - started) / steps / 1e6)
            print(f"{self.system} workload block {block + 1}/{blocks}", flush=True)
        for stats in report.values():
            stats["mean_ms"] = float(np.mean(stats["block_ms"]))
        return report
