#!/usr/bin/env python3
"""Replay every PV request with actual per-user lists and forward-only activity queues."""

import argparse
import math
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch

from blend_sasrec import checksum
from cache_informed_controller import (DAY, PV_START, CacheFeatures, HistoryRanker, _discount,
                                       activity_prefix, history_rankings, substream)
from cache_ranker import Lookup, REPORT, load_development, read
from distill_sasrec import load_student
from evaluate_cache_informed import RESULTS, TEMP, controllers_for
from evaluate_cache_ranker import frozen_rankers
from list_cache import canonical_topk
from refresh_controller import HistoryFeatures, make_predictor, rollout
from replay_sasrec import quality
from replay_sasrec_policies import schedule
from run_sasrec import ROOT, state_digest, write


class Activity:
    """Track only events from the past hour and day for the current decision."""

    def __init__(self, prefix):
        self.hours = defaultdict(deque)
        self.days = defaultdict(deque)
        users, times = prefix
        for j in np.argsort(times, kind="stable"):
            self.add(int(users[j]), int(times[j]), 1)

    def add(self, user, timestamp, count):
        for queue in (self.hours[user], self.days[user]):
            queue.extend([timestamp] * count)

    def counts(self, user, timestamp):
        hour, day = self.hours[user], self.days[user]
        while hour and hour[0] < timestamp - 3600:
            hour.popleft()
        while day and day[0] < timestamp - DAY:
            day.popleft()
        return len(hour), len(day)


def features(clock, stream, i, previous, cache, lookup=None):
    """Use only the last saved ranking and observations before the current group."""
    t, user = int(stream["timestamp"][i]), int(stream["users"][i])
    h, d = clock.counts(user, t)
    age = math.log1p(t - int(stream["timestamp"][previous]))
    count = int(stream["history"][i])
    changes = math.log1p(count - int(stream["history"][previous]))
    base = [changes, age, math.log1p(h), math.log1p(d), math.log1p(t-int(stream["last_input_timestamp"][i])),
            math.log1p(count), changes*math.log1p(d), age*math.log1p(d)]
    if lookup is not None:
        x = stream["queries"][i].tolist()
        last, penultimate = x[-1], x[-2]
        past = x[:-1]
        repeated = past.count(last) if last >= 2 else 0
        successor = x[-1-past[::-1].index(last)] if repeated else 0
        mode, total = int(lookup.ids[last, 0]), int(lookup.totals[last])
        items = cache.tolist()
        base += [math.log1p(repeated), float(last >= 2 and last == penultimate), math.log1p(total),
                 int(lookup.counts[last, 0])/max(total, 1), _discount(items, last), _discount(items, penultimate),
                 _discount(items, successor), _discount(items, mode),
                 float(last >= 2 and last == stream["queries"][previous, -1]), float(last >= 2 and last-2 in items)]
    return np.array(base, dtype=float)


def check_clock(stream, prefix, lookup):
    # The reference implementation uses binary search with left-closed, right-open intervals.
    clock = Activity(prefix)
    fixed = np.broadcast_to(np.arange(100, dtype=np.int32), (len(stream["users"]), 100))
    reference = CacheFeatures(stream, *prefix, lookup, fixed)
    last = {}
    checks = 0
    for i, (user, t, count) in enumerate(zip(stream["users"], stream["timestamp"], stream["group_size"])):
        if user in last and i % 97 == 0:
            row = features(clock, stream, i, last[user], fixed[i], lookup)
            np.testing.assert_allclose(row, reference.row(i, last[user]), rtol=0, atol=1e-12)
            checks += 1
        last[user] = i
        clock.add(int(user), int(t), int(count))
    return checks


class Service:
    def __init__(self, name, stream, fresh, prefix, lookup, controllers, thresholds):
        self.name, self.stream, self.fresh = name, stream, fresh
        self.cache = {}
        self.decide = None
        if name in thresholds:
            kind = name.split("/")[0]
            self.clock = Activity(prefix)
            self.decide = make_predictor(controllers[kind])
            self.threshold = thresholds[name]
            self.lookup = lookup if kind == "informed" else None
        elif name not in ("always", "events_3", "time_240"):
            raise ValueError(f"Unexpected schedule {name}")

    def serve(self, i):
        s = self.stream
        u, t = int(s["users"][i]), int(s["timestamp"][i])
        old = self.cache.get(u)
        if old is None or self.name == "always":
            update = True
        elif self.decide:
            row = features(self.clock, s, i, old[0], old[1], self.lookup)
            update = self.decide(row) > self.threshold
        elif self.name == "events_3":
            update = int(s["history"][i]) - int(s["history"][old[0]]) >= 3
        else:
            update = t - int(s["timestamp"][old[0]]) >= 240
        if update:
            self.cache[u] = (i, self.fresh(i))
        result = self.cache[u][1].copy()
        if self.decide:
            self.clock.add(u, t, int(s["group_size"][i]))
        return result, update


def timings(ns, flags):
    ms = ns / 1e6
    return {"mean_ms": float(ms.mean()), "median_ms": float(np.median(ms)),
            "p95_ms": float(np.quantile(ms, .95)), "p99_ms": float(np.quantile(ms, .99)),
            "refresh_ms": float(ms[flags].mean()), "hit_ms": float(ms[~flags].mean()) if (~flags).any() else None,
            "refreshes": int(flags.sum()), "refresh_fraction": float(flags.mean())}


def check_trace(result, path, stream, prefix, lookup, lists, policies):
    """Compare every online action and target with a separate offline rollout after timing."""
    system = result["system"]
    if checksum(path) != result["trace_sha256"]:
        raise ValueError("Service trace changed")
    models, thresholds, _ = controllers_for(system)
    rules = {p["name"]: p for p in policies}
    context = {"age": HistoryFeatures(stream, *prefix), "informed": CacheFeatures(stream, *prefix, lookup, lists)}
    with np.load(path) as trace, np.load(TEMP / system / "policy_valid.npz") as reference:
        for name, row in result["paths"].items():
            if name in rules:
                _, flags = schedule(stream, rules[name], int(stream["users"].max()) + 1)
            else:
                kind = name.split("/")[0]
                _, flags, _ = rollout(stream, context[kind], models[kind], thresholds[name])
            online = trace[name + "/flags"]
            np.testing.assert_array_equal(online, flags)
            measured = timings(trace[name + "/ns"], online)
            if measured != {k: row[k] for k in measured}:
                raise ValueError("Trace and summary timings disagree")
            ranks = np.minimum(trace[name + "/ranks"], 101)
            target = np.minimum(reference[name], 101)
            row.update(action_mismatches=int((online != flags).sum()),
                       rank_mismatches_through_100=int((ranks != target).sum()),
                       max_rank_change_through_100=int(np.abs(ranks - target).max()))


@torch.inference_mode()
def measure(system, stream, prefix, lookup, base, output):
    models, thresholds, _ = controllers_for(system)
    selection = read(RESULTS / system / "selection.json")
    metadata = read(RESULTS / system / "policy-valid.json")
    if checksum(RESULTS / system / "selection.json") != metadata["selection_sha256"]:
        raise ValueError("Thresholds changed")
    path = TEMP / system / "policy_valid.npz"
    if checksum(path) != metadata["ranks_sha256"]:
        raise ValueError("Reference ranks changed")
    reference = dict(np.load(path))
    np.testing.assert_array_equal(reference["event_ids"], stream["target_event_ids"])
    names = ["always", "events_3", "time_240"] + [row["selection"]["candidate"]
             for row in selection["budgets"] if row["fraction"] == .5]
    inputs = torch.as_tensor(stream["queries"], dtype=torch.long)
    ranker = HistoryRanker(lookup, frozen_rankers()["history"])

    def fresh(i):
        if system == "history":
            return ranker(stream["queries"][i:i+1])[0]
        vector = base(inputs[i:i+1])
        return canonical_topk(vector @ base.item.weight[2:].T)[0].astype(np.int32)

    n = len(inputs)
    for name in names:
        warm = Service(name, stream, fresh, prefix, lookup, models, thresholds)
        for i in range(64):
            warm.serve(i)
    services = {k: Service(k, stream, fresh, prefix, lookup, models, thresholds) for k in names}
    durations = {k: np.empty(n, dtype=np.int64) for k in names}
    flags = {k: np.empty(n, dtype=bool) for k in names}
    # Compute metrics after timing so that no target can reach the decision path.
    returned = {k: np.empty((n, 100), dtype=np.int32) for k in names}
    rng = np.random.default_rng(42)
    for begin in range(0, n, 256):
        for key in rng.permutation(names).tolist():
            service = services[key]
            for i in range(begin, min(n, begin+256)):
                start = time.perf_counter_ns()
                result, update = service.serve(i)
                durations[key][i] = time.perf_counter_ns()-start
                returned[key][i] = result
                flags[key][i] = update
        if begin % (256*50) == 0:
            print(system, min(n, begin+256), "/", n, flush=True)
    stats = {}
    current = {}
    for key in names:
        target = stream["targets"]
        hit = returned[key][stream["target_request"]] == (target.astype(np.int64)-2)[:, None]
        rank = np.where(hit.any(1), hit.argmax(1)+1, 1000000).astype(np.int32)
        current[key] = rank
        expected = reference[key]
        previous = next(r for r in metadata["summary"] if r["name"] == key)
        stats[key] = {**timings(durations[key], flags[key]), "quality": quality(rank),
                      "sampled_mean_ms": previous["cost"]["estimated_ms_per_request"],
                      "difference_in_refresh_count": int(flags[key].sum()-round(n*previous["refresh_fraction"])),
                      "top10_contribution_differences": int((np.minimum(rank, 11) != np.minimum(expected, 11)).sum()),
                      "recall_contribution_differences": int(((rank <= 100) != (expected <= 100)).sum())}
    path = output / f"{system}.npz"
    np.savez_compressed(path, **{k+"/ns": v for k,v in durations.items()}, **{k+"/flags": v for k,v in flags.items()},
                        **{k+"/ranks": v for k,v in current.items()})
    return {"paths": stats, "trace_sha256": checksum(path), "selection_sha256": metadata["selection_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/continuous-service")
    parser.add_argument("--report", type=Path, default=REPORT / "continuous-service")
    args = parser.parse_args()
    if args.report.exists() or args.output.exists():
        parser.error("Choose unused output directories")
    torch.set_num_threads(4)
    raw, policies, data, proof = load_development(args.inputs)
    stream, subset, _ = substream(raw, PV_START, PV_START+7*DAY)
    prefix = activity_prefix(raw, data, PV_START)
    lookup = Lookup.from_train(data)
    ck = args.inputs / proof["config"]["checkpoint"]
    if checksum(ck) != proof["checkpoint_sha256"]:
        raise ValueError("Encoder changed")
    model = load_student(ck.parent, "cpu")[0]
    state = state_digest(model)
    clock_checks = check_clock(stream, prefix, lookup)
    args.output.mkdir(parents=True)
    for system in ("history", "ce1k"):
        result = measure(system, stream, prefix, lookup, model, args.output)
        result.update(system=system, requests=len(stream["users"]), targets=len(stream["targets"]),
                      users=len(np.unique(stream["users"])), queries_sha256=proof["replay_sha256"],
                      clock_checks=clock_checks, split="policy_valid", timing="CPU B=1 live user caches, FP32",
                      blocks=math.ceil(len(stream["users"])/256), warmup=64, threads=4, seed=42)
        if state_digest(model) != state:
            raise ValueError("Frozen weights changed")
        write(args.report / f"{system}.json", result)
        print(system, result["paths"], flush=True)
    for system in ("history", "ce1k"):
        path = args.report / f"{system}.json"
        result = read(path)
        lists = raw["lists"][subset] if system == "ce1k" else history_rankings(stream["queries"], lookup)
        check_trace(result, args.output / f"{system}.npz", stream, prefix, lookup, lists, policies)
        write(path, result)


if __name__ == "__main__":
    main()
