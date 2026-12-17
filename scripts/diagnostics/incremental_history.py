#!/usr/bin/env python3
"""Compare full and rolling representations for H11 on chronological validation histories."""

import argparse
import ctypes
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blend_sasrec import checksum
from cache_ranker import (PV_START, REPORT, Lookup, candidate_features, load_development, predictor, read)
from cached_candidates import top_list
from evaluate_cache_ranker import frozen_rankers
from history_candidates import HistoryCandidates
from run_sasrec import ROOT, memory, write

SOURCE = Path(__file__).with_name("history_votes.cpp")
MODES = {"rebuild": 0, "rolling": 1, "guarded": 2, "canonical_ties": 3}
SEED = 42


def compile_kernel(directory):
    system = platform.system()
    library = Path(directory) / "votes.so"
    compiler = os.environ.get("CXX", "c++")
    subprocess.run([compiler, "-std=c++17", "-O3", "-fPIC", "-ffp-contract=off", "-Wall", "-Wextra",
                    "-dynamiclib" if system == "Darwin" else "-shared", str(SOURCE), "-o", str(library)], check=True)
    lib = ctypes.CDLL(str(library))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.vote_create.argtypes = [integer, integer, integer, ptr, ptr, ptr, ptr, ptr]
    lib.vote_create.restype = ptr
    lib.vote_steps.argtypes = [ptr, ptr, ptr, ptr, integer, integer, ptr]
    lib.vote_steps.restype = integer
    lib.vote_stats.argtypes = [ptr, ptr]
    lib.vote_stats.restype = None
    lib.vote_close.argtypes = [ptr]
    lib.vote_close.restype = None
    return lib


class VoteReplay:
    """Hold all C-contiguous inputs for the lifetime of the native state."""

    def __init__(self, library, lookup, users, history, windows, mode):
        self.lib = library
        self.windows = np.ascontiguousarray(windows, dtype=np.int32)
        self.users = np.ascontiguousarray(users, dtype=np.int32)
        self.history = np.ascontiguousarray(history, dtype=np.int64)
        self.ids = np.ascontiguousarray(lookup.ids, dtype=np.int32)
        self.counts = np.ascontiguousarray(lookup.counts, dtype=np.int32)
        self.totals = np.ascontiguousarray(lookup.totals, dtype=np.int32)
        self.popular = np.asarray(HistoryCandidates(lookup).popular, dtype=np.int32)
        self.decay = np.exp2(-np.arange(100) / 10.)
        n, width = len(users), len(self.ids)
        if (self.windows.shape != (n, 50) or self.users.shape != (n,) or self.history.shape != (n,)
                or self.ids.shape != (width, 16) or self.counts.shape != self.ids.shape
                or self.totals.shape != (width,) or self.popular.shape != (100,) or np.any(self.popular >= width)
                or n == 0 or self.users.min() < 0 or self.users.max() >= 1_000_000
                or self.windows.min() < 0 or self.windows.max() >= width
                or self.ids.min() < 0 or self.ids.max() >= width or np.any(self.history < 0)):
            raise ValueError("Invalid history or lookup layout")
        self.output = np.empty((n, 100), dtype=np.int32)
        self.handle = library.vote_create(int(self.users.max())+1, width, MODES[mode], self.ids.ctypes.data,
                                          self.counts.ctypes.data, self.totals.ctypes.data,
                                          self.popular.ctypes.data, self.decay.ctypes.data)
        self.args = (self.handle, self.users.ctypes.data, self.history.ctypes.data, self.windows.ctypes.data)
        self.ptr = self.output.ctypes.data
        self.cursor = 0

    def step(self, end):
        if not self.handle or end < self.cursor or end > len(self.users):
            raise ValueError("Requests must be chronological and within bounds")
        if self.lib.vote_steps(*self.args, self.cursor, end, self.ptr):
            raise ValueError("Invalid state during expiry or candidate selection")
        self.cursor = end

    def finish(self):
        if not self.handle:
            raise ValueError("Closed native state")
        info = np.zeros(9, dtype=np.int64)
        self.lib.vote_stats(self.handle, info.ctypes.data)
        self.lib.vote_close(self.handle)
        self.handle = None
        return dict(zip(["rebuilds", "incremental", "tie_rebuilds", "active_entries_sum", "largest_active_state",
                         "entry_bytes", "state_object_bytes", "final_allocated_bytes_active_users", "canonical_rescores"], info.tolist()))


def final_lists(base, windows, lookup, predict):
    zero = np.zeros(len(base), dtype=np.int64)
    ids, features, _, _ = candidate_features(lookup, base, windows, zero, zero)
    return top_list(ids, predict(features))


def same_result(a, b):
    return {"different_order": int(np.any(a != b, axis=1).sum()),
            "different_top10": int(np.any(a[:, :10] != b[:, :10], axis=1).sum()),
            "different_membership": int(np.any(np.sort(a) != np.sort(b), axis=1).sum())}


def verify(lib, data, lookup, predict, output):
    users, history, windows = data
    n = len(windows)
    ref = HistoryCandidates(lookup)
    reference = np.empty((n, 100), dtype=np.int32)
    final = np.empty_like(reference)
    for begin in range(0, n, 512):
        sl = slice(begin, begin + 512)
        reference[sl] = np.stack([ref.get(x) for x in windows[sl]])
        final[sl] = final_lists(reference[sl], windows[sl], lookup, predict)
    output.mkdir(parents=True)
    np.save(output / "expected.npy", final)
    checks = {}
    for mode in MODES:
        replay = VoteReplay(lib, lookup, users, history, windows, mode)
        replay.step(n)
        result = replay.finish()
        result["candidates"] = same_result(reference, replay.output)
        different = np.flatnonzero((reference != replay.output).any(1))
        actual = np.empty((len(different), 100), dtype=np.int32)
        for begin in range(0, len(different), 512):
            sl = slice(begin, begin + 512)
            idx = different[sl]
            actual[sl] = final_lists(replay.output[idx], windows[idx], lookup, predict)
        result["recommendations"] = same_result(final[different], actual)
        checks[mode] = result
        print(mode, result, flush=True)
    if checks["rebuild"]["candidates"]["different_order"]:
        raise ValueError("Native full rebuild did not reproduce the original candidate order")
    return checks


def measure(lib, data, lookup, predict, expected, modes, complete):
    users, history, windows = data
    n = len(windows)
    services = {m: VoteReplay(lib, lookup, users, history, windows, m) for m in modes}
    timings = {m: [] for m in modes}
    answers = {m: np.empty_like(expected) for m in modes} if complete else {}
    for m in modes:
        warm = VoteReplay(lib, lookup, users[:64], history[:64], windows[:64], m)
        warm.step(64)
        if complete:
            for j in range(64):
                final_lists(warm.output[j:j+1], windows[j:j+1], lookup, predict)
        warm.finish()
    rng = np.random.default_rng(SEED)
    for begin in range(0, n, 256):
        end = min(begin+256, n)
        for m in rng.permutation(modes).tolist():
            svc = services[m]
            start = time.perf_counter_ns()
            if complete:
                for j in range(begin, end):
                    svc.step(j+1)
                    answers[m][j] = final_lists(svc.output[j:j+1], windows[j:j+1], lookup, predict)[0]
            else:
                svc.step(end)
            timings[m].append((time.perf_counter_ns()-start)/1e6)
    result = {}
    for m in modes:
        info = services[m].finish()
        result[m] = {"mean_ms": sum(timings[m])/n, "blocks": len(timings[m]), "state": info}
        if complete:
            result[m]["versus_original"] = same_result(expected, answers[m])
            result[m]["versus_rebuild"] = same_result(answers["rebuild"], answers[m])
    return result, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["check", "time"])
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/incremental-history")
    parser.add_argument("--report", type=Path, default=REPORT / "incremental-history")
    args = parser.parse_args()
    file = args.report / f"{args.phase}.json"
    if file.exists() or (args.phase == "check" and args.output.exists()):
        parser.error("Choose unused outputs")
    torch.set_num_threads(1)
    stream, _, data, proof = load_development(args.inputs)
    idx = stream["timestamp"] >= PV_START
    inputs = tuple(stream[k][idx] for k in ("users", "history", "queries"))
    lookup = Lookup.from_train(data)
    predict = predictor(frozen_rankers()["history"])
    result = {"requests": int(idx.sum()), "active_users": len(np.unique(inputs[0])), "split": "policy_valid",
              "source_sha256": checksum(SOURCE), "ranking_sha256": checksum(REPORT / "history-ranker/model.json"),
              "replay_sha256": proof["replay_sha256"], "seed": SEED, "platform": platform.machine()}
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_kernel(tmp)
        if args.phase == "check":
            result["modes"] = verify(lib, inputs, lookup, predict, args.output)
            result["expected_sha256"] = checksum(args.output / "expected.npy")
        else:
            checks = read(args.report / "check.json")
            if (any(checks[k] != v for k, v in result.items())
                    or checksum(args.output / "expected.npy") != checks["expected_sha256"]):
                raise ValueError("Verification no longer describes this workload")
            allowed = [m for m in MODES if checks["modes"][m]["recommendations"]["different_order"] == 0]
            if len(allowed) <= 1:
                raise ValueError("No equivalent incremental implementation")
            expected = np.load(args.output / "expected.npy")
            for name in ("retrieval", "complete"):
                values, times = measure(lib, inputs, lookup, predict, expected, allowed, name == "complete")
                write(args.output / f"{name}-blocks.json", times)
                result[name] = values
                print(name, {k: v["mean_ms"] for k, v in values.items()}, flush=True)
    result.update(**memory("cpu"))
    write(file, result)


if __name__ == "__main__":
    main()
