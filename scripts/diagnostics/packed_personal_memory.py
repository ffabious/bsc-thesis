#!/usr/bin/env python3
"""Compare packed and Python continuation memories in the original H11 validation service."""

import argparse
import ctypes
import hashlib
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
from cache_informed_controller import HistoryRanker, activity_prefix, substream
from cache_ranker import Lookup, REPORT, load_development, read
from cached_candidates import ranks_from_list
from continuous_service import Service, timings
from evaluate_cache_informed import controllers_for
from evaluate_cache_ranker import frozen_rankers
from personal_continuations import PV_END, PV_START, footprint, initialize, prepare
from run_sasrec import ROOT, write

SOURCE = Path(__file__).with_name("personal_memory.cpp")
PATHS = {"plain": 0, "python128": 128, "packed128": 128, "python512": 512, "packed512": 512}


def kernel(directory):
    library = Path(directory) / "personal_memory.so"
    compiler = os.environ.get("CXX", "c++")
    subprocess.run([compiler, "-std=c++17", "-O3", "-Wall", "-Wextra", "-fPIC",
                    "-dynamiclib" if platform.system() == "Darwin" else "-shared",
                    str(SOURCE), "-o", str(library)], check=True)
    lib = ctypes.CDLL(str(library))
    ptr, integer = ctypes.c_void_p, ctypes.c_int32
    lib.revise_list.argtypes = [ptr, integer, ptr, ptr, ptr]
    lib.revise_list.restype = integer
    lib.observe_group.argtypes = [ptr, integer, integer]
    lib.observe_group.restype = integer
    return lib


class Packed:
    """One fixed-width row per active listener. Only offsets are held in the outer index."""

    def __init__(self, library, profiles, capacity):
        if capacity not in (128, 512):
            raise ValueError("Unsupported memory size")
        self.lib, self.capacity = library, capacity
        self.storage = np.zeros((len(profiles), 2+2*capacity), dtype=np.int32)
        self.index = {}
        for i, (user, profile) in enumerate(profiles.items()):
            if profile.limit != capacity or profile.single_only:
                raise ValueError("Incompatible continuation state")
            n = len(profile.links)
            self.storage[i, :2] = profile.last, n
            if n:
                self.storage[i, 2:2+2*n] = np.asarray(list(profile.links.items()), dtype=np.int32).ravel()
            self.index[user] = i
        self.address, self.stride = self.storage.ctypes.data, self.storage.strides[0]

    def revise(self, user, window, result):
        if (window.shape != (50,) or result.shape != (100,) or window.dtype != np.int32
                or result.dtype != np.int32 or not window.flags.c_contiguous or not result.flags.c_contiguous
                or not window.flags.aligned or not result.flags.aligned):
            raise ValueError("Expected contiguous int32 history and ranking")
        out = np.empty(100, dtype=np.int32)
        state = self.address + self.index[user]*self.stride
        if self.lib.revise_list(state, self.capacity, window.ctypes.data, result.ctypes.data, out.ctypes.data):
            raise ValueError("Invalid input or changed list length")
        return out

    def observe(self, user, item):
        if not 0 <= item <= 1_000_000_000:
            raise ValueError("Invalid observation")
        state = self.address + self.index[user]*self.stride
        if self.lib.observe_group(state, self.capacity, item):
            raise ValueError("Invalid state update")

    def check(self, reference):
        if self.index.keys() != reference.keys():
            raise ValueError("User sets differ")
        for u, profile in reference.items():
            state = self.storage[self.index[u]]
            n = len(profile.links)
            if (state[0] != profile.last or state[1] != n
                    or state[2:2+2*n].tolist() != [v for pair in profile.links.items() for v in pair]):
                raise ValueError("Final transition order, last item or number of pairs changed")


def run(lib, stream, prefix, lookup, seeds, observed, name, reference, archive, order_seed):
    models, thresholds, _ = controllers_for("history")
    ranker = HistoryRanker(lookup, frozen_rankers()["history"])

    def fresh(i):
        return ranker(stream["queries"][i:i+1])[0]

    def initialize_path(key):
        service = Service(name, stream, fresh, prefix, lookup, models, thresholds)
        if key == "plain":
            return service, None
        capacity = PATHS[key]
        python = initialize(seeds, capacity)
        return service, Packed(lib, python, capacity) if key.startswith("packed") else python

    def serve(service, profile, i):
        base, update = service.serve(i)
        if profile is None:
            return base, update
        u = int(stream["users"][i])
        window = stream["queries"][i]
        if isinstance(profile, Packed):
            result = profile.revise(u, window, base)
            profile.observe(u, int(observed[i]))
        else:
            result = profile[u].revise(base, window)[0]
            profile[u].observe(int(observed[i]), int(stream["group_size"][i]))
        return result, update

    for key in PATHS:
        path, state = initialize_path(key)
        for i in range(64):
            serve(path, state, i)
    del path, state
    services = {key: initialize_path(key) for key in PATHS}
    n = len(observed)
    rows = {key: np.empty((n, 100), dtype=np.int32) for key in PATHS}
    elapsed = {key: np.empty(n, dtype=np.int64) for key in PATHS}
    flags = {key: np.empty(n, dtype=bool) for key in PATHS}
    rng = np.random.default_rng(order_seed)
    for begin in range(0, n, 256):
        for key in rng.permutation(list(PATHS)).tolist():
            service, state = services[key]
            for i in range(begin, min(n, begin+256)):
                start = time.perf_counter_ns()
                result, update = serve(service, state, i)
                elapsed[key][i] = time.perf_counter_ns()-start
                rows[key][i] = result
                flags[key][i] = update
        if begin % 25600 == 0:
            print(order_seed, min(n, begin+256), "/", n, flush=True)
    stats, sizes, digests = {}, {}, {}
    for key, capacity in PATHS.items():
        np.testing.assert_array_equal(reference, flags[key])
        target = {0: "original", 128: "both", 512: "larger"}[capacity]
        actual = ranks_from_list(rows[key]+2, stream["target_request"], stream["targets"])
        np.testing.assert_array_equal(archive[name+"/"+target], actual)
        stats[key] = timings(elapsed[key], flags[key])
        digests[key] = hashlib.sha256(rows[key]).hexdigest()
    for cap in (128, 512):
        py, native = f"python{cap}", f"packed{cap}"
        np.testing.assert_array_equal(rows[py], rows[native])
        packed = services[native][1]
        python = services[py][1]
        packed.check(python)
        sizes[str(cap)] = {"packed_state_per_listener": packed.stride, "total_state": packed.storage.nbytes,
                           "array_header": sys.getsizeof(packed.storage)-packed.storage.nbytes, **footprint(python)}
    return {"seed": order_seed, "timings": stats, "memory_final": sizes, "ordered_list_sha256": digests}, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/packed-personal-memory")
    parser.add_argument("--report", type=Path, default=REPORT / "packed-personal-memory/results.json")
    args = parser.parse_args()
    if args.report.exists() or args.output.exists():
        parser.error("Choose unused outputs")
    torch.set_num_threads(4)
    previous = read(REPORT / "personal-continuations/results.json")
    h16 = ROOT / "data/runs/continuous-service/history.npz"
    h19 = ROOT / "data/runs/personal-continuations/ranks.npz"
    if checksum(h16) != previous["reference_sha256"] or checksum(h19) != previous["ranks_sha256"]:
        raise ValueError("Reference actions or ranks changed")
    raw, _, data, proof = load_development(args.inputs)
    stream, _, _ = substream(raw, PV_START, PV_END)
    lookup = Lookup.from_train(data)
    seeds, observed, _ = prepare(data, proof, stream)
    prefix = activity_prefix(raw, data, PV_START)
    name = next(k for k in previous if k.startswith("informed/"))
    with np.load(h16) as trace, np.load(h19) as archive:
        actions = trace[name+"/flags"]
        ranks = {k: archive[k] for k in archive.files if k.startswith(name+"/")}
        np.testing.assert_array_equal(stream["target_event_ids"], archive["event_ids"])
    records, paths = [], {}
    with tempfile.TemporaryDirectory() as directory:
        lib = kernel(directory)
        for seed in (42, 43, 44):
            row, times = run(lib, stream, prefix, lookup, seeds, observed, name, actions, ranks, seed)
            if records and (row["ordered_list_sha256"] != records[0]["ordered_list_sha256"]
                            or row["memory_final"] != records[0]["memory_final"]):
                raise ValueError("A repeat changed the rankings or final memory")
            records.append(row)
            paths.update({str(seed)+"/"+k: v for k,v in times.items()})
            print(seed, {k: round(v["mean_ms"], 6) for k,v in row["timings"].items()}, flush=True)
    args.output.mkdir(parents=True)
    file = args.output / "elapsed.npz"
    np.savez_compressed(file, flags=actions, **paths)
    result = {"controller": name, "split": "policy_valid", "users": len(np.unique(stream["users"])),
              "requests": len(actions), "targets": len(stream["targets"]), "ordered_items": 100,
              "threads": 4, "block": 256, "warmup": 64, "kernel_sha256": checksum(SOURCE),
              "compiler": subprocess.check_output([os.environ.get("CXX","c++"),"--version"], text=True).splitlines()[0],
              "reference_flags_sha256": checksum(h16), "reference_ranks_sha256": checksum(h19),
              "all_flags_match": True, "all_ranks_match": True, "all_lists_match": True, "all_final_states_match": True,
              "timing_sha256": checksum(file), "runs": records}
    write(args.report, result)


if __name__ == "__main__":
    main()
