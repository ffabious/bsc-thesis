#!/usr/bin/env python3
"""Sample the memory-transfer test by training counts, excluding both earlier tests."""

import argparse
from pathlib import Path

import duckdb

from blend_sasrec import checksum
from cache_ranker import REPORT, read
from independent_listeners import LOCAL as PREVIOUS, SOURCE as PRIOR
from run_sasrec import ROOT, write
from select_independent_listeners import choose_users

LOCAL = ROOT / "data/runs/memory-transfer"
SOURCE = REPORT / "memory-transfer"
SEED = 2026121701
COUNT = 1024


def select(inputs):
    protocol = read(PRIOR / "protocol.json")
    cfg, old = protocol["config"], protocol["cohort"]
    sources = old["user_sources_sha256"]
    recent = PREVIOUS / "selected-users.csv"
    for path, digest in sources.items():
        if checksum(inputs / path) != digest:
            raise ValueError(f"Different previous identifiers: {path}")
    if checksum(recent) != old["selected_users_sha256"]:
        raise ValueError("Second test IDs changed")
    pool = cfg["pool"] + "/users.parquet"
    with duckdb.connect(config={"threads": 2}) as db:
        rows = db.execute("SELECT uid, train_events FROM read_parquet(?)", [str(inputs / pool)]).fetchall()
        dev = {u for f in sources if f.endswith(".parquet") and f != pool
               for u, in db.execute("SELECT uid FROM read_parquet(?)", [str(inputs / f)]).fetchall()}
        tests = [{u for u, in db.execute("SELECT uid FROM read_csv_auto(?)", [str(f)]).fetchall()}
                 for f in (inputs / cfg["previous_selection"], recent)]
        excluded = dev.union(*tests)
        if [len(dev), *map(len, tests), len(excluded)] != [1000, 256, 1024, 2280]:
            raise ValueError("Previous cohorts differ or intersect")
        chosen, n = choose_users(rows, excluded, COUNT, SEED, cfg["min_train_events"])
        check = db.execute("""
            SELECT uid, train_events FROM read_parquet(?)
            WHERE uid NOT IN (SELECT unnest(?)) AND train_events >= ?
            ORDER BY sha256(? || ':' || uid::VARCHAR) LIMIT ?
        """, [str(inputs / pool), sorted(excluded), cfg["min_train_events"], str(SEED), COUNT]).fetchall()
        if chosen != check or n != old["eligible"] - old["selected"] or {u for u, _ in chosen} & excluded:
            raise ValueError("Independent train-only selection failed")
    return chosen, {"eligible": n, "selected": COUNT, "seed": SEED, "minimum_train_events": cfg["min_train_events"],
                    "development": len(dev), "first_test": len(tests[0]), "second_test": len(tests[1]),
                    "overlap": 0, "selection_verified_twice": True, "event_files_read": False,
                    "old_protocol_sha256": checksum(PRIOR / "protocol.json"),
                    "second_ids_sha256": checksum(recent), "earlier_sources_sha256": sources}


def selection_text(chosen):
    return "uid,user_idx,train_events\n" + "".join(f"{u},{i},{c}\n" for i, (u, c) in enumerate(chosen))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    args = parser.parse_args()
    if LOCAL.exists() or SOURCE.exists():
        parser.error("Listener selection already exists")
    chosen, info = select(args.inputs)
    LOCAL.mkdir(parents=True)
    file = LOCAL / "selected-users.csv"
    file.write_text(selection_text(chosen))
    info["selected_users_sha256"] = checksum(file)
    write(SOURCE / "cohort.json", info)
    print("Selected", len(chosen), "listeners from", info["eligible"], "eligible, overlap", info["overlap"])


if __name__ == "__main__":
    main()
