#!/usr/bin/env python3
"""Choose a second disjoint cohort from train-only eligibility and prior user IDs."""

import argparse
import hashlib
from pathlib import Path

import duckdb

from blend_sasrec import checksum
from cache_ranker import REPORT, read
from run_sasrec import ROOT, write

CONFIG = ROOT / "configs/experiments/independent-listeners.json"


def choose_users(pool, excluded, count, seed, minimum):
    eligible = [(uid, plays) for uid, plays in pool if uid not in excluded and plays >= minimum]
    if len(eligible) < count or len(set(uid for uid, _ in eligible)) != len(eligible):
        raise ValueError("Insufficient or duplicate eligible users")
    ordered = sorted(eligible, key=lambda x: hashlib.sha256(f"{seed}:{x[0]}".encode()).digest())
    return ordered[:count], len(ordered)


def select(inputs, cfg, previous):
    if cfg["pool"] != previous["config"]["pool_data"] or cfg["catalog"] != previous["config"]["model_data"]:
        raise ValueError("The training population or item vocabulary changed")
    common = previous["source_sha256"]
    source_path = cfg["pool"] + "/users.parquet"
    development = [p + "/users.parquet" for p in previous["config"]["exclude_user_datasets"]]
    inputs_sha = {k: common[k] for k in [source_path, *development]}
    inputs_sha[cfg["previous_selection"]] = previous["cohort"]["selected_users_sha256"]
    for file, digest in inputs_sha.items():
        if checksum(inputs / file) != digest:
            raise ValueError(f"Unverified population: {file}")
    with duckdb.connect(config={"threads": 2}) as db:
        pool = db.execute("SELECT uid, train_events FROM read_parquet(?)",
                          [str(inputs / source_path)]).fetchall()
        dev = {uid for path in development for uid, in db.execute(
            "SELECT uid FROM read_parquet(?)", [str(inputs / path)]).fetchall()}
        old = {uid for uid, in db.execute("SELECT uid FROM read_csv_auto(?)",
                                          [str(inputs / cfg["previous_selection"])]).fetchall()}
        if len(dev) != 1000 or len(old) != 256 or dev & old:
            raise ValueError("Unexpected overlap or previous cohort size")
        chosen, eligible = choose_users(pool, dev | old, cfg["users"], cfg["cohort_seed"], cfg["min_train_events"])
        db.execute("CREATE TABLE excluded(uid UINTEGER)")
        db.executemany("INSERT INTO excluded VALUES (?)", [(uid,) for uid in dev | old])
        independent = db.execute("""
            SELECT uid, train_events FROM read_parquet(?) ANTI JOIN excluded USING (uid)
            WHERE train_events >= ? ORDER BY sha256(? || ':' || uid::VARCHAR) LIMIT ?
        """, [str(inputs / source_path), cfg["min_train_events"], str(cfg["cohort_seed"]), cfg["users"]]).fetchall()
        if chosen != independent:
            raise ValueError("Python and DuckDB cohort orderings disagree")
    return chosen, {"eligible": eligible, "development_users": len(dev), "previous_final_users": len(old),
                    "selected": len(chosen), "overlap_with_either": len({u for u, _ in chosen} & (dev | old)),
                    "user_sources_sha256": inputs_sha, "seed": cfg["cohort_seed"],
                    "minimum_training_listens": cfg["min_train_events"], "independent_selection_verified": True,
                    "event_files_read": False, "selection": "Ascending SHA-256 of the UTF-8 string seed:uid"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    args = parser.parse_args()
    cfg = read(CONFIG)
    output, report = ROOT / cfg["output"], ROOT / cfg["report"]
    if output.exists() or report.exists():
        parser.error("The cohort has already been selected")
    chosen, info = select(args.inputs, cfg, read(REPORT / "final-user-holdout/protocol.json"))
    output.mkdir(parents=True)
    file = output / "selected-users.csv"
    file.write_text("uid,user_idx,train_events\n" + "".join(f"{u},{i},{c}\n" for i, (u, c) in enumerate(chosen)))
    info["selected_users_sha256"] = checksum(file)
    info["config_sha256"] = checksum(CONFIG)
    write(report / "cohort.json", info)
    print({k: v for k, v in info.items() if not k.endswith("sha256")})


if __name__ == "__main__":
    main()
