#!/usr/bin/env python3
"""Pin the memory-transfer test and prepare the already selected listeners only after the commit."""

import argparse
from pathlib import Path

import duckdb

from blend_sasrec import checksum
from cache_ranker import REPORT, read
from independent_listeners import committed, copy_period
from run_sasrec import ROOT, write
from select_memory_listeners import LOCAL, PRIOR, SOURCE, select, selection_text

CAPACITIES = (0, 128, 512)
METRICS = ("ndcg@10", "recall@100")


def comparisons(informed):
    fresh, event = "always", "events_3"
    primary = [[a, fresh] for a in (fresh+"+memory", informed+"+memory", informed+"+memory512")]
    secondary = []
    for tag in ("", "+memory", "+memory512"):
        secondary += [[informed+tag, event+tag], [informed+tag, fresh+tag]]
        if tag:
            secondary += [[name+tag, name] for name in (fresh, event, informed) if [name+tag, name] not in primary]
    secondary.append([informed+"+memory512", informed+"+memory"])
    if len(set(map(tuple, primary + secondary))) != len(primary + secondary):
        raise ValueError("Duplicate contrast")
    return primary, secondary


def freeze(inputs):
    if (SOURCE / "protocol.json").exists() or (LOCAL / "dataset").exists():
        raise FileExistsError("Memory protocol or test already exists")
    prior = read(PRIOR / "protocol.json")
    cohort = read(SOURCE / "cohort.json")
    ids = LOCAL / "selected-users.csv"
    selected, info = select(inputs)
    if (any(cohort[k] != v for k, v in info.items()) or checksum(ids) != cohort["selected_users_sha256"]
            or ids.read_text() != selection_text(selected)):
        raise ValueError("Cohort changed")
    ext = {k: v for k, v in prior["external_sha256"].items() if not k.endswith(".pt")}
    if len(ext) != 4 or any(checksum(inputs / k) != v for k, v in ext.items()):
        raise ValueError("Original training data or catalog changed")
    folder = REPORT / "cache-informed/history"
    choice = prior["decisions"]["history"]
    informed, = [b["selection"]["candidate"] for b in choice["budgets"] if b["kind"] == "informed"]
    if informed != "informed/q060":
        raise ValueError("Unexpected history controller")
    primary, secondary = comparisons(informed)
    files = [SOURCE / "cohort.json", PRIOR / "protocol.json", ROOT / "notes/memory-transfer.md",
             REPORT / "personal-continuations/results.json", ROOT / "notes/personal-continuations.md"]
    files += [folder / name for name in ("informed.json", "age.json", "training.json", "selection.json")]
    files += [REPORT / ranker / name for ranker in ("history-ranker", "cache-ranker")
              for name in ("model.json", "training.json")]
    files += [ROOT / "scripts" / (name + ".py") for name in (
        "select_memory_listeners", "memory_transfer", "evaluate_memory_transfer", "personal_continuations",
        "evaluate_personal_continuations", "continuous_service", "independent_listeners", "select_independent_listeners",
        "cache_ranker", "cache_informed_controller", "evaluate_cache_informed", "evaluate_cache_ranker",
        "cached_candidates", "history_candidates", "refresh_controller", "replay_sasrec_policies",
        "replay_sasrec", "replay_encoder_pairs", "blend_sasrec", "run_sasrec")]
    for path in files:
        committed(path)
    sources = {str(f.relative_to(ROOT)): checksum(f) for f in files}
    for path, digest in sources.items():
        if path in prior["repository_sha256"] and prior["repository_sha256"][path] != digest:
            raise ValueError(f"Earlier shared source changed: {path}")
    plan = {"cohort": cohort, "periods": prior["periods"], "candidates": prior["candidates"],
            "pool": prior["config"]["pool"], "catalog": prior["config"]["catalog"],
            "external_sha256": ext, "repository_sha256": sources, "event_files_read_at_freeze": False,
            "policies": ["always", "events_3", informed], "threshold": choice["thresholds"][informed],
            "capacities": list(CAPACITIES), "promotion_rank": 2, "tail_count": 16,
            "metrics": list(METRICS), "primary": primary, "secondary": secondary,
            "confidence": 1-.05/(len(METRICS)*len(primary)), "secondary_confidence": .95,
            "bootstrap_draws": 24000, "seed": 42, "block": 256, "warmup": 64, "threads": 4}
    write(SOURCE / "protocol.json", plan)
    print("Frozen", len(files), "files,", len(primary)*len(METRICS), "primary comparisons")


def verify(inputs):
    source = SOURCE / "protocol.json"
    commit = committed(source)
    plan = read(source)
    for root, mapping in ((ROOT, plan["repository_sha256"]), (inputs, plan["external_sha256"])):
        for path, digest in mapping.items():
            if checksum(root / path) != digest:
                raise ValueError(f"Frozen file changed: {path}")
    if checksum(LOCAL / "selected-users.csv") != plan["cohort"]["selected_users_sha256"]:
        raise ValueError("Selected listeners changed")
    return plan, commit


def extract(inputs):
    folder, tmp = LOCAL / "dataset", LOCAL / "preparing"
    if folder.exists() or (SOURCE / "coverage.json").exists():
        raise FileExistsError("This listener sample was already prepared")
    plan, commit = verify(inputs)
    pool = inputs / plan["pool"]
    known = read(pool / "manifest.json")
    if known["periods"] != plan["periods"]:
        raise ValueError("Time boundaries changed")
    expected = {r["path"]: r["sha256"] for r in known["files"]}
    files, stats = {}, {}
    (tmp / "events").mkdir(parents=True)
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as db:
        db.read_csv(str(LOCAL / "selected-users.csv")).create_view("selected")
        db.read_parquet(str(inputs / plan["catalog"] / "items.parquet")).create_view("vocabulary")
        unique = db.execute("SELECT count(DISTINCT uid), count(DISTINCT user_idx) FROM selected").fetchone()
        if unique != (plan["cohort"]["selected"],)*2:
            raise ValueError("Expected distinct user IDs")
        for period in plan["periods"]:
            name = period["split"]
            relative = f"events/{name}.parquet"
            if checksum(pool / relative) != expected[relative]:
                raise ValueError("Unexpected event file")
            stats[name] = copy_period(db, pool / relative, tmp / relative)
            files[relative] = checksum(tmp / relative)
    meta = {"freeze_commit": commit, "protocol_sha256": checksum(SOURCE / "protocol.json"),
            "files": files, "periods": plan["periods"], "coverage": stats,
            "selected_users": plan["cohort"]["selected"], "candidate_items": plan["candidates"]}
    write(tmp / "manifest.json", meta)
    tmp.rename(folder)
    write(SOURCE / "coverage.json", meta)
    print("Coverage", stats["test"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "prepare"))
    parser.add_argument("--inputs", type=Path, default=ROOT)
    args = parser.parse_args()
    (freeze if args.phase == "freeze" else extract)(args.inputs)


if __name__ == "__main__":
    main()
