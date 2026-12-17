"""Frozen decisions and event preparation for the second, user-disjoint evaluation."""

import argparse
import subprocess
from pathlib import Path

import duckdb

from blend_sasrec import checksum
from cache_ranker import REPORT, read
from compare_refresh_budgets import nominal_control
from run_sasrec import ROOT, write
from select_independent_listeners import CONFIG, select

STUDY = "independent-listeners"
SOURCE = REPORT / STUDY
LOCAL = ROOT / "data/runs" / STUDY
PRIOR = REPORT / "final-user-holdout/protocol.json"
SHORT = ROOT / "data/runs/sasrec-1k-recent-2-full-ce/train-mps/best.pt"


def committed(path):
    name = str(path.resolve().relative_to(ROOT))
    blob = subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=ROOT)
    if blob != path.read_bytes():
        raise ValueError(f"{name} must match its committed version")
    return subprocess.check_output(["git", "log", "-1", "--format=%H", "--", name], cwd=ROOT, text=True).strip()


def select_decisions(selection, include_correction=False):
    picked = [r for r in selection["budgets"] if r["fraction"] == .5]
    if sorted(r["kind"] for r in picked) != ["age", "informed"]:
        raise ValueError("Both primary budget settings must be present")
    names = {r["selection"]["candidate"] for r in picked if r["selection"]}
    s = {"budgets": picked, "thresholds": {k: selection["thresholds"][k] for k in sorted(names)}}
    if include_correction:
        s["correction"] = selection["correction"]
    return s


def freeze(inputs):
    if (SOURCE / "protocol.json").exists() or (LOCAL / "dataset").exists():
        raise FileExistsError("Independent protocol or data already exists")
    cfg, cohort = read(CONFIG), read(SOURCE / "cohort.json")
    if checksum(CONFIG) != cohort["config_sha256"] or checksum(LOCAL / "selected-users.csv") != cohort["selected_users_sha256"]:
        raise ValueError("Selected listeners changed")
    old = read(PRIOR)
    selected, verified = select(inputs, cfg, old)
    if any(v != cohort[k] for k, v in verified.items()) or len(selected) != cfg["users"] or cohort["overlap_with_either"]:
        raise ValueError("Cohort mismatch")
    pool = inputs / cfg["pool"]
    long_proof = read(REPORT / "policy-transfer/ce1k-reference.json")
    scope = [cfg["pool"] + "/manifest.json", cfg["catalog"] + "/manifest.json",
             cfg["catalog"] + "/items.parquet", cfg["catalog"] + "/events/train.parquet",
             long_proof["config"]["checkpoint"]]
    inputs_sha = {k: checksum(inputs / k) for k in scope}
    expected = [old["source_sha256"][scope[0]], long_proof["data_manifest_sha256"], old["vocabulary_sha256"],
                long_proof["used_data_files_sha256"]["events/train.parquet"], old["config"]["checkpoint_sha256"]]
    if any(inputs_sha[key] != value for key, value in zip(scope, expected, strict=True)):
        raise ValueError("New evaluation must use the original training source, vocabulary and CE1k model")
    if read(pool / "manifest.json")["periods"] != old["periods"]:
        raise ValueError("Chronological boundaries changed")

    transfer = read(REPORT / "cached-candidates-1k/results.json")
    if checksum(SHORT) != transfer["source_sha256"]["recent"]:
        raise ValueError("Short checkpoint changed")
    include_h9 = transfer["transitions_minus"]["cached"]["ndcg@10"]["cluster_bootstrap_95ci"][0] > 0
    include_h10 = read(REPORT / "cache-informed/ce1k/policy-valid.json")["correction"]["gate_passed"]
    decisions = {}
    files = [CONFIG, SOURCE / "cohort.json", PRIOR, ROOT / "notes/independent-listeners.md",
             REPORT / "cached-candidates-1k/results.json", REPORT / "policy-transfer/ce1k-reference.json",
             REPORT / "cache-ranker/model.json", REPORT / "history-ranker/model.json",
             REPORT / "cache-ranker/training.json", REPORT / "history-ranker/training.json"]
    for system in ("ce1k", "history"):
        folder = REPORT / "cache-informed" / system
        sel = read(folder / "selection.json")
        pv = read(folder / "policy-valid.json")
        if (sel["system"] != system or sel["source"] != "ct_tuning"
                or checksum(folder / "selection.json") != pv["selection_sha256"]):
            raise ValueError("Different CT settings or validation report")
        decisions[system] = select_decisions(sel, include_h10 and system == "ce1k")
        workloads = read(folder / "ct-workloads.json")["summary"]
        decisions[system]["budget_rule"] = nominal_control(workloads, {p["name"] for p in old["policies"]})
        if checksum(folder / "ct-workloads.json") != sel["workloads_sha256"]:
            raise ValueError("CT timing records changed")
        files.extend(folder / name for name in ("selection.json", "training.json", "age.json", "informed.json", "ct-workloads.json",
                                                "policy-valid.json"))

    files.extend(ROOT / "scripts" / (f + ".py") for f in (
        "independent_listeners", "select_independent_listeners", "evaluate_independent_listeners", "compare_refresh_budgets",
        "evaluate_cache_informed", "evaluate_cache_ranker", "evaluate_cached_candidates", "cache_workload",
        "cache_informed_controller", "cache_ranker", "cached_candidates", "history_candidates",
        "refresh_controller", "replay_sasrec_policies", "replay_sasrec", "replay_encoder_pairs", "list_cache",
        "sasrec", "distill_sasrec", "run_sasrec", "blend_sasrec"))
    for path in files:
        committed(path)
    protocol = {
        "config": cfg, "cohort_commit": committed(SOURCE / "cohort.json"),
        "cohort": cohort, "periods": old["periods"], "candidates": old["candidate_items"],
        "external_sha256": inputs_sha, "repository_sha256": {str(f.relative_to(ROOT)): checksum(f) for f in files},
        "long_checkpoint": scope[4], "recent_checkpoint_sha256": checksum(SHORT) if include_h9 else None,
        "decisions": decisions, "include_short_transfer": include_h9, "include_cache_ranker": include_h10,
        "protocol": "Same fixed CE1k item vocabulary and filtered stream as H7. All unknown histories use UNK. "
                    "Known targets with played ratio above 50 and nonempty strict past. No change to weights or rules.",
        "primary": ["H11 minus fresh CE1k", "CE1k informed at 50% minus its CT rule",
                    "H11 informed at 50% minus its CT rule"] + (["H10 minus its CT rule"] if include_h10 else []),
        "primary_metric": "ndcg@10", "primary_level": .9875, "family_capacity": 4,
        "secondary_level": .95, "cohort_event_files_read_at_freeze": False,
    }
    write(SOURCE / "protocol.json", protocol)
    print("Cohort and comparisons frozen:", protocol["primary"], "H9", include_h9)


def verify(inputs):
    source = SOURCE / "protocol.json"
    commit = committed(source)
    p = read(source)
    for k, digest in p["repository_sha256"].items():
        if checksum(ROOT / k) != digest:
            raise ValueError(f"Frozen source changed: {k}")
    for k, digest in p["external_sha256"].items():
        if checksum(inputs / k) != digest:
            raise ValueError(f"Frozen input changed: {k}")
    if checksum(LOCAL / "selected-users.csv") != p["cohort"]["selected_users_sha256"]:
        raise ValueError("Listener IDs changed")
    if p["include_short_transfer"] and checksum(SHORT) != p["recent_checkpoint_sha256"]:
        raise ValueError("Short checkpoint changed")
    return p, commit


def copy_period(db, source, output):
    # Filter by the already selected IDs before joining the fixed vocabulary.
    db.execute("""
        COPY (SELECT u.user_idx, e.timestamp, e.event_id, e.history_size, e.is_organic,
                     coalesce(v.item_idx, 1)::UINTEGER AS item_idx,
                     e.played_ratio_pct > 50 AND e.history_size >= 1 AS positive_with_past,
                     e.played_ratio_pct > 50 AND e.history_size >= 1 AND v.item_idx IS NOT NULL AS is_target
              FROM (SELECT * FROM read_parquet(?) SEMI JOIN selected USING (uid)) e
              JOIN selected u USING (uid) LEFT JOIN vocabulary v USING (item_id)
              ORDER BY e.timestamp, u.user_idx, e.event_id)
        TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
    """, [str(source), str(output)])
    row = db.execute("""
        SELECT count(*), count(DISTINCT user_idx), count(*) FILTER(WHERE item_idx = 1),
               count(*) FILTER(WHERE positive_with_past), count(*) FILTER(WHERE is_target),
               count(DISTINCT user_idx) FILTER(WHERE is_target)
        FROM read_parquet(?)
    """, [str(output)]).fetchone()
    return dict(zip(["listens", "users", "unknown_items", "positives_with_past", "targets", "positive_users"], row))


def prepare(inputs):
    directory = LOCAL / "dataset"
    if directory.exists() or (SOURCE / "coverage.json").exists():
        raise FileExistsError("Independent cohort already prepared")
    protocol, commit = verify(inputs)
    cfg = protocol["config"]
    pool = inputs / cfg["pool"]
    expected = {r["path"]: r["sha256"] for r in read(pool / "manifest.json")["files"]}
    files, stats = {}, {}
    tmp = LOCAL / "preparing"
    (tmp / "events").mkdir(parents=True)
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as db:
        db.read_csv(str(LOCAL / "selected-users.csv")).create_view("selected")
        db.read_parquet(str(inputs / cfg["catalog"] / "items.parquet")).create_view("vocabulary")
        unique = db.execute("SELECT COUNT(DISTINCT uid), COUNT(DISTINCT user_idx) FROM selected").fetchone()
        if unique != (cfg["users"], cfg["users"]):
            raise ValueError("Independent cohort does not have the expected size")
        for period in protocol["periods"]:
            name = period["split"]
            relative = f"events/{name}.parquet"
            path = pool / relative
            if checksum(path) != expected[relative]:
                raise ValueError(f"Changed event file: {name}")
            stats[name] = copy_period(db, path, tmp / relative)
            files[relative] = checksum(tmp / relative)
    manifest = {"freeze_commit": commit, "periods": protocol["periods"], "files": files,
                "coverage": stats, "selected_users": cfg["users"], "candidate_items": protocol["candidates"],
                "protocol_sha256": checksum(SOURCE / "protocol.json")}
    write(tmp / "manifest.json", manifest)
    tmp.rename(directory)
    write(SOURCE / "coverage.json", manifest)
    print("Prepared the frozen data", stats["test"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "prepare"])
    parser.add_argument("--inputs", type=Path, default=ROOT)
    args = parser.parse_args()
    (freeze if args.phase == "freeze" else prepare)(args.inputs)
