#!/usr/bin/env python3
"""Compare the main encoder with popularity and immediate repetition on model validation."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blend_sasrec import checksum
from run_sasrec import ROOT
from sasrec import examples, metrics, most_popular


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    args = parser.parse_args()
    reports = ROOT / "reports/experiments"
    logs = {name: json.loads((reports / name / "training.json").read_text())
            for name in ("sasrec-1k-joint-bce", "sasrec-1k-full-ce")}
    training = logs["sasrec-1k-full-ce"]
    data = args.inputs / training["config"]["data"]
    if {log["data_manifest_sha256"] for log in logs.values()} != {checksum(data / "manifest.json")}:
        raise ValueError("The validation cohort changed")
    models = {key: log["epochs"][log["best_epoch"] - 1]["validation"] for key, log in logs.items()}
    manifest = json.loads((data / "manifest.json").read_text())
    expected = {item["path"]: item["sha256"] for item in manifest["files"]}
    for path in ("events/train.parquet", "events/model_valid.parquet"):
        if checksum(data / path) != expected[path]:
            raise ValueError(f"Different input {path}")
    x, y, users = examples(data, "model_valid", 50)
    last = x[:, -1]
    if (last < 2).any():
        raise ValueError("This baseline requires a known track in the last position")
    target_pop, last_pop = np.split(most_popular(data, np.r_[y, last]), 2)
    promoted = np.where(last == y, 1, target_pop + (target_pop < last_pop))
    if metrics(target_pop) != training["mostpop_validation"] or len(y) != training["validation_examples"]:
        raise ValueError("Training and validation reports disagree")
    print(json.dumps({
        "split": "model_valid", "data_manifest_sha256": training["data_manifest_sha256"],
        "targets": len(y), "users": len(np.unique(users)), "candidate_items": manifest["candidate_items"],
        "immediate_repeats": int((last == y).sum()), "most_popular": metrics(target_pop),
        "last_then_popular": metrics(promoted), "untrained": training["initial_validation"], **models,
    }, indent=2))


if __name__ == "__main__":
    main()
