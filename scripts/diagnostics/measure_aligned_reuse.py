#!/usr/bin/env python3
"""Check and time conservative KV prefix reuse on the frozen CE1k validation stream."""

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blend_sasrec import checksum
from distill_sasrec import load_student
from list_cache import canonical_topk
from run_sasrec import ROOT, make_model, state_digest, write

REFERENCE = ROOT / "reports/experiments/policy-transfer/ce1k-reference.json"
POLICIES = ("always", "events_10", "hybrid_2_300")
BLOCK_SIZE = 256
SEED = 42


def shared_prefix(previous, current):
    """Match from the first aligned slot, including the padding mask."""
    if previous[0] != current[0]:
        return 0
    diff = np.flatnonzero(previous != current)
    end = int(diff[0]) if len(diff) else len(current)
    # Padding creates no reusable projection. A mismatch ends the prefix.
    return end if end and current[end - 1] != 0 else 0


def prefix_summary(windows, users, refresh):
    ids = np.flatnonzero(refresh)
    # Stable user grouping preserves the chronological order of requests.
    ordered = ids[np.argsort(users[ids], kind="stable")]
    same = users[ordered[:-1]] == users[ordered[1:]]
    before, after = ordered[:-1][same], ordered[1:][same]
    new = windows[after]
    aligned = np.logical_and.accumulate(windows[before] == new, axis=1)
    saved = np.count_nonzero(aligned & (new != 0), axis=1)
    return {
        "refreshes": len(ids), "initial": len(ids) - len(after), "subsequent": len(after),
        "nonempty_prefix": int(np.count_nonzero(saved)),
        "unchanged_windows": int(aligned[:, -1].sum()),
        "reusable_positions": int(saved.sum()), "nonpadding_positions": int(np.count_nonzero(new)),
    }


class PrefixEncoder:
    """CPU B=1 inference. Copy a verified prefix, project the entire remaining suffix."""

    def __init__(self, model):
        if model.training or model.item.weight.device.type != "cpu":
            raise ValueError("This diagnostic requires a frozen CPU model in eval mode")
        self.model = model
        self.width = model.position.embedding_dim
        self.identity = torch.eye(model.length, dtype=torch.bool)
        self.projections = []
        for block in model.blocks:
            attn = block.attention
            wq, wkv = attn.in_proj_weight.split([self.width, 2 * self.width])
            bq, bkv = attn.in_proj_bias.split([self.width, 2 * self.width])
            self.projections.append((wq, bq, wkv, bkv))

    def update(self, row, sequence, prior):
        start = shared_prefix(prior[0], row) if prior is not None else 0
        if start == len(row):
            return prior
        model, d = self.model, self.width
        valid = sequence != 0
        suffix = valid[:, start:, None]
        allowed = (model.causal[None, start:] & valid[:, None, :]) | (~suffix & self.identity[None, start:])
        x = model.input_projection(model.item(sequence[:, start:])) * math.sqrt(d)
        x = (x + model.position.weight[None, start:]) * suffix
        cache = []
        for i, block in enumerate(model.blocks):
            wq, bq, wkv, bkv = self.projections[i]
            q = block.norm1(x)
            h = block.heads
            query = F.linear(q, wq, bq).reshape(1, -1, h, d // h).transpose(1, 2)
            kv = F.linear(x, wkv, bkv)
            if start:
                kv = torch.cat((prior[1][i][:, :start], kv), dim=1)
            cache.append(kv)
            k, v = kv.view(1, -1, 2, h, d // h).permute(2, 0, 3, 1, 4).unbind()
            context = F.scaled_dot_product_attention(query, k, v, attn_mask=allowed[:, None])
            x = q + block.attention.out_proj(context.transpose(1, 2).reshape(1, -1, d))
            z = block.norm2(x)
            x = (z + block.ff(z)) * suffix
        vector = model.output_projection(model.norm(x[:, -1]))
        return row.copy(), cache, vector


def validate_scores(model, native, reused, indices):
    """Score the entire catalog in small batches, with each path using the same kernels."""
    maximum, failures, affected, top_errors = 0., 0, 0, 0
    order_changes, membership_changes, top_ten_changes = 0, 0, 0
    for start in range(0, len(indices), 16):
        ix = indices[start:start + 16]
        original = native[ix] @ model.item.weight[2:].T
        candidate = reused[ix] @ model.item.weight[2:].T
        maximum = max(maximum, float((candidate - original).abs().max()))
        errors = ~torch.isclose(candidate, original, atol=1e-5, rtol=1e-4)
        failures += int(errors.sum())
        affected += int(errors.any(dim=1).sum())
        old, new = canonical_topk(original), canonical_topk(candidate)
        top_errors += int(errors.gather(1, torch.from_numpy(old)).sum())
        order_changes += int((old != new).any(axis=1).sum())
        top_ten_changes += int((old[:, :10] != new[:, :10]).any(axis=1).sum())
        membership_changes += int((np.sort(old, axis=1) != np.sort(new, axis=1)).any(axis=1).sum())
    return {"sample_windows": len(indices), "items_per_window": model.item.num_embeddings - 2,
            "max_absolute_error": maximum, "scores_outside_tolerance": failures, "atol": 1e-5, "rtol": 1e-4,
            "windows_outside_tolerance": affected, "errors_among_reference_top100": top_errors,
            "top10_order_changes": top_ten_changes, "top100_order_changes": order_changes,
            "top100_membership_changes": membership_changes}


@torch.inference_mode()
def measure(model, windows, users):
    """Preserve each user's true cache trajectory across randomized timing blocks."""
    plain = PrefixEncoder(model)
    sequences = torch.as_tensor(windows, dtype=torch.long)
    rng = np.random.default_rng(SEED)
    methods = ["native", "rebuild", "reuse"]
    times = {key: [] for key in methods}
    outputs = {key: torch.empty((len(windows), model.item.embedding_dim)) for key in methods}
    stores = {key: {} for key in ("rebuild", "reuse")}

    def run(method, start, stop):
        for i in range(start, stop):
            if method == "native":
                out = model(sequences[i:i + 1])
            else:
                user, store = int(users[i]), stores[method]
                prior = store.get(user) if method == "reuse" else None
                entry = plain.update(windows[i], sequences[i:i + 1], prior)
                store[user] = entry
                out = entry[2]
            outputs[method][i] = out[0]

    for key in methods:
        run(key, 0, min(len(windows), 64))
    for store in stores.values():
        store.clear()
    for start in range(0, len(windows), BLOCK_SIZE):
        end = min(start + BLOCK_SIZE, len(windows))
        for key in rng.permutation(methods).tolist():
            begin = time.perf_counter_ns()
            run(key, start, end)
            times[key].append((time.perf_counter_ns() - begin) / 1e6)
        if start % (BLOCK_SIZE * 100) == 0:
            print(f"Processed {end}/{len(windows)} requests per path", flush=True)

    checks = {}
    for key in ("rebuild", "reuse"):
        ref, actual = outputs["native"], outputs[key]
        within = torch.isclose(actual, ref, atol=1e-5, rtol=1e-5).all(dim=1)
        checks[key] = {"within_tolerance": int(within.sum()), "atol": 1e-5, "rtol": 1e-5,
                       "max_absolute_error": float((actual - ref).abs().max())}
    # Sample actual reuses separately so the score check cannot be dominated by rebuilds.
    order = np.argsort(users, kind="stable")
    adjacent = users[order[1:]] == users[order[:-1]]
    first, second = order[:-1][adjacent], order[1:][adjacent]
    kept = np.logical_and.accumulate(windows[first] == windows[second], axis=1)
    eligible = second[(kept & (windows[second] != 0)).any(1)]
    sample = np.random.default_rng(SEED).choice(eligible, min(len(eligible), 256), replace=False)
    score_check = validate_scores(model, outputs["native"], outputs["reuse"], sample)
    full_check = validate_scores(model, outputs["native"], outputs["reuse"], eligible)
    equivalent = all(row["within_tolerance"] == len(windows) for row in checks.values())
    equivalent = equivalent and score_check["scores_outside_tolerance"] == full_check["scores_outside_tolerance"] == 0
    return {
        "checks": checks, "score_check": score_check, "all_reuse_scores": full_check, "within_tolerance": equivalent,
        "requests_per_path": len(windows), "warmup_per_path": min(64, len(windows)),
        "block_size": BLOCK_SIZE, "blocks": len(times["native"]), "shuffle_seed": SEED,
        "mean_ms": {name: sum(values) / len(windows) for name, values in times.items()},
        "time_scope": "CPU B=1 update from in-memory IDs through final vector, including cache maintenance. No item scoring.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path, default=ROOT / "reports/experiments/aligned-kv/results.json")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose an unused report path")
    proof = json.loads(REFERENCE.read_text())
    cfg = proof["config"]
    folder, checkpoint = args.inputs / cfg["output"], args.inputs / cfg["checkpoint"]
    raw = folder / "replay.npz"
    if (cfg["splits"] != ["controller_train", "policy_valid"] or checksum(raw) != proof["replay_sha256"]
            or checksum(checkpoint) != proof["checkpoint_sha256"]):
        raise ValueError("Expected the frozen CE1k development stream and checkpoint")
    metadata = json.loads((folder / "results.json").read_text())
    if checksum(folder / "results.json") != json.loads((ROOT / "configs/experiments/controller-mlp-ce1k.json").read_text())["policy_results_sha256"]:
        raise ValueError("Reference policy order changed")
    names = [p["name"] for p in metadata["policies"]]
    with np.load(raw) as stream:
        take = stream["split_idx"] == 2
        windows, users, times = (stream[k][take] for k in ("queries", "users", "timestamp"))
        if (np.any(stream["last_input_timestamp"][take] >= times) or np.any(np.diff(times) < 0)
                or np.any(times < 24185605) or np.any(times >= 24790405)):
            raise ValueError("Expected chronological strict-past PV windows")
        flags = stream["refresh"][[names.index(p) for p in POLICIES]][:, take]
    if not flags[0].all():
        raise ValueError("Expected a refresh at every request for the timing reference")
    summary = {k: prefix_summary(windows, users, refresh) for k, refresh in zip(POLICIES, flags, strict=True)}

    torch.set_num_threads(1)
    model, config = load_student(checkpoint.parent, "cpu")
    frozen = state_digest(model)
    torch.manual_seed(config["seed"])
    initial = make_model(config, None, model.item.num_embeddings - 2)
    same_unk = torch.equal(initial.item.weight[1], model.item.weight[1])
    del initial
    result = measure(model, windows, users)
    if state_digest(model) != frozen:
        raise ValueError("Encoder weights changed")
    write(args.report, {"split": "policy_valid", "users": len(np.unique(users)), "policies": summary,
                        "always": result, "checkpoint_sha256": proof["checkpoint_sha256"],
                        "replay_sha256": proof["replay_sha256"], "unknown_embedding_equals_initial": same_unk,
                        "torch": torch.__version__, "platform": platform.machine(), "threads": 1})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
