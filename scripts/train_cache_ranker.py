#!/usr/bin/env python3
"""Train the lightweight H10 reranker on reachable CT events. No policy validation or test."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch import nn

from blend_sasrec import checksum
from cache_ranker import (FEATURES, FIT_END, TUNE_START, PV_START, Lookup, evaluate_ranker, fit_arrays,
                          load_development, predictor)
from history_candidates import history_stream
from replay_sasrec import quality
from run_sasrec import ROOT, memory, write


def fit(train, validation):
    x, valid, targets = train[0]
    vx, vv, vy = validation[0]
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(len(FEATURES), 16), nn.ReLU(), nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    generator = np.random.default_rng(42)
    best = None
    curve = []
    for epoch in range(1, 21):
        model.train()
        order = generator.permutation(len(x))
        loss_sum = 0.
        for begin in range(0, len(order), 512):
            ix = order[begin:begin+512]
            optimizer.zero_grad(set_to_none=True)
            out = model(x[ix]).squeeze(-1).masked_fill(~valid[ix], -torch.inf)
            loss = F.cross_entropy(out, targets[ix])
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(ix)
        with torch.no_grad():
            model.eval()
            scores = model(vx).squeeze(-1).masked_fill(~vv, -torch.inf)
            actual = scores.gather(1, vy[:, None])
            ranks = 1 + (scores > actual).sum(1) + ((scores == actual) & (torch.arange(scores.shape[1]) < vy[:, None])).sum(1)
            ndcg = float(torch.where(ranks <= 10, 1 / torch.log2(1 + ranks.double()), 0.).sum()) / validation[1]
            row = {"epoch": epoch, "train_loss": loss_sum / len(order), "early_ndcg@10": ndcg}
            print(row, flush=True)
            curve.append(row)
            if best is None or ndcg > best["early_ndcg@10"]:
                best = {**row, "features": FEATURES, "weights": [p.detach().tolist() for p in model.parameters()]}
            if epoch - best["epoch"] >= 3:
                break
    model.load_state_dict({k: torch.tensor(v) for k, v in zip(model.state_dict(), best["weights"], strict=True)})
    with torch.no_grad():
        batch, reference = vx[:256], predictor(best)(vx[:256].numpy())
        np.testing.assert_allclose(reference, model(batch).squeeze(-1).numpy(), rtol=2e-5, atol=1e-5)
    return best, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--history-only", action="store_true", help="Replace the encoder with history and train transitions")
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / "reports/experiments" / ("history-ranker" if args.history_only else "cache-ranker")
    if args.output.exists():
        parser.error("Choose a new report directory")
    torch.set_num_threads(2)
    started = time.monotonic()
    stream, _, data, proof = load_development(args.inputs)
    lookup = Lookup.from_train(data)
    if args.history_only:
        stream = history_stream(stream, lookup)
    times = stream["timestamp"]
    train = fit_arrays(stream, lookup, np.flatnonzero(times[stream["target_request"]] < FIT_END))
    early = fit_arrays(stream, lookup, np.flatnonzero((times[stream["target_request"]] >= FIT_END)
                                                      & (times[stream["target_request"]] < TUNE_START)))
    info = {"fit_targets": train[1], "fit_reachable": len(train[0][0]), "early_targets": early[1],
            "early_reachable": len(early[0][0]), "fit_end": FIT_END, "tuning_start": TUNE_START,
            "policy_validation_start": PV_START, "seed": 42, "parameters": 16 * (len(FEATURES) + 1) + 17,
            "training_sha256": proof["used_data_files_sha256"]["events/train.parquet"],
            "replay_sha256": proof["replay_sha256"], "lists_sha256": proof["top100_cache_sha256"],
            "lookup_bytes": lookup.nbytes, "setup_seconds": time.monotonic() - started}
    if args.history_only:
        info.pop("lists_sha256")
        info["retrieval"] = "Recent unique tracks, train successor votes with a ten-event half-life, then train popularity"
    print(info, flush=True)
    fit_started = time.monotonic()
    model, curve = fit(train, early)
    info.update(fit_seconds=time.monotonic() - fit_started, epochs=curve, best_epoch=model["epoch"])
    del train, early
    args.output.mkdir(parents=True)
    write(args.output / "model.json", model)
    info.update(model_sha256=checksum(args.output / "model.json"))
    for name, mask in (("early", (times >= FIT_END) & (times < TUNE_START)),
                       ("tune", (times >= TUNE_START) & (times < PV_START))):
        ranks, _ = evaluate_ranker(stream, lookup, model, mask)
        info[name] = {k: quality(r) for k, r in ranks.items()}
        print(name, info[name], flush=True)
    np.testing.assert_allclose(info["early"]["learned"]["ndcg@10"], model["early_ndcg@10"], rtol=0, atol=1e-12)
    info.update(seconds=time.monotonic() - started, torch=torch.__version__, numpy=np.__version__, **memory("cpu"))
    write(args.output / "training.json", info)


if __name__ == "__main__":
    main()
