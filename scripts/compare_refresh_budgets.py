#!/usr/bin/env python3
"""Secondary analysis of the common 50% budget on the existing validation measurements."""

import numpy as np

from blend_sasrec import checksum
from cache_ranker import REPORT, read, select_cost_control
from evaluate_cache_informed import Paired, RESULTS, TEMP
from replay_encoder_pairs import terms
from run_sasrec import write


def nominal_control(rows, simple_names):
    simple = [row for row in rows if row["name"] in simple_names]
    always, = [r for r in simple if r["name"] == "always"]
    cap = always["cost"]["estimated_ms_per_request"] * .5
    return select_cost_control(simple, cap)


def main():
    name = RESULTS / "nominal-budget.json"
    if name.exists():
        raise FileExistsError(name)
    policies = {p["name"] for p in read(REPORT / "final-user-holdout/protocol.json")["policies"]}
    result = {}
    for system in ("ce1k", "history"):
        folder = RESULTS / system
        sel = read(folder / "selection.json")
        ct = read(folder / "ct-workloads.json")["summary"]
        control = nominal_control(ct, policies)
        selected = {c["kind"]: c["selection"] for c in sel["budgets"] if c["fraction"] == .5}
        active, baseline = selected["informed"]["candidate"], selected["age"]["candidate"]
        comparison = read(folder / "policy-valid.json")
        file = TEMP / system / "policy_valid.npz"
        if checksum(file) != comparison["ranks_sha256"] or checksum(folder / "selection.json") != comparison["selection_sha256"]:
            raise ValueError("Frozen CT or PV results changed")
        rows = {r["name"]: r for r in comparison["summary"]}
        contrasts = {"common_ceiling": control, "age_only": baseline,
                     "upper_mixture_endpoint": selected["informed"]["mixture"]["right"]}
        with np.load(file) as ranks:
            boot = Paired(ranks["users"])
            result[system] = {"candidate": rows[active], "comparisons": {
                k: {"control": rows[ref], "paired": boot.difference(terms(ranks[active]), terms(ranks[ref]))}
                for k, ref in contrasts.items()}, "checked": boot.checked}
        print(system, active, contrasts, flush=True)
    write(name, result)


if __name__ == "__main__":
    main()
