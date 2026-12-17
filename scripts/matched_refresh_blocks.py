"""One causal refresh per three-request block, with matched controller capacity."""

import numpy as np

from cache_informed_controller import FEATURES
from refresh_controller import make_predictor

GROUPS = ("age", "context", "agreement", "all")
SLOTS = ("first", "second", "third")


def keep_columns(group):
    if group not in GROUPS:
        raise ValueError(f"Unknown ablation {group}")
    return np.array([True] * len(FEATURES) + [group in ("context", "all")] * 4
                    + [group in ("agreement", "all")] * 6)


def complete_blocks(users):
    """Used for reporting only. A decision does not observe how many requests are left."""
    _, inverse, count = np.unique(users, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    starts = np.cumsum(count) - count
    index = np.empty(len(users), dtype=np.int64)
    index[order] = np.arange(len(order)) - np.repeat(starts, count)
    return index <= 3 * ((count[inverse] - 1) // 3)


def allocate(users, score=None, threshold=None, position=None):
    """Initialize each user, then spend once in each block. Accept streams of any length."""
    if (score is None) == (position is None):
        raise ValueError("Provide either an online score or a fixed slot")
    if position is not None and position not in (0, 1, 2):
        raise ValueError("Fixed slot must be in [0,2]")
    previous, seen = {}, {}
    refs = np.empty(len(users), dtype=np.int32)
    updates = np.zeros(len(users), dtype=bool)
    used = {}
    for i, user in enumerate(users):
        count = seen.get(user, 0)
        if count == 0:
            update = True
        else:
            slot = (count - 1) % 3
            if slot == 0:
                used[user] = False
            if position is not None:
                update = slot == position
            else:
                update = not used[user] and (slot == 2 or score(i, previous[user]) > threshold)
            if update:
                used[user] = True
        if update:
            previous[user] = i
        refs[i] = previous[user]
        updates[i] = update
        seen[user] = count + 1
    return refs, updates


def cached_score(features, group, model):
    """During offline selection, memoize identical (request, prior state) evaluations only."""
    active = keep_columns(group)
    predict = make_predictor(model)
    cache = {}

    def score(i, previous):
        key = (i, int(previous))
        if key not in cache:
            row = features.row(i, previous)
            row[~active] = 0.
            cache[key] = predict(row)
        return cache[key]
    return score


def ranks_for(stream, lists, refs):
    req = stream["target_request"]
    if np.any(refs > np.arange(len(refs))) or not np.array_equal(stream["users"][refs], stream["users"]):
        raise ValueError("Policy crossed users or used later windows")
    matches = lists[refs[req]] == (stream["targets"].astype(np.int64) - 2)[:, None]
    return np.where(matches.any(1), matches.argmax(1) + 1, 1_000_000).astype(np.int32)


def quota_check(users, update, eligible):
    keys, inverse = np.unique(users, return_inverse=True)
    n = np.bincount(inverse, minlength=len(keys))
    actual = np.bincount(inverse[update & eligible], minlength=len(keys))
    expected = 1 + (n-1)//3
    if not np.array_equal(actual, expected):
        raise ValueError("Matched update quota failed for at least one listener")
    return int(actual.sum())
