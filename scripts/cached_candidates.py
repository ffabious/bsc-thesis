"""Small, causal candidate sets for requests between full history refreshes."""

import duckdb
import numpy as np
import torch

from list_cache import canonical_topk

OUTSIDE = 1_000_000


def train_successors(data, width, k=16):
    """Count positive successors of the last track in the strictly previous time group."""
    if width < 3 or k < 1:
        raise ValueError("Expected a nonempty vocabulary and a positive neighbor count")
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as db:
        db.read_parquet(str(data / "events/train.parquet")).create_view("listens")
        rows = db.execute("""
            WITH groups AS (
                SELECT user_idx, timestamp, arg_max(item_idx, event_id) AS last_item
                FROM listens GROUP BY user_idx, timestamp
            ), histories AS (
                SELECT user_idx, timestamp,
                       lag(last_item) OVER (PARTITION BY user_idx ORDER BY timestamp) AS origin
                FROM groups
            ), counts AS (
                SELECT origin, item_idx, count(*) AS frequency
                FROM listens JOIN histories USING (user_idx, timestamp)
                WHERE is_target AND origin >= 2 AND item_idx >= 2
                GROUP BY origin, item_idx
            )
            SELECT origin, item_idx, frequency,
                   sum(frequency) OVER (PARTITION BY origin) AS total,
                   row_number() OVER (PARTITION BY origin ORDER BY frequency DESC, item_idx) AS pos
            FROM counts QUALIFY pos <= ?
        """, [k]).fetchnumpy()
    ids = np.zeros((width, k), dtype=np.int32)
    counts = np.zeros_like(ids)
    totals = np.zeros(width, dtype=np.int32)
    origin, slot = rows["origin"], rows["pos"] - 1
    ids[origin, slot] = rows["item_idx"]
    counts[origin, slot] = rows["frequency"]
    totals[origin] = rows["total"]
    return ids, counts, totals


def candidates(base, history, successors=None, add_latest=True):
    """Return one row per request in ID order. Zero marks unused slots."""
    parts = [base]
    if add_latest:
        parts.append(history[:, -2:])
    if successors is not None:
        parts.append(successors[history[:, -1]])
    joined = np.sort(np.concatenate(parts, axis=1), axis=1)
    joined[:, 1:] = np.where(joined[:, 1:] == joined[:, :-1], 0, joined[:, 1:])
    joined[joined < 2] = 0
    return joined


def top_list(ids, scores, k=100):
    """Inputs contain distinct known IDs in ascending order, with gaps marked by zero."""
    if ids.shape != scores.shape or np.any((ids >= 2).sum(axis=1) < k):
        raise ValueError("Not enough distinct candidates")
    order = np.argsort(np.where(ids >= 2, -scores, np.inf), axis=1, kind="stable")[:, :k]
    return np.take_along_axis(ids, order, axis=1)


def ranks_from_list(lists, requests, targets):
    """One contribution per eligible target, allowing multiple targets per request."""
    matches = lists[requests] == targets[:, None]
    return np.where(matches.any(1), matches.argmax(1) + 1, OUTSIDE).astype(np.int32)


class CatalogStats:
    """Full-catalog normalization for a small subset of scores, with frozen item weights."""

    def __init__(self, weights):
        self.items = weights
        known = weights[2:].astype(np.float64)
        mean = known.mean(0)
        known -= mean
        self.mean = mean.astype(np.float32)
        self.cov = (known.T @ known / len(known)).astype(np.float32)

    def scale(self, vectors):
        mean = vectors @ self.mean
        var = np.einsum("bi,bi->b", vectors @ self.cov, vectors)
        return mean[:, None], np.sqrt(np.maximum(var, 0)).clip(1e-8)[:, None]

    def scores(self, vectors, ids):
        mean, std = self.scale(vectors)
        raw = np.einsum("bid,bd->bi", self.items[ids], vectors)
        return (raw - mean) / std


@torch.inference_mode()
def encode_lists(model, inputs, batch_size=256):
    """Return vectors and top-100 item indices, including the two reserved-index offset."""
    vectors = np.empty((len(inputs), model.item.embedding_dim), dtype=np.float32)
    lists = np.empty((len(inputs), 100), dtype=np.int32)
    for begin in range(0, len(inputs), batch_size):
        take = slice(begin, begin + batch_size)
        query = model(torch.as_tensor(inputs[take], dtype=torch.long))
        vectors[take] = query.numpy()
        lists[take] = canonical_topk(query @ model.item.weight[2:].T) + 2
    return vectors, lists


def before_refresh(users, split, refs):
    """Previous cache reference before the current decision. No cache crosses a split."""
    order = np.lexsort((np.arange(len(users)), split, users))
    before = np.full(len(users), -1, dtype=np.int32)
    first, second = order[:-1], order[1:]
    same = (users[first] == users[second]) & (split[first] == split[second])
    before[second[same]] = refs[first[same]]
    return before
