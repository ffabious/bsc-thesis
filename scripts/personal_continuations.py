"""Small per-listener state for tracks outside the recommender's current window."""

import sys
import time
from collections import OrderedDict, defaultdict

import duckdb
import numpy as np

from blend_sasrec import checksum
from cache_ranker import PV_END, PV_START


class Continuations:
    """IDs in the history and memory start at two. Returned lists store zero-based columns."""

    __slots__ = ("limit", "links", "last", "single_only")

    def __init__(self, limit, last=0, pairs=(), single_only=False):
        if limit < 1:
            raise ValueError("A positive memory limit is required")
        self.limit, self.last, self.single_only = limit, last, single_only
        self.links = OrderedDict(pairs)
        if len(self.links) > limit:
            raise ValueError("The initial state is too large")

    def observe(self, item, group_size):
        """Call only after returning the prediction for the entire timestamp group."""
        current = 0 if self.single_only and group_size != 1 else item
        if self.last >= 2 and current >= 2:
            self.links[self.last] = current
            self.links.move_to_end(self.last)
            if len(self.links) > self.limit:
                self.links.popitem(last=False)
        self.last = current

    def revise(self, base, window, promote=True, tail=16):
        """Return a separate list. Never write the correction back to the ranker's own cache."""
        if len(base) != 100 or not 0 <= tail <= 16 or len(window) > 50:
            raise ValueError("Expected 100 ranked columns, at most 50 history items and at most 16 additions")
        result = base.tolist()
        recent = {i-2 for i in window.tolist() if i >= 2}
        keep = set(result[:10]) | recent
        used = set(result) | recent
        candidate = self.links.get(self.last, 0) - 2
        moved = promote and candidate >= 0 and candidate not in recent and candidate not in result[:2]
        insert = moved and candidate not in used
        if moved:
            if not insert:
                result.remove(candidate)
            result.insert(1, candidate)
            used.add(candidate)
        extra = []
        if tail:
            for origin in reversed(self.links):
                column = origin-2
                if column not in used:
                    extra.append(column)
                    if len(extra) == tail:
                        break
        remove = len(result) + len(extra) - 100
        if remove:
            for j in range(len(result)-1, 9, -1):
                if result[j] not in keep:
                    del result[j]
                    remove -= 1
                    if remove == 0:
                        break
            if remove:
                raise ValueError("Cannot preserve the top ten and protected history")
        result.extend(extra)
        return np.asarray(result, dtype=np.int32), moved, insert, len(extra)

    def bytes(self):
        # Account for individual IDs as separate Python integers, excluding allocator fragmentation.
        return (sys.getsizeof(self) + sys.getsizeof(self.links) + sys.getsizeof(self.last)
                + sum(sys.getsizeof(x) + sys.getsizeof(y) for x, y in self.links.items()))


def prepare(data, proof, stream):
    """Select the last update of each needed key before PV, reading no future outcome columns."""
    start = time.perf_counter()
    if not (PV_START <= stream["timestamp"].min() <= stream["timestamp"].max() < PV_END):
        raise ValueError("This evaluation only supports policy validation")
    paths = [f"events/{name}.parquet" for name in ("train", "model_valid", "controller_train", "policy_valid")]
    for rel in paths:
        if checksum(data / rel) != proof["used_data_files_sha256"][rel]:
            raise ValueError(f"{rel} changed")
    return prepare_period(data, paths, stream, PV_START, start)


def prepare_period(data, paths, stream, boundary, start, *, singleton_check=True):
    """Construct memory from earlier splits and align the current observations separately."""
    if len(paths) < 2 or stream["timestamp"].min() < boundary:
        raise ValueError("A prior period and a later evaluation stream are required")
    active = np.unique(stream["users"]).astype(np.int64)
    with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as db:
        db.read_parquet([str(data / name) for name in paths[:-1]]).create_view("prior")
        db.execute("""
            CREATE TEMP TABLE groups_before AS
            SELECT user_idx, timestamp, arg_max(item_idx, event_id) AS item, count(*) AS size
            FROM prior WHERE timestamp < ? AND user_idx IN (SELECT unnest(?))
            GROUP BY user_idx, timestamp
        """, [boundary, active.tolist()])
        latest = db.sql("""
            SELECT user_idx, arg_max(item, timestamp), arg_max(size, timestamp), max(timestamp)
            FROM groups_before GROUP BY user_idx
        """).fetchall()
        before = {user: (item, size, t) for user, item, size, t in latest}
        db.execute("""
            CREATE TEMP TABLE transitions AS
            SELECT user_idx, timestamp, lag(item) OVER w AS x, item AS y,
                   size = 1 AND lag(size) OVER w = 1 AS single
            FROM groups_before WINDOW w AS (PARTITION BY user_idx ORDER BY timestamp)
        """)
        seeds = {}
        capacities = [(False, 512), (True, 128)] if singleton_check else [(False, 512)]
        for single_only, limit in capacities:
            rows = db.execute("""
                WITH latest AS (
                    SELECT user_idx, timestamp, x, y FROM transitions
                    WHERE x >= 2 AND y >= 2 AND (? = false OR single)
                    QUALIFY row_number() OVER (PARTITION BY user_idx, x ORDER BY timestamp DESC) = 1
                )
                SELECT user_idx, x, y FROM latest
                QUALIFY row_number() OVER (PARTITION BY user_idx ORDER BY timestamp DESC) <= ?
                ORDER BY user_idx, timestamp
            """, [single_only, limit]).fetchall()
            groups = defaultdict(list)
            for user, x, y in rows:
                groups[user].append((x, y))
            seeds[single_only] = dict(groups)
        prefix_seconds = time.perf_counter() - start
        # The current item is delivered to observe(), never to revise().
        targets = db.execute("""
            SELECT user_idx, timestamp, arg_max(item_idx, event_id) AS item, count(*) AS size
            FROM read_parquet(?) GROUP BY user_idx, timestamp ORDER BY timestamp, user_idx
        """, [str(data / paths[-1])]).fetchnumpy()
    order = np.lexsort((stream["users"], stream["timestamp"]))
    for col, field in (("user_idx", "users"), ("timestamp", "timestamp"), ("size", "group_size")):
        np.testing.assert_array_equal(targets[col], stream[field][order])
    observed = np.empty(len(order), dtype=np.int32)
    observed[order] = targets["item"]
    previous = {u: before[u] for u in active}
    for i, user in enumerate(stream["users"]):
        item, _, t = previous[user]
        if (item != stream["queries"][i, -1] or t != stream["last_input_timestamp"][i]
                or t >= stream["timestamp"][i]):
            raise ValueError("Past state does not match the strict replay")
        previous[user] = observed[i], stream["group_size"][i], stream["timestamp"][i]
    return (before, seeds), observed, prefix_seconds


def initialize(start, capacity=128, single_only=False):
    before, seeds = start
    if capacity not in (32, 128, 512) or (single_only and capacity > 128):
        raise ValueError("Capacity exceeds the prepared prefix")
    result = {}
    for u, (last, size, _) in before.items():
        key = 0 if single_only and size != 1 else last
        result[u] = Continuations(capacity, key, seeds[single_only].get(u, [])[-capacity:], single_only)
    return result


def footprint(states):
    rows = np.array([[len(s.links), s.bytes()] for s in states.values()])
    return {"users": len(rows), "mean_pairs": float(rows[:, 0].mean()), "max_pairs": int(rows[:, 0].max()),
            "mean_python_bytes": float(rows[:, 1].mean()), "max_python_bytes": int(rows[:, 1].max()),
            "mean_id_bytes": float(8*rows[:, 0].mean()+4), "max_id_bytes": int(8*rows[:, 0].max()+4)}
