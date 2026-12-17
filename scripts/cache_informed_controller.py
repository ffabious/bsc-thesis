"""List-aware refresh control with strictly historical track and continuation features."""

import math

import duckdb
import numpy as np

from cache_ranker import (FIT_END, PV_START, REPORT, SPLIT_START, TUNE_START, candidate_features, predictor,
                          read)
from cached_candidates import top_list
from history_candidates import HistoryCandidates
from refresh_controller import FEATURES, HistoryFeatures

DAY = 86400
EXTRA = ["last_count_in_prior_window", "repeated_last_play", "log_train_successors", "modal_train_share",
         "cached_gain_last", "cached_gain_penultimate", "cached_gain_last_local_successor",
         "cached_gain_modal_train_successor", "same_last_as_cached", "last_in_cached100"]
QUANTILES = [0., .1, .25, .4, .5, .6, .7, .75, .8, .85, .9, .95, .99, 1.]
DISCOUNTS = np.r_[0., 1 / np.log2(np.arange(2, 12))]
CONFIG = {"model_seed": 42, "max_epochs": 100, "patience": 5}


def boundaries(ranker):
    if ranker == "ce1k":
        return SPLIT_START, FIT_END, TUNE_START, PV_START
    if ranker == "history":
        return TUNE_START, TUNE_START + 2 * DAY, TUNE_START + 3 * DAY, PV_START
    raise ValueError(f"Unknown ranker {ranker}")


def substream(stream, start, end):
    """Reset the cache but retain each user's strict-past window at the first request."""
    times = stream["timestamp"]
    if start < SPLIT_START or end > PV_START + 7 * DAY or end <= start:
        raise ValueError("This reader can only evaluate development windows")
    lo, hi = np.searchsorted(times, [start, end])
    if not lo < hi or np.any(np.diff(times) < 0):
        raise ValueError("A nonempty chronological interval is required")
    result = {k: stream[k][lo:hi] for k in ("users", "queries", "timestamp", "history", "last_input_timestamp",
                                           "group_size", "split_idx")}
    req = stream["target_request"]
    take = (req >= lo) & (req < hi)
    result["target_request"] = req[take] - lo
    for key in ["targets", "target_event_ids"]:
        result[key] = stream[key][take]
    if np.any(result["last_input_timestamp"] >= result["timestamp"]):
        raise ValueError("The request includes observations at its own timestamp")
    return result, slice(lo, hi), take


def activity_prefix(stream, data, start):
    if start == SPLIT_START:
        with duckdb.connect(config={"threads": 2}) as db:
            row = db.execute("SELECT user_idx, timestamp FROM read_parquet(?) WHERE timestamp >= ? AND timestamp < ?",
                             [str(data / "events/model_valid.parquet"), start - DAY, start]).fetchnumpy()
        return row["user_idx"], row["timestamp"]
    select = (stream["timestamp"] >= start - DAY) & (stream["timestamp"] < start)
    return tuple(np.repeat(stream[k][select], stream["group_size"][select]) for k in ("users", "timestamp"))


class HistoryRanker:
    """H11, with the same callable for batched replay and one-request timing."""

    def __init__(self, lookup, model=None):
        self.lookup = lookup
        self.retriever = HistoryCandidates(lookup)
        self.predict = predictor(model or read(REPORT / "history-ranker/model.json"))

    def __call__(self, windows):
        base = np.stack([self.retriever.get(window) for window in windows])
        zeros = np.zeros(len(base), dtype=np.int64)
        ids, features, _, _ = candidate_features(self.lookup, base, windows, zeros, zeros)
        return top_list(ids, self.predict(features)) - 2


def history_rankings(windows, lookup):
    ranker = HistoryRanker(lookup)
    lists = np.empty((len(windows), 100), dtype=np.int32)
    for begin in range(0, len(windows), 512):
        sl = slice(begin, begin + 512)
        lists[sl] = ranker(windows[sl])
    return lists


def _discount(row, item):
    if item < 2:
        return 0.
    try:
        index = row.index(item - 2, 0, 10)
    except ValueError:
        return 0.
    return DISCOUNTS[index + 1]


class CacheFeatures(HistoryFeatures):
    """Reuse the age features. List inputs use zero-based column IDs, histories use item indices."""

    def __init__(self, stream, prefix_users, prefix_times, lookup, lists):
        super().__init__(stream, prefix_users, prefix_times)
        self.lookup, self.lists = lookup, lists
        if lists.shape != (len(stream["users"]), 100):
            raise ValueError("A single cached list is required for every potential refresh")

    def row(self, i, previous, cached_list=None):
        base = super().row(i, previous)
        x = self.stream["queries"][i].tolist()
        last, penultimate = x[-1], x[-2]
        past = x[:-1]
        count = past.count(last) if last >= 2 else 0
        successor = x[-1 - past[::-1].index(last)] if count else 0
        modal = int(self.lookup.ids[last, 0])
        total = int(self.lookup.totals[last])
        old = int(self.stream["queries"][previous, -1])
        cached = (self.lists[previous] if cached_list is None else cached_list).tolist()
        extra = [math.log1p(count), float(last >= 2 and last == penultimate), math.log1p(total),
                 self.lookup.counts[last, 0] / max(total, 1), _discount(cached, last),
                 _discount(cached, penultimate), _discount(cached, successor), _discount(cached, modal),
                 float(last >= 2 and last == old), float(last >= 2 and last - 2 in cached)]
        return np.concatenate((base, extra))

    def matrix(self, requests, previous):
        result = np.empty((len(requests), len(FEATURES) + len(EXTRA)), dtype=np.float64)
        for start in range(0, len(requests), 16384):
            sl = slice(start, start + 16384)
            idx, prev = requests[sl], previous[sl]
            if (np.any(prev < 0) or np.any(prev >= idx)
                    or np.any(self.stream["users"][idx] != self.stream["users"][prev])
                    or np.any(self.stream["timestamp"][prev] >= self.stream["timestamp"][idx])
                    or np.any(self.stream["split_idx"][idx] != self.stream["split_idx"][prev])):
                raise ValueError("A training feature reached another user, split or future request")
            base = super().matrix(idx, prev)
            x = self.stream["queries"][idx]
            last, penultimate = x[:, -1], x[:, -2]
            past = (x[:, -2::-1] == last[:, None]) & (last[:, None] >= 2)
            count = past.sum(axis=1)
            successor = np.where(count > 0, x[np.arange(len(x)), -1 - past.argmax(1)], 0)
            total = self.lookup.totals[last].astype(float)
            cached = self.lists[prev]
            probes = np.stack((last, penultimate, successor, self.lookup.ids[last, 0]), axis=1).astype(np.int64)
            match = (probes[:, :, None] - 2 == cached[:, None, :10]) & (probes[:, :, None] >= 2)
            discounts = DISCOUNTS[np.where(match.any(2), match.argmax(2)+1, 0)]
            rich = np.column_stack((np.log1p(count), (last == penultimate) & (last >= 2),
                                    np.log1p(total), self.lookup.counts[last, 0] / np.maximum(total, 1),
                                    discounts, (last == self.stream["queries"][prev, -1]) & (last >= 2),
                                    ((last[:, None].astype(np.int64)-2 == cached).any(1)) & (last >= 2)))
            result[sl] = np.column_stack((base, rich))
        return result


def threshold_candidates(model, x, weights):
    from refresh_controller import predict_matrix
    predictions = predict_matrix(model, x)
    order = predictions.argsort()
    thresholds = np.interp(QUANTILES, np.cumsum(weights[order]) / weights.sum(), predictions[order])
    result = []
    for q, t in zip(QUANTILES, thresholds):
        if not any(row["threshold"] == t for row in result):
            result.append({"name": f"q{round(100*q):03d}", "quantile": q, "threshold": float(t)})
    return result
