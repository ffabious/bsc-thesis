"""H11: a deterministic alternative to a cached sequential encoder for retrieval."""

import numpy as np


class HistoryCandidates:
    """Combine the current suffix, time-decayed training transition counts and popularity."""

    def __init__(self, lookup, length=50):
        self.lookup = lookup
        self.decay = np.exp2(-np.arange(length) / 10.)
        ids = np.arange(2, len(lookup.population))
        self.popular = ids[np.lexsort((ids, -lookup.population[2:]))[:100]].tolist()
        if len(self.popular) != 100:
            raise ValueError("The training catalog needs at least 100 tracks")

    def get(self, window):
        recent = window[::-1]
        if len(recent) != len(self.decay):
            raise ValueError("Unexpected history width")
        # Dict preserves recency even when the sequence contains repeated items.
        result = dict.fromkeys(i for i in recent.tolist() if i >= 2)
        lookup = self.lookup
        ids = lookup.ids[recent].ravel()
        voters = self.decay / np.maximum(lookup.totals[recent], 1)
        weights = (voters[:, None] * lookup.counts[recent]).ravel()
        values, inverse = np.unique(ids, return_inverse=True)
        scores = np.bincount(inverse, weights=weights)
        eligible = values >= 2
        # The unique values are ascending, so a stable sort gives smaller IDs precedence.
        order = np.argsort(-scores[eligible], kind="stable")
        for item in values[eligible][order].tolist():
            result[item] = None
            if len(result) == 100:
                break
        if len(result) < 100:
            for item in self.popular:
                result[item] = None
                if len(result) == 100:
                    break
        return np.fromiter(result, dtype=np.int32, count=100)


class HistoryLists:
    """Same zero-based convention as saved CE top-100 arrays. Materialize requested rows only."""

    def __init__(self, windows, retriever):
        self.windows = windows
        self.retriever = retriever

    def __getitem__(self, rows):
        requests, inverse = np.unique(rows, return_inverse=True)
        ids = np.empty((len(requests), 100), dtype=np.int32)
        for i, request in enumerate(requests):
            ids[i] = self.retriever.get(self.windows[request])
        return ids[inverse] - 2


def history_stream(stream, lookup):
    result = dict(stream)
    result.pop("cached_ranks", None)
    result.update(refs=np.arange(len(stream["users"]), dtype=np.int32),
                  refresh=np.ones(len(stream["users"]), dtype=bool),
                  lists=HistoryLists(stream["queries"], HistoryCandidates(lookup)))
    return result


def fill_from_cache(base, windows):
    """Keep distinct known recent tracks, then fill to 100 from the cached list."""
    joined = np.concatenate((windows[:, ::-1], base), axis=1)
    # Stable first occurrence in each row. Cumulative ranks pack the first 100 without padding.
    order = joined.argsort(axis=1, kind="stable")
    values = np.take_along_axis(joined, order, axis=1)
    first = np.ones_like(values, dtype=bool)
    first[:, 1:] = values[:, 1:] != values[:, :-1]
    kept = np.zeros_like(first)
    np.put_along_axis(kept, order, first & (values >= 2), axis=1)
    if np.any(kept.sum(1) < 100):
        raise ValueError("Cache does not contain 100 distinct known tracks")
    return joined[kept & (np.cumsum(kept, axis=1) <= 100)].reshape(len(joined), 100)
