"""Non-neural rankings using the same personal state as the continuation experiment."""

import numpy as np

RULES = ("recency", "personal", "personal_global")


def personal_ranking(profile, window, lookup, popular, rule):
    if rule not in RULES or profile.last != window[-1]:
        raise ValueError("Invalid rule or inconsistent last item")
    result = {}
    if rule != "recency":
        next_item = profile.links.get(profile.last)
        if next_item is not None:
            result[next_item] = None
    for item in window[::-1].tolist():
        if item >= 2:
            result[item] = None
    if rule == "personal_global":
        for item in lookup.ids[profile.last].tolist():
            if item >= 2:
                result[item] = None
    for item in reversed(profile.links):
        result[item] = None
        if len(result) == 100:
            break
    if len(result) < 100:
        for item in popular:
            result[item] = None
            if len(result) == 100:
                break
    if len(result) != 100:
        raise ValueError("Could not return a full list")
    return np.fromiter(result, count=100, dtype=np.int32)-2


def check_ranking(profile, window, lookup, popular, rule, output):
    """Independently assign priorities and sort a materialized union of candidate IDs."""
    sources = []
    if rule in ("personal", "personal_global"):
        sources.append([profile.links.get(profile.last, 0)])
    sources.append(window.tolist()[::-1])
    if rule == "personal_global":
        sources.append(list(lookup.ids[profile.last]))
    sources.extend((list(profile.links)[::-1], popular))
    priority = {}
    for i, group in enumerate(sources):
        for j, track in enumerate(group):
            if track >= 2:
                priority[track] = min((i, j), priority.get(track, (len(sources), 0)))
    expected = sorted(priority, key=priority.get)[:100]
    np.testing.assert_array_equal(output, np.asarray(expected, dtype=np.int32)-2)
