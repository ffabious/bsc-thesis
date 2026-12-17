"""Restrict a memory correction to slots occupied by tracks known to have been heard."""

import numpy as np


def protected_list(profile, base, window, *, freeze_recent, add_tail):
    """Only modify the subsequence of certified familiar tracks, in original rank order."""
    if len(base) != 100 or len(window) > 50:
        raise ValueError("Unexpected ranking or history length")
    # Use history IDs throughout this function and convert back only when writing a list.
    items = [x+2 for x in base.tolist()]
    recent = {x for x in window.tolist() if x >= 2}
    candidate = profile.links.get(profile.last, 0)
    editable, disposable = [], []
    for pos, track in enumerate(items):
        if pos == 0:
            continue
        if track in recent:
            if freeze_recent:
                continue
        elif track not in profile.links and track != candidate:
            continue
        editable.append(pos)
        if pos >= 10 and track not in recent and track != candidate:
            disposable.append(pos)
    if not editable:
        return base.copy()
    # Reserve any missing successor first. A slot in the original top ten can never be discarded.
    seen = set(items)
    promote = (candidate >= 2 and candidate != items[0] and candidate not in recent
               and (candidate in seen or bool(disposable)))
    if promote and candidate not in seen:
        items[disposable.pop()] = 0
        seen.add(candidate)
    extras = []
    if add_tail and disposable:
        for track in reversed(profile.links):
            if track not in seen and track not in recent:
                extras.append(track)
                items[disposable.pop()] = 0
                if len(extras) == 16 or not disposable:
                    break
    chosen = [candidate] if promote else []
    chosen.extend(items[j] for j in editable if items[j] and (not promote or items[j] != candidate))
    chosen.extend(extras)
    result = base.copy()
    for pos, track in zip(editable, chosen, strict=True):
        result[pos] = track-2
    return result
