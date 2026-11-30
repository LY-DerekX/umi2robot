"""Closed nanosecond intervals: never splice across an excluded instant."""
from __future__ import annotations

import numpy as np


def usable_intervals(t0_ns: int, t1_ns: int, invalid_intervals=()) -> list[tuple[int, int]]:
    """Subtract closed invalid intervals, preserving one-nanosecond cuts."""
    if t1_ns < t0_ns:
        return []
    bad = []
    for x in invalid_intervals:
        a, b = (x["t0_ns"], x["t1_ns"]) if isinstance(x, dict) else x[:2]
        if a > b:
            raise ValueError("Invalid interval is reversed")
        a, b = max(int(a), int(t0_ns)), min(int(b), int(t1_ns))
        if a <= b:
            bad.append((a, b))
    out, cursor = [], int(t0_ns)
    for a, b in sorted(bad):
        if a > cursor:
            out.append((cursor, a - 1))
        cursor = max(cursor, b + 1)
    if cursor <= t1_ns:
        out.append((cursor, int(t1_ns)))
    return out


def true_runs(mask: np.ndarray):
    """Return half-open index ranges of consecutive true values."""
    edges = np.diff(np.r_[False, np.asarray(mask, bool), False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))
