"""Gripper-opening limits shared by L0, L1 and preparation.

The definition lives once, under ``thresholds.L0.units``:

- ``gripper_range_m``: the nominal ``[low, high]`` opening in metres.
- ``gripper_range_tolerance_m``: an absolute tolerance in metres. It stays ``null`` until a
  tolerance is registered; while it is null, any valid sample outside the nominal range
  rejects the whole recording at L0, as before this option existed.
- ``gripper_range_tolerance_basis``: required with a tolerance, so a number never enters
  the rules without its source (vendor specification, evidence item).

- ``gripper_range_reject_fraction`` (default 0.5): with a registered tolerance, if at least
  this fraction of the valid, finite samples of any one required opening stream lies beyond
  the tolerance, the whole recording is rejected as a systematic error (for example a unit
  or scale error, or a sensor fault) instead of being cut locally. Each stream is judged on
  its own, so a normal stream cannot dilute an abnormal one.

With a registered tolerance, samples within it keep their raw values and are counted, and
only samples beyond it become point invalid intervals that preparation cuts locally.
Values are never clipped. Declared-unit and finiteness errors are ``l0_units``' business and
still reject the whole recording.

The reject fraction is a conservative engineering backstop, not unit verification. Unit errors
that shrink values, recordings that stay near-closed for most of their duration and wrong
values inside the range all pass it; the declared unit still needs its documented source.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

DEFAULT_RANGE_M = (0.0, 0.103)
DEFAULT_REJECT_FRACTION = 0.5
CUT_REASON = "opening_out_of_range"
OPENING_STREAMS = ("width", "target_width")


@dataclass(frozen=True)
class OpeningLimits:
    low: float
    high: float
    tolerance: float | None = None
    basis: str | None = None
    reject_fraction: float = DEFAULT_REJECT_FRACTION    # only acts with a registered tolerance

    @property
    def local(self) -> bool:
        """A tolerance is registered: samples beyond it are cut locally, not per recording."""
        return self.tolerance is not None

    @property
    def bounds(self) -> tuple[float, float]:
        tol = self.tolerance or 0.0
        return self.low - tol, self.high + tol

    def as_dict(self) -> dict:
        """The opening claim itself (range, tolerance, basis): evidence and preparation bind to it."""
        return {"range_m": [self.low, self.high], "tolerance_m": self.tolerance, "tolerance_basis": self.basis}


def _metres(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number of metres, got {value!r}")
    return float(value)


def opening_limits(thresholds: dict | None) -> OpeningLimits:
    """Read and validate the shared definition from the full ``thresholds`` mapping."""
    th = thresholds or {}
    units = (th.get("L0", th) or {}).get("units") or {}
    rng = units.get("gripper_range_m", DEFAULT_RANGE_M)
    if not isinstance(rng, (list, tuple)) or len(rng) != 2:
        raise ValueError(f"gripper_range_m must be [low, high] in metres, got {rng!r}")
    low, high = (_metres(v, "gripper_range_m") for v in rng)
    if not low < high:
        raise ValueError(f"gripper_range_m must have low < high, got {rng!r}")
    repeated = ((th.get("L1") or {}).get("gripper") or {}).get("range_m")
    if repeated is not None and (not isinstance(repeated, (list, tuple))
                                 or [_metres(v, "L1.gripper.range_m") for v in repeated] != [low, high]):
        raise ValueError("The opening range is defined once, in L0.units.gripper_range_m; "
                         f"L1.gripper.range_m {repeated!r} conflicts with it")
    fraction = units.get("gripper_range_reject_fraction", DEFAULT_REJECT_FRACTION)
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction <= 1:
        raise ValueError(f"gripper_range_reject_fraction must be a number in (0, 1], got {fraction!r}")
    fraction = float(fraction)
    tolerance = units.get("gripper_range_tolerance_m")
    if tolerance is None:
        return OpeningLimits(low, high, reject_fraction=fraction)
    tolerance = _metres(tolerance, "gripper_range_tolerance_m")
    if tolerance < 0:
        raise ValueError("gripper_range_tolerance_m must not be negative")
    basis = units.get("gripper_range_tolerance_basis")
    if not isinstance(basis, str) or not basis.strip():
        raise ValueError("gripper_range_tolerance_m needs gripper_range_tolerance_basis: "
                         "the evidence the tolerance comes from")
    return OpeningLimits(low, high, tolerance, basis.strip(), fraction)


def _rows(values, valid):
    x = np.asarray(values, float)
    x = x.reshape(len(x), -1)
    return x, np.asarray(valid, bool) & np.all(np.isfinite(x), axis=1)


def outside(values, valid, limits: OpeningLimits, *, tolerance: bool = True) -> np.ndarray:
    """Valid, finite samples beyond the accepted bounds, or (tolerance=False) outside the nominal range."""
    x, ok = _rows(values, valid)
    lo, hi = limits.bounds if tolerance else (limits.low, limits.high)
    return ok & np.any((x < lo) | (x > hi), axis=1)


def range_facts(values, valid, limits: OpeningLimits) -> dict:
    x, ok = _rows(values, valid)
    nominal = outside(values, valid, limits, tolerance=False)
    beyond = outside(values, valid, limits)
    v, n = x[ok], int(ok.sum())
    return {"valid_samples": n, "outside_nominal": int(nominal.sum()),
            "within_tolerance": int((nominal & ~beyond).sum()), "beyond_tolerance": int(beyond.sum()),
            "beyond_fraction": int(beyond.sum()) / n if n else None,
            "min_m": float(v.min()) if v.size else None, "max_m": float(v.max()) if v.size else None}


def opening_stream_names(rec) -> list[str]:
    return [n for n in rec.streams if n.split(".", 1)[0] in OPENING_STREAMS]


def out_of_range_intervals(rec, limits: OpeningLimits, streams=None) -> list[dict]:
    """Point invalid intervals, in each stream's own clock, for samples beyond a registered tolerance.

    Without a registered tolerance L0 rejects such recordings whole, so there is nothing to cut.
    """
    if not limits.local:
        return []
    out = []
    for name in opening_stream_names(rec) if streams is None else streams:
        s = rec.streams.get(name)
        if s is None:
            continue
        for k in np.flatnonzero(outside(s.value, s.valid, limits)):
            t = int(s.axis.t_ns[k])
            out.append({"stream": name, "t0_ns": t, "t1_ns": t, "reason": CUT_REASON})
    return out
