"""Scoped empirical stream alignment, separate from clock/epoch conversion.

Offsets describe a candidate relative alignment to the recorded pose timeline.
They are neither hardware clock calibration nor a claim about which timestamp
is wrong. Normalized timestamps remain unchanged.
"""
from __future__ import annotations

import copy
import re

import numpy as np

from ..configuration import resolve_path, sha256_file
from ..pipeline.state import fingerprint


def shift_times(times, offset_ns):
    """Add integer nanoseconds without rounding epoch timestamps or overflowing."""
    values = np.asarray(times)
    if values.ndim != 1 or values.dtype != np.dtype("int64"):
        raise ValueError("Empirical alignment times must be one-dimensional int64 nanoseconds")
    if isinstance(offset_ns, (bool, np.bool_)) or not isinstance(offset_ns, (int, np.integer)):
        raise ValueError("Empirical alignment offsets must be integer nanoseconds")
    offset = int(offset_ns)
    low, high = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    if not low <= offset <= high or (len(values) and
            (int(values.min()) + offset < low or int(values.max()) + offset > high)):
        raise ValueError("Empirical alignment overflows int64")
    return values + np.int64(offset)


def validate_empirical_alignment(rec, spec, reference_clock=None):
    """Validate an explicitly selected estimate and bind its local evidence bytes.

    The returned dictionary is provenance, not an approval of physical timing.
    An empty or absent specification disables correction.

    ``scope`` defaults to ``recording`` (``recording_id`` required). ``device``
    applies one estimate to every recording of ``device_version``; it must not
    name a recording or source file, so it cannot pass as a per-recording fit.
    """
    if spec is None or spec == {}:
        return None
    required = {"version", "status", "device_version", "basis", "offsets_ns"}
    optional = {"method", "limitations", "source_sha256", "reference_clock", "recording_id", "scope"}
    if not isinstance(spec, dict) or required - spec.keys() or spec.keys() - required - optional:
        raise ValueError("Invalid empirical_alignment schema; expected scoped version/status/basis/offsets_ns")
    scope = spec.get("scope", "recording")
    if scope not in ("recording", "device"):
        raise ValueError("empirical_alignment.scope must be 'recording' or 'device'")
    if scope == "recording" and "recording_id" not in spec:
        raise ValueError("Invalid empirical_alignment schema; a recording-scoped estimate needs recording_id")
    if scope == "device" and ("recording_id" in spec or "source_sha256" in spec):
        raise ValueError("A device-scoped empirical_alignment must not name recording_id or source_sha256")
    for key in (required - {"offsets_ns"}) | ({"recording_id"} & spec.keys()):
        if not isinstance(spec[key], str) or not spec[key].strip():
            raise ValueError(f"empirical_alignment.{key} must be a nonempty string")
    if spec["status"] != "estimated_relative_alignment":
        raise ValueError("empirical_alignment status must be estimated_relative_alignment")
    if (spec["device_version"] != rec.meta.get("device_version")
            or (scope == "recording" and spec["recording_id"] != rec.recording_id)):
        raise ValueError("Empirical alignment recording/device scope mismatch")
    if spec.get("reference_clock") is not None:
        if not isinstance(spec["reference_clock"], str) or not spec["reference_clock"]:
            raise ValueError("empirical_alignment.reference_clock must be a nonempty string")
        if reference_clock is not None and spec["reference_clock"] != reference_clock:
            raise ValueError("Empirical alignment reference clock mismatch")
    if "method" in spec and (not isinstance(spec["method"], str) or not spec["method"].strip()):
        raise ValueError("empirical_alignment.method must be a nonempty string")
    if "limitations" in spec and (not isinstance(spec["limitations"], list) or
            any(not isinstance(x, str) or not x.strip() for x in spec["limitations"])):
        raise ValueError("empirical_alignment.limitations must be a list of nonempty strings")
    offsets = spec["offsets_ns"]
    if not isinstance(offsets, dict) or not offsets:
        raise ValueError("empirical_alignment.offsets_ns must be a nonempty stream mapping")
    for name, offset in offsets.items():
        if name not in rec.streams:
            raise ValueError(f"Empirical alignment names an absent stream: {name!r}")
        shift_times(np.empty(0, dtype=np.int64), offset)
        stream = rec.streams[name]
        if offset and not (stream.kind == "image" or
                           (stream.kind == "signal" and name.split(".")[0] in ("width", "target_width"))):
            raise ValueError("Empirical alignment may shift only image/width streams; pose remains the reference")
    prior = rec.meta.get("empirical_alignment") or {}
    if rec.meta.get("empirical_alignment_applied") or (isinstance(prior, dict) and prior.get("applied")):
        raise ValueError("Empirical alignment already applied to the input recording")
    if any(s.axis.source.get("empirical_alignment_applied") for s in rec.streams.values()):
        raise ValueError("Empirical alignment already applied to an input time axis")
    if "://" in spec["basis"]:
        raise ValueError("Empirical alignment basis must be a local evidence file")
    basis_path = resolve_path(spec["basis"])
    if not basis_path.is_file():
        raise ValueError(f"Empirical alignment evidence file missing: {spec['basis']}")
    basis_digest = sha256_file(basis_path)
    if "source_sha256" in spec:
        expected = spec["source_sha256"]
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("empirical_alignment.source_sha256 must be a lowercase SHA256")
        observed = rec.meta.get("tcp_source_sha256")
        if observed is None:
            source_path = resolve_path(rec.meta.get("source_file", ""))
            if not source_path.is_file():
                raise ValueError("Empirical alignment cannot verify its source SHA256")
            observed = sha256_file(source_path)
        if expected != observed:
            raise ValueError("Empirical alignment source SHA256 mismatch")
    result = copy.deepcopy(spec)  # carries ``scope`` only when the spec declares it
    result.update(
        applied=True,
        hardware_synchronization_verified=False,
        formula="aligned_reference_ns = mapped_recorded_ns + offsets_ns[stream]",
        pose_timeline="unchanged",
        basis_sha256=basis_digest,
        correction_version=spec["version"] + "+" + fingerprint(spec, basis_digest),
    )
    result["offsets_ns"] = {name: int(value) for name, value in offsets.items()}
    return result


def apply_empirical_alignment(rec, mapped_times, spec, reference_clock=None):
    """Return independently shifted arrays and their exact transformation provenance."""
    provenance = validate_empirical_alignment(rec, spec, reference_clock)
    offsets = provenance["offsets_ns"] if provenance else {}
    times = {name: shift_times(values, offsets.get(name, 0)) for name, values in mapped_times.items()}
    if provenance is not None:
        provenance["streams"] = {}
        for name, values in mapped_times.items():
            raw = rec.streams[name].axis.t_ns
            aligned = times[name]
            extent = lambda arr: [int(arr[0]), int(arr[-1])] if len(arr) else []
            provenance["streams"][name] = {
                "source_clock": rec.streams[name].axis.clock,
                "reference_clock": reference_clock,
                "samples": len(values),
                "offset_ns": offsets.get(name, 0),
                "recorded_extent_ns": extent(raw),
                "mapped_extent_ns": extent(values),
                "aligned_extent_ns": extent(aligned),
            }
    return times, provenance
