"""Exact, ordered wrist-camera calibration matches for the RealOmni V3 recovery cohort."""
from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory

from ..configuration import sha256_file
from .realomni_metadata import _observed_version, _project

METHOD = "v3_ordered_camera_pair"
HANDS = ("left", "right")
TOPICS = {
    f"/robot{i}/{suffix}": (hand, kind)
    for i, hand in enumerate(HANDS) for kind, suffix in (
        ("camera_info", "sensor/camera0/camera_info"),
        ("robot_info", "sim/robot_info"),
        ("system_info", "system_info"),
    )
}


def camera_digest(camera):
    """Hash the exact published camera parameters, independently of timestamps and sequence numbers."""
    if not camera or camera.get("invalid_fields") or camera.get("truncated_fields"):
        return None
    width, height = camera["width"], camera["height"]
    k, d, t = camera["K"], camera["D"], camera["T_b_c"]
    if (not width or not height or not camera["distortion_model"] or len(k) != 9 or not d or len(t) != 7
            or not all(map(math.isfinite, [*k, *d, *t])) or min(k[0], k[4]) <= 0
            or abs(sum(q*q for q in t[3:]) - 1) > 0.03):
        return None
    values = [width, height, camera["distortion_model"], k, d, t]
    return hashlib.sha256(json.dumps(values, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def scan_metadata(path, *, complete=False):
    """Read the first value per topic, or all values for an explicit reference witness."""
    versions = {h: set() for h in HANDS}
    cameras = {h: set() for h in HANDS}
    with open(path, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        summary = reader.get_summary()
        if summary is None:
            targets = set(TOPICS)
        else:
            targets = set(TOPICS) & {channel.topic for channel in summary.channels.values()}
        seen = set()
        previous = {}
        changed = False
        for _, channel, _, msg in reader.iter_decoded_messages(topics=list(targets)):
            topic = channel.topic
            if not complete and topic in seen:
                continue
            seen.add(topic)
            hand, kind = TOPICS[topic]
            data = _project(kind, msg)
            if kind == "camera_info":
                value = camera_digest(data)
                cameras[hand].add(value)
            else:
                value = next(iter(data.values()))
                version = _observed_version(value)
                if version:
                    versions[hand].add(version)
            if topic in previous and previous[topic] != value:
                changed = True
            previous[topic] = value
            if not complete and seen == targets:
                break
    valid = versions["left"] == versions["right"] and len(versions["left"]) == 1
    if changed or (not valid and any(versions.values())):
        label = "conflict"
    else:
        label = next(iter(versions["left"])) if valid else "unknown"
    pair = tuple(next(iter(cameras[h])) if len(cameras[h]) == 1 else None for h in HANDS)
    return label, pair


@lru_cache(maxsize=128)
def _reference_pair(path, expected_sha, size, mtime_ns, ctime_ns):
    if sha256_file(path) != expected_sha:
        raise ValueError(f"V3 reference file SHA256 mismatch: {path}")
    version, pair = scan_metadata(path, complete=True)
    if version != "V3" or not all(pair):
        raise ValueError(f"V3 reference lacks a stable explicit identity and ordered camera pair: {path}")
    return pair


def verify_recovered_identity(ref, hands, configured, conflicts):
    """Verify a pinned candidate and its reference, also checking observations from the whole extraction."""
    if configured != "unknown" or conflicts or set(hands) != set(HANDS):
        raise ValueError("V3 camera-pair inference requires both hands, unknown configured identity and no conflicts")
    pair = []
    for hand in HANDS:
        data = hands[hand]
        if data["device_version"]["status"] != "unknown":
            raise ValueError(f"V3 camera-pair inference requires an unversioned {hand} source")
        cal = data["camera_info"]
        if cal["changed"] or cal["variants_truncated"] or len(cal["schema_names"]) != 1:
            raise ValueError(f"Missing or changing wrist calibration for {hand}")
        digest = camera_digest(cal["first"])
        if not digest or digest != ref.extra.get(f"{hand}_camera_sha256"):
            raise ValueError(f"V3 camera-pair candidate {hand} calibration mismatch")
        pair.append(digest)
    relative = Path(ref.extra.get("relative_path", ""))
    witness = Path(ref.extra.get("v3_reference_path", ""))
    if (not relative.parts or not witness.parts or relative.is_absolute() or witness.is_absolute()
            or ".." in relative.parts or ".." in witness.parts):
        raise ValueError("V3 camera-pair identity requires two source-relative MCAP paths")
    source = Path(ref.path).resolve()
    root = source.parents[len(relative.parts) - 1]
    reference = (root / witness).resolve()
    if (root / relative).resolve() != source or not reference.is_relative_to(root) or reference == source:
        raise ValueError("V3 camera-pair candidate or reference path mismatch")
    if sha256_file(source) != ref.extra.get("sha256"):
        raise ValueError(f"V3 camera-pair candidate SHA256 mismatch: {source}")
    stat = reference.stat()
    if tuple(pair) != _reference_pair(reference, ref.extra.get("v3_reference_sha256"), stat.st_size,
                                       stat.st_mtime_ns, stat.st_ctime_ns):
        raise ValueError("V3 camera-pair reference does not match the candidate in left/right order")
    return {"method": METHOD, "source_sha256": ref.extra["sha256"],
            "reference_path": witness.as_posix(), "reference_sha256": ref.extra["v3_reference_sha256"],
            "camera_sha256": dict(zip(HANDS, pair)), "scope": "camera calibration match; gripper model inferred"}
