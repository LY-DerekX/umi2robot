"""Bounded observations of RealOmni metadata; observations are not calibration approval.

Every selected metadata message is counted during the adapter's existing pass.
Fingerprints cover calibration/identity fields, excluding message timestamps,
dynamic poses and process statistics. Only four distinct projected values are
retained per topic, plus first/last values; an overflow remains unresolved.
"""
from __future__ import annotations

from copy import deepcopy
from itertools import islice
import re

import numpy as np

from ..io.mcap_stream import field
from ..pipeline.state import fingerprint

_VARIANT_LIMIT = 4
_STRING_LIMIT = 256
_ARRAY_LIMIT = 32


def _text(value):
    return str(value or "")[:_STRING_LIMIT]


def _project(kind, msg):
    if kind == "robot_info":
        return {"robot_name": _text(field(msg, "robot_name", ""))}
    if kind == "system_info":
        return {"module_name": _text(field(msg, "header.module_name", ""))}
    result = {"width": field(msg, "width", 0), "height": field(msg, "height", 0),
              "distortion_model": _text(field(msg, "distortion_model", "")),
              "frame_id": _text(field(msg, "frame_id", ""))}
    for name in ("K", "D", "R", "P", "T_b_c"):
        raw = field(msg, name, [])
        try:
            values = list(islice(iter(raw), _ARRAY_LIMIT + 1))
        except TypeError:
            values = []
            result.setdefault("invalid_fields", []).append(name)
        if len(values) > _ARRAY_LIMIT:
            result.setdefault("truncated_fields", []).append(name)
        result[name] = values[:_ARRAY_LIMIT]
    return result


class _Aggregate:
    def __init__(self, topic, kind):
        self.kind = kind
        self.data = {"topic": topic, "schema_names": [], "count": 0,
                     "first_log_time_ns": None, "last_log_time_ns": None,
                     "first": None, "last": None, "first_fingerprint": None,
                     "last_fingerprint": None, "changed": False, "change_count": 0,
                     "variants": [], "variants_truncated": False}
        self._variant_fingerprints = set()

    def observe(self, message):
        data = self.data
        value = _project(self.kind, message.msg)
        digest = fingerprint(value)
        schema = _text(getattr(message, "schema_name", "") or
                       getattr(getattr(message.msg, "DESCRIPTOR", None), "full_name", ""))
        if schema and schema not in data["schema_names"]:
            if len(data["schema_names"]) < _VARIANT_LIMIT:
                data["schema_names"].append(schema)
            else:
                data["variants_truncated"] = True
        if data["count"] == 0:
            data["first"], data["first_fingerprint"] = value, digest
            data["first_log_time_ns"] = int(message.log_time_ns)
        elif digest != data["last_fingerprint"]:
            data["changed"] = True
            data["change_count"] += 1
        data["count"] += 1
        data["last"], data["last_fingerprint"] = value, digest
        data["last_log_time_ns"] = int(message.log_time_ns)
        if digest not in self._variant_fingerprints:
            if len(data["variants"]) < _VARIANT_LIMIT:
                self._variant_fingerprints.add(digest)
                data["variants"].append(value)
            else:
                data["variants_truncated"] = True


def _observed_version(identifier):
    match = re.fullmatch(r"(?:das[_-])?gripper[_-]v([1-9][0-9]*)", identifier, re.IGNORECASE)
    return f"V{match.group(1)}" if match else None


def _configured_version(identifier):
    return _observed_version(identifier) or identifier.upper()


def _size(camera):
    value = camera.get("size")
    if value is None and camera.get("width") is not None and camera.get("height") is not None:
        value = [camera["width"], camera["height"]]
    try:
        size = np.asarray(value, dtype=float)
        if size.shape == (2,) and np.isfinite(size).all() and (size > 0).all() and np.equal(size, np.floor(size)).all():
            return size.astype(int).tolist()
    except (TypeError, ValueError):
        pass
    return None


def _same_numbers(a, b):
    try:
        aa, bb = np.asarray(a, float).reshape(-1), np.asarray(b, float).reshape(-1)
        return aa.shape == bb.shape and bool(np.allclose(aa, bb, rtol=1e-9, atol=1e-12))
    except (TypeError, ValueError):
        return False


def _intrinsic_matrix(camera):
    """Accept the same explicit intrinsic forms as the L0 camera check."""
    matrix = camera.get("K", camera.get("camera_matrix"))
    intrinsic = camera.get("intrinsics", camera)
    if matrix is None and isinstance(intrinsic, dict) and all(k in intrinsic for k in ("fx", "fy", "cx", "cy")):
        matrix = [[intrinsic["fx"], 0, intrinsic["cx"]], [0, intrinsic["fy"], intrinsic["cy"]], [0, 0, 1]]
    return matrix


class RealOmniMetadata:
    def __init__(self, config, hands, mappings):
        self.device_identity = config.get("device_identity")
        self.hands, self.aggregates, self.topics = {}, {}, {}
        self.image_hands = {f"image.{hand}": hand for hand in hands if f"image.{hand}" in mappings}
        robots = config.get("hands", {"left": "robot0", "right": "robot1"})
        topic_config = config.get("topics") or {}
        templates = {"camera_info": "/{robot}/sensor/camera0/camera_info",
                     "robot_info": "/{robot}/sim/robot_info", "system_info": "/{robot}/system_info"}
        for hand in hands:
            robot = robots.get(hand)
            self.hands[hand] = {"robot": robot, "decoded_sizes": [], "decoded_size_changes": 0,
                                "decoded_sizes_truncated": False, "decoded_last_size": None}
            for kind, default in templates.items():
                topic = topic_config.get(kind, default).format(robot=robot)
                aggregate = _Aggregate(topic, kind)
                self.aggregates[hand, kind] = aggregate
                self.topics.setdefault(topic, []).append(aggregate)

    def observe(self, message):
        for aggregate in self.topics.get(message.topic, []):
            aggregate.observe(message)

    def observe_image(self, name, width, height):
        hand = self.image_hands.get(name)
        if hand is None:
            return
        data, size = self.hands[hand], [int(width), int(height)]
        if data["decoded_last_size"] is not None and data["decoded_last_size"] != size:
            data["decoded_size_changes"] += 1
        data["decoded_last_size"] = size
        if size not in data["decoded_sizes"]:
            if len(data["decoded_sizes"]) < _VARIANT_LIMIT:
                data["decoded_sizes"].append(size)
            else:
                data["decoded_sizes_truncated"] = True

    def resolve(self, streams, configured_camera, configured_device, unresolved, ref):
        camera = deepcopy(configured_camera)
        report = {"schema_version": "realomni-metadata-v1", "variant_limit_per_topic": _VARIANT_LIMIT,
                  "fingerprint_scope": "projected calibration and identity fields; excludes headers, poses and process statistics",
                  "hands": {}}
        device_conflicts, hand_versions = [], []
        for hand, images in self.hands.items():
            data = {"robot": images["robot"], **{kind: self.aggregates[hand, kind].data
                    for kind in ("camera_info", "robot_info", "system_info")}}
            identifiers, versions, identity_changed = [], set(), False
            for kind, key in (("robot_info", "robot_name"), ("system_info", "module_name")):
                aggregate = data[kind]
                identity_changed |= aggregate["changed"] or aggregate["variants_truncated"] or len(aggregate["schema_names"]) > 1
                for item in aggregate["variants"]:
                    value = item[key]
                    version = _observed_version(value)
                    identifiers.append({"topic": aggregate["topic"],
                                        "field": key if kind == "robot_info" else "header.module_name",
                                        "value": value, "version": version})
                    if version:
                        versions.add(version)
            conflict = identity_changed or len(versions) > 1
            observed = next(iter(versions)) if len(versions) == 1 and not conflict else "unknown"
            if conflict:
                device_conflicts.append(f"{hand}: source device identifiers change or conflict")
            data["device_version"] = {"value": observed,
                "status": "conflict" if conflict else "observed" if observed != "unknown" else "unknown",
                "identifiers": identifiers}
            hand_versions.append(observed)
            self._camera(hand, data, images, streams, camera, configured_camera, unresolved)
            report["hands"][hand] = data

        known = set(hand_versions) - {"unknown"}
        if len(known) > 1:
            device_conflicts.append("selected hands identify different device versions")
        observed = next(iter(known)) if len(known) == 1 and "unknown" not in hand_versions and not device_conflicts else "unknown"
        if configured_device != "unknown" and any(_configured_version(configured_device) != version for version in known):
            device_conflicts.append(f"configured {configured_device!r} conflicts with source device identifiers {sorted(known)}")
        effective = observed if configured_device == "unknown" and not device_conflicts else configured_device
        for reason in device_conflicts:
            unresolved.add("device_version: " + reason)
        report["device_version"] = {"configured": configured_device, "observed": observed,
                                    "effective": effective, "conflicts": device_conflicts}
        if self.device_identity is not None:
            from .realomni_identity import METHOD, verify_recovered_identity
            if self.device_identity != {"method": METHOD}:
                raise ValueError(f"Unknown RealOmni device_identity policy: {self.device_identity!r}")
            mapping = verify_recovered_identity(ref, report["hands"], configured_device, device_conflicts)
            effective = "V3"
            report["device_version"].update(effective=effective, inference=mapping)
        return camera, effective, report

    @staticmethod
    def _camera(hand, data, images, streams, camera, configured_camera, unresolved):
        aggregate = data["camera_info"]
        raw = aggregate["first"]
        stream = streams.get(f"image.{hand}")
        decoded_size = [stream.width, stream.height] if stream is not None else None
        calibration_size = _size(raw) if raw else None
        size_matches = calibration_size == decoded_size if calibration_size and decoded_size else None
        specific = configured_camera.get(hand, configured_camera.get(f"image.{hand}"))
        configured = deepcopy(specific if isinstance(specific, dict) else
                              {k: v for k, v in configured_camera.items() if k not in ("left", "right", "image.left", "image.right")})
        configured_k = _intrinsic_matrix(configured)
        declared = configured_k is not None and not configured_camera.get("unresolved") and not configured.get("unresolved")
        reasons, conflicts = [], []
        if raw is None:
            reasons.append("camera_info is missing")
        else:
            if not calibration_size:
                reasons.append("camera_info calibration resolution is missing or invalid")
            if aggregate["changed"] or aggregate["variants_truncated"] or len(aggregate["schema_names"]) > 1:
                conflicts.append("camera_info calibration changes within the recording")
            if raw.get("invalid_fields") or raw.get("truncated_fields"):
                conflicts.append("camera_info contains malformed or oversized calibration arrays")
            if size_matches is False:
                conflicts.append(f"camera_info resolution {calibration_size} differs from decoded image {decoded_size}; pixel mapping is unverified")
            if configured_k is not None and raw.get("K") and not _same_numbers(configured_k, raw["K"]):
                conflicts.append("configured K conflicts with camera_info K")
            for name in ("D", "R", "P", "T_b_c"):
                if configured.get(name) is not None and raw.get(name) and not _same_numbers(configured[name], raw[name]):
                    conflicts.append(f"configured {name} conflicts with camera_info {name}")
            model = configured.get("model", configured.get("distortion_model"))
            if model not in (None, "", "unknown") and raw.get("distortion_model") and model != raw["distortion_model"]:
                conflicts.append("configured camera model conflicts with camera_info distortion_model")
            config_size = _size(configured)
            if config_size and calibration_size and config_size != calibration_size:
                conflicts.append(f"configured calibration resolution {config_size} differs from camera_info {calibration_size}")
        config_size = _size(configured)
        if config_size and decoded_size and config_size != decoded_size:
            conflicts.append(f"configured calibration resolution {config_size} differs from decoded image {decoded_size}")
        if images["decoded_size_changes"] or images["decoded_sizes_truncated"]:
            conflicts.append("decoded image resolution changes within the recording")
        if not decoded_size:
            reasons.append("decoded image resolution is unavailable")
        reasons.extend(conflicts)
        if not declared:
            reasons.append("source camera calibration has not been independently verified")
            # Preserve explicit values even when unresolved; only fill unknowns.
            if raw:
                observed_fields = {"K": np.asarray(raw["K"]).reshape(3, 3).tolist() if len(raw["K"]) == 9 else raw["K"],
                    "D": raw["D"], "model": raw["distortion_model"], "distortion_model": raw["distortion_model"],
                    "T_b_c": raw["T_b_c"], "R": raw["R"], "P": raw["P"], "size": calibration_size,
                    "width": raw["width"], "height": raw["height"], "frame_id": raw["frame_id"]}
                for key, value in observed_fields.items():
                    if key == "K" and configured_k is not None:
                        continue
                    if key not in configured or configured[key] is None or (
                            isinstance(configured[key], str) and configured[key] == "unknown"):
                        configured[key] = value
        if conflicts or not declared:
            configured["unresolved"] = True
            configured["unresolved_reasons"] = reasons
            for reason in reasons:
                unresolved.add(f"camera.{hand}: {reason}")
        camera[hand] = configured
        data["camera"] = {"calibration_size": calibration_size, "decoded_size": decoded_size,
            "size_matches": size_matches, "configured_size": config_size,
            "decoded_sizes": images["decoded_sizes"], "decoded_size_changes": images["decoded_size_changes"],
            "decoded_sizes_truncated": images["decoded_sizes_truncated"], "unresolved_reasons": reasons,
            "configuration_preserved": declared, "conflicts": conflicts}
