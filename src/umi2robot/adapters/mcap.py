"""Configuration-driven MCAP adapter shared by RealOmni and Determ.

Only scalar trajectories and frame references accumulate in memory. Encoded
images and decoded pixels are discarded as soon as each frame is indexed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .base import Adapter, LocatorFrameSource, RecordingRef
from ..configuration import sha256_file
from ..io.mcap_stream import field, iter_messages, summarize, timestamp_ns
from ..io.video import PacketDecoder
from ..schema.normalized import ImageStream, NormalizedRecording, PoseStream, SignalStream, TimeAxis
from ..pipeline.state import fingerprint
from ..geometry.tcp_contract import load_tcp_model, validate_tcp_usage


def list_mcaps(root, manifest=None, source="mcap"):
    root = Path(root).resolve()
    if root.is_file():
        if root.suffix.lower() != ".mcap":
            raise ValueError("Expected an MCAP file")
        return [RecordingRef(str(root), source, root.parent.name, {"relative_path": root.name})]
    if manifest:
        p = Path(manifest)
        if not p.is_absolute():
            p = root / p
        with p.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        paths = [(r["path"], r) for r in rows if r["path"].lower().endswith(".mcap")]
    else:
        paths = [(str(p.relative_to(root)), {}) for p in sorted(root.rglob("*.mcap")) if not p.name.startswith("._")]
    seen, out = set(), []
    for rel, extra in paths:
        p = (root / rel).resolve()
        if not p.is_relative_to(root):
            raise ValueError(f"Manifest path escapes source root: {rel}")
        if p in seen:
            raise ValueError(f"Duplicate manifest path: {rel}")
        seen.add(p)
        published = extra.get("published_recording_id")
        if published:
            if Path(rel).is_absolute() or ".." in Path(rel).parts:
                raise ValueError(f"Published recording requires a relative path within the source root: {rel}")
            expected = extra.get("sha256") or ""
            if not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError(f"Published recording requires a full lowercase SHA256: {rel}")
            if sha256_file(p) != expected:
                raise ValueError(f"Published recording SHA256 mismatch: {rel}")
        out.append(RecordingRef(str(p), source, extra.get("task") or p.parent.name, {**extra, "relative_path": rel}))
    if any(ref.extra.get("published_recording_id") for ref in out):
        # Check the final identities, including collisions with ordinary path-derived IDs.
        ids = [ref.pipeline_id for ref in out]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate recording ID in MCAP manifest")
    return out


def _vec(msg, paths):
    return np.array([field(msg, p, np.nan) for p in paths], dtype=float)


def _time(msg, cfg, name, unresolved):
    selector = cfg.get("field", "header.timestamp")
    semantics, clock = cfg.get("semantics", "unknown"), cfg.get("clock", "unknown")
    verified = cfg.get("verified") is True and bool(cfg.get("basis"))
    try:
        if selector in ("log_time", "log_time_ns"):
            t = msg.log_time_ns
        elif selector in ("publish_time", "publish_time_ns"):
            t = msg.publish_time_ns
        else:
            t = timestamp_ns(field(msg.msg, selector), cfg.get("unit"))
    except (ValueError, TypeError, ArithmeticError):
        # MCAP's log-time units are known, its sensor meaning is not. This is an
        # inspection representation, held by L0 via unresolved + unknown axis.
        t, selector, semantics, verified = msg.log_time_ns, "log_time_ns", "unknown", False
        unresolved.add(f"{name}: timestamp field/unit unresolved; inspection uses MCAP log time")
    if semantics == "unknown" or not clock or clock == "unknown" or not verified:
        unresolved.add(f"{name}: timestamp meaning/clock needs a verified source specification")
    if not clock or clock == "unknown":
        clock = f"unverified:{name}"
    return t, semantics, clock, {"field": selector, "unit": "ns" if selector.endswith("time_ns") else cfg.get("unit"),
                               "verified": verified, "basis": cfg.get("basis", "")}


class McapAdapter(Adapter):
    """Explicit stream mappings; subclasses supply source-specific defaults."""
    name = "mcap"
    version = "mcap-stream-v1"

    def mappings(self):
        streams = self.config.get("streams")
        if not isinstance(streams, dict) or not streams:
            raise ValueError("Configure nonempty streams with explicit topic/kind/field mappings")
        return streams

    def list_recordings(self, root, manifest=None):
        return list_mcaps(root, manifest, self.name)

    def _metadata_collector(self, mappings):
        """Optional source-specific metadata, consumed in the extraction pass."""
        return None

    def _tcp(self, device, unresolved):
        cfg = self.config
        model = load_tcp_model(cfg)
        if not model:
            tc = cfg.get("tcp_transform") or {}
            params = tc.get(device)
            if isinstance(params, dict) and all(v is not None for v in params.values()):
                model = dict(params)
                if "rotation_quat_xyzw" in model:
                    model["rotation_xyzw"] = model.pop("rotation_quat_xyzw")
                if tc.get("width_dependent") and not any(k in model for k in ("width_coefficient", "table", "hands")):
                    unresolved.add("tcp_model: width-dependent transform has no calibrated model")
                    return {}
        if model:
            def configured(m):
                if not isinstance(m, dict):
                    return False
                if "hands" in m:
                    return bool(m["hands"]) and all(configured(v) for v in m["hands"].values())
                if "table" in m:
                    return isinstance(m["table"], list) and bool(m["table"]) and all(
                        isinstance(r, dict) and r.get("width_m") is not None and r.get("T_reference_tcp") is not None
                        for r in m["table"])
                return m.get("T_reference_tcp") is not None or (
                    m.get("translation_m") is not None
                    and (m.get("rotation_xyzw") is not None or m.get("rotation_quat_xyzw") is not None))
            if not configured(model):
                unresolved.add("tcp_model: incomplete transform parameters")
                return {}
            model.setdefault("version", "tcp:" + fingerprint(device, model))
        else:
            unresolved.add(f"tcp_model: no calibrated transform for device version {device!r}")
        return model

    def normalize(self, ref):
        mappings = self.mappings()
        metadata = self._metadata_collector(mappings)
        unresolved, buffers, decoders = set(), {}, {}
        topics = {}
        for name, spec0 in mappings.items():
            spec = dict(spec0)
            if spec.get("kind") not in ("pose", "signal", "image") or not spec.get("topic"):
                raise ValueError(f"{name}: explicit kind and topic required")
            topics.setdefault(spec["topic"], []).append(name)
            buffers[name] = {"spec": spec, "t": [], "value": [], "rot": [], "valid": [], "raw": [], "log": [], "skipped": []}
            if spec["kind"] == "image":
                if spec.get("packetization", "access_unit") != "access_unit":
                    raise ValueError("Only complete-access-unit MCAP images are supported; packet timestamps cannot be guessed")
                decoders[name] = PacketDecoder(spec.get("codec", "h264"), spec.get("decoder"))

        def append_time(name, msg):
            b = buffers[name]
            tc = {**(self.config.get("timestamp") or {}), **(b["spec"].get("timestamp") or {})}
            t, sem, clk, src = _time(msg, tc, name, unresolved)
            b["t"].append(t)
            desc = (sem, clk, src)
            b.setdefault("axis_desc", desc)
            if b["axis_desc"] != desc:
                # Never relabel an earlier log-time fallback as verified header
                # time merely because the final message has a valid header.
                b["axis_desc"] = ("unknown", f"mixed:{name}",
                    {"field": "mixed", "unit": "ns", "verified": False, "basis": "per-message time source changed"})
                unresolved.add(f"{name}: mixed timestamp fields/semantics/clocks within one stream")
            b["log"].append(msg.log_time_ns)

        def add_image(name, decoded):
            b = buffers[name]
            append_time(name, decoded.source)
            b["valid"].append(True)
            b["width"], b["height"] = decoded.frame.width, decoded.frame.height
            if metadata is not None:
                metadata.observe_image(name, decoded.frame.width, decoded.frame.height)

        selected_topics = list(dict.fromkeys([*topics, *(metadata.topics if metadata is not None else [])]))
        for msg in iter_messages(ref.path, selected_topics):
            if metadata is not None:
                metadata.observe(msg)
            for name in topics.get(msg.topic, []):
                b = buffers[name]
                spec = b["spec"]
                if spec["kind"] == "image":
                    data = field(msg.msg, spec.get("data_field", "data"))
                    if not isinstance(data, bytes) or not data:
                        raise ValueError(f"{name}: image payload missing")
                    before = decoders[name].skipped_prefix
                    for decoded in decoders[name].feed(data, msg):
                        add_image(name, decoded)
                    if decoders[name].skipped_prefix > before:
                        tc = {**(self.config.get("timestamp") or {}), **(spec.get("timestamp") or {})}
                        b["skipped"].append(_time(msg, tc, name, unresolved)[0])
                    continue
                append_time(name, msg)
                valid = True
                if spec.get("valid_field"):
                    valid = field(msg.msg, spec["valid_field"]) in spec.get("valid_values", [True, 1])
                if spec["kind"] == "pose":
                    p = _vec(msg.msg, spec.get("position_fields", ["pose.position." + c for c in "xyz"]))
                    q = _vec(msg.msg, spec.get("quaternion_fields", ["pose.orientation." + c for c in "xyzw"]))
                    scale = {"m": 1., "mm": .001, "cm": .01}.get(spec.get("unit"))
                    if scale is None:
                        unresolved.add(f"{name}: position unit unresolved")
                        scale, valid = 1., False
                    norm = np.linalg.norm(q)
                    valid = valid and np.isfinite(p).all() and np.isfinite(q).all() and abs(norm-1) < .05
                    R = Rotation.from_quat(q).as_matrix() if np.isfinite(q).all() and norm > 1e-12 else np.full((3, 3), np.nan)
                    b["value"].append(p * scale)
                    b["rot"].append(R)
                else:
                    paths = spec.get("value_fields") or [spec.get("value_field", "value")]
                    value = _vec(msg.msg, paths)
                    b["raw"].append(value.copy())
                    value = value * float(spec.get("scale", 1)) + float(spec.get("offset", 0))
                    if not spec.get("unit") or spec["unit"] == "unknown":
                        unresolved.add(f"{name}: signal unit unresolved")
                        valid = False
                    valid = valid and np.isfinite(value).all()
                    b["value"].append(value)
                b["valid"].append(bool(valid))
        for name, decoder in decoders.items():
            # A missing image topic has nothing to flush and is reported below.
            if decoder.next_token:
                for decoded in decoder.finish():
                    add_image(name, decoded)

        streams, clocks, invalid = {}, dict(self.config.get("clocks") or {}), []
        for name, b in buffers.items():
            spec, n = b["spec"], len(b["t"])
            if not n:
                if spec.get("required", True):
                    unresolved.add(f"{name}: required topic {spec['topic']} has no samples")
                continue
            sem, clk, src = b["axis_desc"]
            axis = TimeAxis(np.asarray(b["t"], np.int64), sem, clk, src)
            clocks.setdefault(clk, {"description": f"Configured clock for {name}",
                                    "method": "source_specification" if src["verified"] else "unverified",
                                    "verified": src["verified"]})
            valid = np.asarray(b["valid"], bool)
            if spec["kind"] == "pose":
                streams[name] = PoseStream(axis, np.asarray(b["value"]), np.asarray(b["rot"]), valid,
                    spec.get("reference", "unknown"), spec.get("frame", "unknown"),
                    unit="m" if spec.get("unit") in ("m", "cm", "mm") else "unknown")
                if spec.get("reference", "unknown") == "unknown" or spec.get("frame", "unknown") == "unknown":
                    unresolved.add(f"{name}: reference point/frame unresolved")
            elif spec["kind"] == "signal":
                values, raw = np.asarray(b["value"]), np.asarray(b["raw"])
                if values.shape[1] == 1:
                    values, raw = values[:, 0], raw[:, 0]
                streams[name] = SignalStream(axis, values, valid, spec.get("unit", "unknown"), spec.get("names", []), raw)
            else:
                streams[name] = ImageStream(axis, np.arange(n, dtype=np.int64), valid,
                    {"type": "mcap_topic", "file": str(Path(ref.path).resolve()), "topic": spec["topic"],
                     "codec": spec.get("codec", "h264"), "data_field": spec.get("data_field", "data"),
                     "index_semantics": "decoded_display_frame", "packetization": "access_unit",
                     "skipped_prefix_messages": len(b["skipped"]),
                     **({"decoder": spec["decoder"]} if spec.get("decoder") else {})},
                    np.asarray(b["log"], np.int64), b["width"], b["height"], spec.get("codec", "h264"))
                if b["skipped"]:
                    invalid.append({"stream": name, "t0_ns": int(min(b["skipped"])), "t1_ns": int(max(b["skipped"])),
                                    "reason": "before_first_decodable_keyframe"})
            for i in np.flatnonzero(~valid):
                invalid.append({"stream": name, "t0_ns": int(axis.t_ns[i]), "t1_ns": int(axis.t_ns[i]),
                                "reason": "invalid_source_sample"})

        rid = (ref.pipeline_id if ref.extra.get("published_recording_id") else
               ref.extra.get("_pipeline_recording_id") or ref.extra.get("recording_id") or hashlib.sha256(
                   (self.name + ":" + str(ref.extra.get("relative_path", ref.path))).encode()).hexdigest()[:20])
        device = str(ref.extra.get("device_version") or self.config.get("device_version") or "unknown")
        camera, source_metadata = dict(self.config.get("camera") or {}), None
        if metadata is not None:
            camera, device, source_metadata = metadata.resolve(streams, camera, device, unresolved, ref)
        if device == "unknown":
            unresolved.add("device_version: not identified from source or verified mapping")
        tcp = {} if all(s.reference == "tcp" for s in streams.values() if isinstance(s, PoseStream)) else self._tcp(device, unresolved)
        # Normalization preserves candidate models; L0/prepare separately require
        # an explicit offline-use policy. A scope mismatch is never a policy choice.
        tcp_source_sha256 = None
        if tcp:
            from ..configuration import sha256_file
            from ..schema.hands import source_hands
            if tcp.get("source_sha256") or any(m.get("source_sha256") for m in (tcp.get("hands") or {}).values()):
                tcp_source_sha256 = sha256_file(ref.path)
            validate_tcp_usage(tcp, rid, device, allow_approximate=True,
                               hands=source_hands(self.config), source_sha256=tcp_source_sha256)
        chunk = ref.extra.get("chunk", "")
        session = ref.extra.get("session_key") or (f"chunk:{ref.task}/{chunk}" if chunk else f"recording:{rid}")
        meta = {**ref.extra, "source": self.name, "source_file": str(Path(ref.path).resolve()), "task": ref.task,
                "device_version": device, "adapter_version": self.config.get("adapter_version", self.version),
                "adapter_config_fp": fingerprint(self.config), "session_key": session,
                "session_method": ref.extra.get("session_method") or ("chunk" if chunk else "recording"),
                "scene": ref.extra.get("scene", ""), "chunk": chunk,
                "task_family": ref.extra.get("task_family", ref.task), "unresolved": sorted(unresolved)}
        if self.config.get("reference_clock"):
            meta["reference_clock"] = self.config["reference_clock"]
        if tcp_source_sha256 is not None:
            meta["tcp_source_sha256"] = tcp_source_sha256
        if tcp and self.config.get("tcp_model_file"):
            from ..configuration import resolve_path, sha256_file
            model_path = resolve_path(self.config["tcp_model_file"]).resolve()
            meta["tcp_model_file"] = {"path": str(model_path), "sha256": sha256_file(model_path)}
        if source_metadata is not None:
            meta["source_metadata"] = source_metadata
        return NormalizedRecording(rid, streams, clocks, invalid,
                                   camera, tcp, meta)

    def open_frames(self, rec, stream):
        s = rec.streams.get(stream)
        if not isinstance(s, ImageStream):
            raise ValueError(f"{stream!r} is not an image stream")
        return LocatorFrameSource(s.locator)
