"""Source metadata must survive extraction without becoming invented calibration.

All fixtures are small, dynamically described protobuf MCAPs with real PNG
frames, exercising the same single-pass decoder used for downloaded recordings.
"""
from copy import deepcopy
from functools import lru_cache
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from umi2robot.adapters.base import RecordingRef
from umi2robot.adapters.realomni import RealOmniAdapter
from umi2robot.qc.checks.l0_raw import run as run_l0
from umi2robot.qc.core import INSUFFICIENT, PASS
from umi2robot.schema.normalized import read_normalized, write_normalized


@lru_cache(maxsize=1)
def _proto():
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    fd = descriptor_pb2.FileDescriptorProto(name="realomni_metadata_fixture.proto",
                                           package="metadata_fixture", syntax="proto3")

    def message(name, fields):
        msg = fd.message_type.add(name=name)
        for number, (name, typ, repeated, nested) in enumerate(fields, 1):
            f = msg.field.add(name=name, number=number, type=typ, label=3 if repeated else 1)
            if nested:
                f.type_name = ".metadata_fixture." + nested

    message("Header", [("timestamp", 4, False, None), ("sequence_num", 13, False, None),
                       ("module_name", 9, False, None)])
    message("Vector3", [(n, 1, False, None) for n in ("x", "y", "z")])
    message("Quaternion", [(n, 1, False, None) for n in ("x", "y", "z", "w")])
    message("Pose", [("position", 11, False, "Vector3"), ("orientation", 11, False, "Quaternion")])
    message("Record", [("header", 11, False, "Header"), ("pose", 11, False, "Pose"),
                       ("value", 1, False, None), ("data", 12, False, None),
                       ("width", 13, False, None), ("height", 13, False, None),
                       ("distortion_model", 9, False, None), ("K", 1, True, None),
                       ("D", 1, True, None), ("R", 1, True, None), ("P", 1, True, None),
                       ("T_b_c", 1, True, None), ("frame_id", 9, False, None),
                       ("robot_name", 9, False, None)])
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fd)
    cls = message_factory.GetMessageClass(pool.FindMessageTypeByName("metadata_fixture.Record"))
    return cls, descriptor_pb2.FileDescriptorSet(file=[fd]).SerializeToString()


def _camera(fx=20.0, size=(32, 24)):
    w, h = size
    return {"width": w, "height": h, "distortion_model": "equidistant",
            "K": [fx, 0.0, w / 2, 0.0, fx + 1, h / 2, 0.0, 0.0, 1.0],
            "D": [0.01, -0.02, 0.003, 0.004], "R": np.eye(3).reshape(-1).tolist(),
            "P": [fx, 0.0, w / 2, 0.0, 0.0, fx + 1, h / 2, 0.0, 0.0, 0.0, 1.0, 0.0],
            "T_b_c": [0.01, 0.02, 0.03, 0.0, 0.0, 0.0, 1.0], "frame_id": "camera0"}


def _config():
    return {"device_version": "unknown", "use_hands": ["left", "right"],
            "timestamp": {"field": "header.timestamp", "unit": "ns", "semantics": "header",
                          "clock": "fixture", "verified": True, "basis": "generated fixture"},
            "pose": {"unit": "m", "reference": "camera0_optical_center", "world_frame": "fixture"},
            "gripper": {"unit": "m"}, "camera": {"codec": "png", "unresolved": True},
            "tcp_model": {"version": "fixture", "translation_m": [0, 0, 0.1],
                          "rotation_xyzw": [0, 0, 0, 1]}}


def _write_recording(path, cameras=None, robots=None, image_sizes=None, systems=None, header_offset_ns=0):
    """Each hand may have one metadata value or a sequence, including A/B/A changes."""
    from mcap.writer import CompressionType, Writer

    cameras = cameras or {}
    robots = robots if robots is not None else {h: "das_gripper_v4" for h in ("left", "right")}
    cls, schema = _proto()
    png = BytesIO()
    Image.new("RGB", (32, 24), (10, 20, 30)).save(png, format="PNG")
    with path.open("wb") as f:
        writer = Writer(f, compression=CompressionType.NONE)
        writer.start(profile="protobuf")
        schema_id = writer.register_schema("metadata_fixture.Record", "protobuf", schema)
        channels = {}

        def add(topic, t, data):
            if topic not in channels:
                channels[topic] = writer.register_channel(topic, "protobuf", schema_id)
            data = {"header": {"timestamp": t + header_offset_ns, "sequence_num": t // 10_000_000,
                               "module_name": "fixture"}, **data}
            writer.add_message(channels[topic], t, cls(**data).SerializeToString(), publish_time=t)

        for hand, robot in (("left", "robot0"), ("right", "robot1")):
            for i in range(3):
                t = 1_000_000_000 + i * 33_333_333
                add(f"/{robot}/vio/eef_pose", t,
                    {"pose": {"position": {"x": i * 0.001}, "orientation": {"w": 1.0}}})
                add(f"/{robot}/sensor/magnetic_encoder", t, {"value": 0.02 + i * 0.001})
                image = png.getvalue()
                if image_sizes and hand in image_sizes:
                    encoded = BytesIO()
                    Image.new("RGB", image_sizes[hand][i], (10, 20, 30)).save(encoded, format="PNG")
                    image = encoded.getvalue()
                add(f"/{robot}/sensor/camera0/compressed", t, {"data": image})
            for i, cal in enumerate(cameras.get(hand, [])):
                add(f"/{robot}/sensor/camera0/camera_info", 1_000_000_000 + i * 20_000_000, cal)
            names = robots.get(hand, [])
            if isinstance(names, str):
                names = [names]
            for i, name in enumerate(names):
                add(f"/{robot}/sim/robot_info", 1_000_000_000 + i * 20_000_000,
                    {"robot_name": name, "pose": {"position": {"x": i * 0.1}}})
            for i, name in enumerate((systems or {}).get(hand, [])):
                t = 1_000_000_000 + i * 20_000_000
                add(f"/{robot}/system_info", t,
                    {"header": {"timestamp": t, "sequence_num": i, "module_name": name}})
        writer.finish()
    return path


def _normalize(path, cfg=None):
    return RealOmniAdapter(_config() if cfg is None else cfg).normalize(RecordingRef(str(path), "realomni"))


def _checks(rec):
    assert rec.validate() == []
    return {check.id: check for check in run_l0(rec)}


def _resolved_camera(cal):
    return {"K": np.asarray(cal["K"]).reshape(3, 3).tolist(), "D": cal["D"],
            "model": cal["distortion_model"], "width": cal["width"], "height": cal["height"],
            "unresolved": False, "verified": True, "basis": "reviewed synthetic calibration"}


def test_public_header_unit_reads_header_without_certifying_synchronization(tmp_path):
    from umi2robot.configuration import config_path, read_yaml
    cfg = read_yaml(config_path("sources/realomni.yaml"))
    cfg["camera"]["codec"] = "png"
    path = _write_recording(tmp_path / "header-clock.mcap", header_offset_ns=125_000_000)
    rec = _normalize(path, cfg)
    for stream in rec.streams.values():
        assert stream.axis.t_ns[0] == 1_125_000_000  # Deliberately differs from MCAP log time.
        assert stream.axis.semantics == "header"
        assert stream.axis.source["field"] == "header.timestamp"
        assert stream.axis.source["verified"] is False
    checks = _checks(rec)
    assert checks["l0_time_semantics"].status == INSUFFICIENT
    assert "timestamp field/unit unresolved" not in checks["l0_units"].summary
    assert "position unit" in checks["l0_units"].summary


def test_public_optical_origin_does_not_approve_pose_scale_world_frame_or_tcp(tmp_path):
    from umi2robot.configuration import config_path, read_yaml
    cfg = read_yaml(config_path("sources/realomni.yaml"))
    cfg["camera"]["codec"] = "png"
    rec = _normalize(_write_recording(tmp_path / "optical-origin.mcap"), cfg)
    for hand in ("left", "right"):
        pose = rec.streams[f"pose.{hand}"]
        assert pose.reference == "camera0_optical_center"
        assert pose.frame == "unknown" and pose.unit == "unknown"
    assert rec.tcp_model == {}
    assert _checks(rec)["l0_device_version"].status == INSUFFICIENT


def test_missing_camera_metadata_stays_on_hold(tmp_path):
    rec = _normalize(_write_recording(tmp_path / "missing.mcap"))
    assert _checks(rec)["l0_calibration"].status == INSUFFICIENT
    for hand in ("left", "right"):
        assert rec.meta["source_metadata"]["hands"][hand]["camera_info"]["count"] == 0


def test_camera_size_mismatch_preserves_each_hand_parameters_and_roundtrips(tmp_path):
    left, right = _camera(200, (640, 480)), _camera(230, (640, 480))
    rec = _normalize(_write_recording(tmp_path / "sizes.mcap", {"left": [left], "right": [right]}))
    assert _checks(rec)["l0_calibration"].status == INSUFFICIENT
    for hand, raw in (("left", left), ("right", right)):
        np.testing.assert_array_equal(np.asarray(rec.camera[hand]["K"]).reshape(-1), raw["K"])
        assert rec.camera[hand]["D"] == raw["D"]
        assert rec.camera[hand]["T_b_c"] == raw["T_b_c"]
        observed = rec.meta["source_metadata"]["hands"][hand]
        assert observed["camera"]["calibration_size"] == [640, 480]
        assert observed["camera"]["decoded_size"] == [32, 24]
        assert observed["camera"]["size_matches"] is False
        assert observed["camera"]["unresolved_reasons"]
        assert rec.camera[hand]["unresolved"] is True
    write_normalized(rec, str(tmp_path / "normalized"))
    back = read_normalized(str(tmp_path / "normalized"))
    assert back.camera == rec.camera
    assert back.meta["source_metadata"] == rec.meta["source_metadata"]


def test_repeated_metadata_with_different_headers_is_stable(tmp_path):
    cal = _camera()
    rec = _normalize(_write_recording(tmp_path / "stable.mcap", {h: [cal, cal, cal] for h in ("left", "right")},
                                      {h: ["das_gripper_v4"] * 3 for h in ("left", "right")}))
    for hand in ("left", "right"):
        observed = rec.meta["source_metadata"]["hands"][hand]
        for kind in ("camera_info", "robot_info"):
            agg = observed[kind]
            assert agg["count"] == 3 and agg["changed"] is False and agg["change_count"] == 0
            assert agg["first_fingerprint"] == agg["last_fingerprint"]
            assert "header" not in agg["first"] and "pose" not in agg["first"]
        assert observed["camera"]["size_matches"] is True


def test_transient_calibration_change_cannot_be_hidden_by_equal_first_and_last(tmp_path):
    a, b = _camera(), _camera(24.0)
    rec = _normalize(_write_recording(tmp_path / "changed.mcap", {"left": [a, b, a], "right": [a]}))
    observed = rec.meta["source_metadata"]["hands"]
    agg = observed["left"]["camera_info"]
    assert agg["first"] == agg["last"]
    assert agg["changed"] is True and agg["change_count"] >= 1
    assert len(agg["variants"]) >= 2
    assert observed["right"]["camera_info"]["changed"] is False
    assert rec.camera["left"]["unresolved"] is True
    assert any("camera.left" in reason for reason in rec.meta["unresolved"])
    assert _checks(rec)["l0_calibration"].status == INSUFFICIENT


def test_transient_decoded_resolution_change_cannot_hide_behind_final_size(tmp_path):
    cal = _camera()
    cfg = _config()
    cfg["camera"] = {"codec": "png", **{h: _resolved_camera(cal) for h in ("left", "right")}}
    path = _write_recording(tmp_path / "image-size-change.mcap", {h: [cal] for h in ("left", "right")},
                            image_sizes={"left": [(32, 24), (64, 48), (32, 24)]})
    rec = _normalize(path, cfg)
    assert rec.streams["image.left"].width == 32
    assert rec.meta["source_metadata"]["hands"]["left"]["camera"]["decoded_size_changes"] == 2
    assert rec.camera["left"]["unresolved"] is True
    assert _checks(rec)["l0_calibration"].status == INSUFFICIENT


@pytest.mark.parametrize("robots, expected", [
    ({"left": "das_gripper_v4", "right": "das_gripper_v4"}, "V4"),
    ({"left": "das_gripper", "right": "das_gripper"}, "unknown"),
    ({"left": "das_gripper_v4", "right": "das_gripper"}, "unknown"),
    ({"left": "das_gripper_v4"}, "unknown"),
])
def test_device_version_requires_explicit_identification_for_both_hands(tmp_path, robots, expected):
    rec = _normalize(_write_recording(tmp_path / "device.mcap", robots=robots))
    assert rec.meta["device_version"] == expected
    assert _checks(rec)["l0_device_version"].status == (PASS if expected == "V4" else INSUFFICIENT)


def test_explicit_system_identifiers_can_resolve_generic_robot_names(tmp_path):
    path = _write_recording(tmp_path / "system-version.mcap",
                            robots={h: "das_gripper" for h in ("left", "right")},
                            systems={h: ["gripper_v4"] * 3 for h in ("left", "right")})
    rec = _normalize(path)
    assert rec.meta["device_version"] == "V4"
    for hand in ("left", "right"):
        agg = rec.meta["source_metadata"]["hands"][hand]["system_info"]
        assert agg["count"] == 3 and agg["changed"] is False
        assert agg["first"] == {"module_name": "gripper_v4"}


@pytest.mark.parametrize("robots", [
    {"left": ["das_gripper_v4", "das_gripper_v3", "das_gripper_v4"], "right": "das_gripper_v4"},
    {"left": "das_gripper_v3", "right": "das_gripper_v4"},
])
def test_device_conflicts_do_not_choose_first_or_last_version(tmp_path, robots):
    rec = _normalize(_write_recording(tmp_path / "device-conflict.mcap", robots=robots))
    assert rec.meta["device_version"] == "unknown"
    assert rec.meta["source_metadata"]["device_version"]["conflicts"]
    assert any("device_version" in reason for reason in rec.meta["unresolved"])
    assert _checks(rec)["l0_device_version"].status == INSUFFICIENT


def test_matching_explicit_calibration_remains_authoritative(tmp_path):
    cal = _camera()
    cfg = _config()
    cfg["camera"] = {"codec": "png", **{h: _resolved_camera(cal) for h in ("left", "right")}}
    rec = _normalize(_write_recording(tmp_path / "verified.mcap", {h: [cal] for h in ("left", "right")}), cfg)
    assert _checks(rec)["l0_calibration"].status == PASS
    assert rec.camera["left"]["basis"] == "reviewed synthetic calibration"


@pytest.mark.parametrize("raw_fx, status", [(20.0, PASS), (24.0, INSUFFICIENT)])
def test_explicit_scalar_intrinsics_keep_existing_contract_and_detect_conflicts(tmp_path, raw_fx, status):
    cfg = _config()
    external = _resolved_camera(_camera())
    external.pop("K")
    external["intrinsics"] = {"fx": 20.0, "fy": 21.0, "cx": 16.0, "cy": 12.0}
    cfg["camera"] = {"codec": "png", **{h: deepcopy(external) for h in ("left", "right")}}
    rec = _normalize(_write_recording(tmp_path / "scalar-intrinsics.mcap",
                                      {h: [_camera(raw_fx)] for h in ("left", "right")}), cfg)
    assert rec.camera["left"]["intrinsics"] == external["intrinsics"]
    assert _checks(rec)["l0_calibration"].status == status


@pytest.mark.parametrize("nested", [False, True])
def test_external_scalar_intrinsics_without_source_metadata_remain_usable(tmp_path, nested):
    cfg = _config()
    intrinsics = {"fx": 20.0, "fy": 21.0, "cx": 16.0, "cy": 12.0}
    cfg["camera"] = {"codec": "png", "unresolved": False, "verified": True,
                     "basis": "reviewed synthetic calibration",
                     **({"intrinsics": intrinsics} if nested else intrinsics)}
    rec = _normalize(_write_recording(tmp_path / "scalar-external.mcap"), cfg)
    assert _checks(rec)["l0_calibration"].status == PASS


def test_missing_source_metadata_does_not_erase_reviewed_external_calibration(tmp_path):
    cfg = _config()
    cfg["camera"] = {"codec": "png", **{h: _resolved_camera(_camera()) for h in ("left", "right")}}
    rec = _normalize(_write_recording(tmp_path / "external-calibration.mcap"), cfg)
    assert _checks(rec)["l0_calibration"].status == PASS
    assert rec.camera["left"]["K"] == cfg["camera"]["left"]["K"]


def test_observed_device_version_is_available_when_selecting_tcp_parameters(tmp_path):
    cfg = _config()
    cfg.pop("tcp_model")
    cfg["tcp_transform"] = {"V4": {"translation_m": [0.0, 0.0, 0.15],
                                     "rotation_quat_xyzw": [0.0, 0.0, 0.0, 1.0]}}
    rec = _normalize(_write_recording(tmp_path / "tcp-version.mcap"), cfg)
    assert rec.meta["device_version"] == "V4"
    assert rec.tcp_model["translation_m"] == [0.0, 0.0, 0.15]
    assert _checks(rec)["l0_device_version"].status == PASS


@pytest.mark.parametrize("raw", [[_camera(24.0)], [_camera(), _camera(24.0), _camera()]])
def test_explicit_calibration_is_preserved_but_conflicting_source_stays_on_hold(tmp_path, raw):
    cal = _camera()
    cfg = _config()
    cfg["camera"] = {"codec": "png", **{h: _resolved_camera(cal) for h in ("left", "right")}}
    original = deepcopy(cfg)
    rec = _normalize(_write_recording(tmp_path / "verified-conflict.mcap", {"left": raw, "right": [cal]}), cfg)
    assert rec.camera["left"]["K"] == cfg["camera"]["left"]["K"]
    assert rec.camera["left"]["unresolved"] is True
    assert rec.camera["right"]["unresolved"] is False
    assert _checks(rec)["l0_calibration"].status == INSUFFICIENT
    assert cfg == original


def test_explicit_device_version_conflict_preserves_config_and_stays_on_hold(tmp_path):
    cfg = _config()
    cfg["device_version"] = "V3"
    rec = _normalize(_write_recording(tmp_path / "configured-device.mcap"), cfg)
    assert rec.meta["device_version"] == "V3"
    assert rec.meta["source_metadata"]["device_version"]["observed"] == "V4"
    assert rec.meta["source_metadata"]["device_version"]["conflicts"]
    assert _checks(rec)["l0_device_version"].status == INSUFFICIENT


def test_metadata_is_collected_in_one_pass_and_does_not_leak_to_next_recording(tmp_path, monkeypatch):
    import umi2robot.adapters.mcap as mcap_module

    first = _write_recording(tmp_path / "first.mcap", {h: [_camera()] for h in ("left", "right")})
    second = _write_recording(tmp_path / "second.mcap", robots={})
    calls = []
    read = mcap_module.iter_messages

    def counted(path, *args, **kwargs):
        calls.append(str(path))
        yield from read(path, *args, **kwargs)

    monkeypatch.setattr(mcap_module, "iter_messages", counted)
    cfg = _config()
    original = deepcopy(cfg)
    adapter = RealOmniAdapter(cfg)
    a = adapter.normalize(RecordingRef(str(first), "realomni"))
    b = adapter.normalize(RecordingRef(str(second), "realomni"))
    assert calls == [str(first), str(second)]
    assert a.meta["device_version"] == "V4"
    assert b.meta["device_version"] == "unknown"
    assert _checks(b)["l0_calibration"].status == INSUFFICIENT
    for hand in ("left", "right"):
        assert b.meta["source_metadata"]["hands"][hand]["camera_info"]["count"] == 0
        assert b.meta["source_metadata"]["hands"][hand]["robot_info"]["count"] == 0
    assert cfg == original

def test_v3_recovery_pins_both_raw_files_and_keeps_inference_separate_from_observation(tmp_path):
    from umi2robot.adapters.realomni_identity import METHOD, camera_digest
    from umi2robot.configuration import sha256_file

    cfg = _config()
    cfg["device_identity"] = {"method": METHOD}
    cameras = {"left": [_camera(19.)], "right": [_camera(27.)]}
    names = {h: "das_gripper" for h in cameras}
    candidate = _write_recording(tmp_path / "unversioned.mcap", cameras, names)
    witness = _write_recording(tmp_path / "reference.mcap", cameras, {h: "das_gripper_v3" for h in cameras})
    extra = {"relative_path": candidate.name, "sha256": sha256_file(candidate),
             "v3_reference_path": witness.name, "v3_reference_sha256": sha256_file(witness),
             **{f"{h}_camera_sha256": camera_digest(values[0]) for h, values in cameras.items()}}
    adapter = RealOmniAdapter(cfg)
    def normalize(fields=extra):
        return adapter.normalize(RecordingRef(str(candidate), "realomni", extra=fields))

    rec = normalize()
    observed = rec.meta["source_metadata"]["device_version"]
    assert rec.meta["device_version"] == observed["effective"] == "V3"
    assert observed["observed"] == "unknown" and observed["inference"]["method"] == METHOD
    assert observed["inference"]["reference_sha256"] == sha256_file(witness)
    for key in ("sha256", "v3_reference_sha256", "left_camera_sha256"):
        with pytest.raises(ValueError, match="mismatch"):
            normalize({**extra, key: "0"*64})
    swapped = _write_recording(tmp_path / "swapped.mcap", {"right": cameras["left"], "left": cameras["right"]},
                               {h: "das_gripper_v3" for h in cameras})
    with pytest.raises(ValueError, match="left/right order"):
        normalize({**extra, "v3_reference_path": swapped.name, "v3_reference_sha256": sha256_file(swapped)})
    for change in ("camera", "identity", "reference"):
        if change == "reference":
            _write_recording(witness, cameras, {h: ["das_gripper_v3", "das_gripper_v4"] for h in cameras})
            _write_recording(candidate, cameras, names)
        elif change == "camera":
            _write_recording(candidate, {**cameras, "right": [*cameras["right"], _camera(25.)]}, names)
        else:
            _write_recording(candidate, cameras, {**names, "left": "das_gripper_v4"})
        with pytest.raises(ValueError, match="changing wrist|unversioned|stable explicit"):
            normalize({**extra, "sha256": sha256_file(candidate), "v3_reference_sha256": sha256_file(witness)})
