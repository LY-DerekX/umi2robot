"""Candidate origin and timing changes: independent synthetic checks, no run assets needed."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from umi2robot.convert.prepare import tcp_transforms


@pytest.fixture
def exporter(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("export_v4_proxy_tcp_test", scripts / "export_v4_proxy_tcp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LinearReference:
    joint_limits = (0.0, 0.925)
    rotation_matrix = np.eye(3)
    audit = {"contact_definition": {"description": "synthetic centre"}}

    def evaluate(self, widths, mapping="official_viewer"):
        widths = np.asarray(widths, float)
        return {"position_m": np.stack([0.1 + widths, np.full_like(widths, 0.02),
                                         np.full_like(widths, -0.04)], axis=-1)}


def correction(module):
    return {"recording_id": module.RECORDING_ID, "device_version": "V4", "source_sha256": module.SOURCE_SHA256,
            "projection_centre_in_urdf_root_m": [0.0205, 0.001, -0.0033],
            "alignment": {"offsets_ns": {"image.left": -37237106, "image.right": -36480373,
                                           "width.left": 12762894, "width.right": 8519627}}}


def pose_frame(times):
    values = {"t_ns": times, "valid": np.ones(len(times), bool),
              "px": np.arange(len(times), dtype=float), "py": 0.0, "pz": 0.0}
    for i in range(3):
        for j in range(3):
            values[f"r{i}{j}"] = float(i == j)
    return pd.DataFrame(values)


def test_candidate_offset_is_subtracted_in_local_frame_and_orientation_preserved(exporter):
    ref = LinearReference()
    spec = correction(exporter)
    model = exporter.build_model(ref, spec)
    widths = np.array([0.0, 0.05, 0.1])
    transforms = tcp_transforms(model, widths)
    expected = np.array([[0.0795, 0.019, -0.0367], [0.1295, 0.019, -0.0367], [0.1795, 0.019, -0.0367]])
    assert np.allclose(transforms[:, :3, 3], expected, atol=1e-12)
    assert np.allclose(transforms[:, :3, :3], np.eye(3))
    # A local offset must rotate with the hand, rather than being subtracted in world coordinates.
    rw = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    assert np.allclose(rw @ transforms[1, :3, 3] + [1, 2, 3], [0.981, 2.1295, 2.9633])
    assert model["physically_calibrated"] is False
    assert model["uncertainty"]["physical_accuracy_bound_mm"] is None
    assert model["recording_id"] == exporter.RECORDING_ID


def test_positive_encoder_offset_queries_earlier_raw_sample_and_keeps_epoch_integers(exporter):
    origin = 1772782647000000001
    times = origin + np.array([0, 20_000_000, 40_000_000], dtype=np.int64)
    width = pd.DataFrame({"t_ns": times, "valid": True, "v0": [0.01, 0.03, 0.05]})
    queries = origin + np.array([0, 20_000_000, 30_000_000, 60_000_000], dtype=np.int64)
    result, valid, left, right, span = exporter.align_width(queries, width, 10_000_000)
    assert valid.tolist() == [False, True, True, False]
    assert np.allclose(result[valid], [0.02, 0.03])
    assert left[2] == right[2] == 1 and span[2] == 0
    assert np.array_equal(width.t_ns, times)


def test_image_pairs_correct_both_axes_once_and_preserve_raw_timestamps(exporter):
    origin = 1772782647000000001
    times = origin + np.array([0, 20_000_000, 40_000_000], dtype=np.int64)
    pose = pose_frame(times)
    width = pd.DataFrame({"t_ns": times, "valid": True, "v0": [0.01, 0.03, 0.05]})
    image_times = origin + np.array([10_000_000, 30_000_000, 50_000_000, 70_000_000], dtype=np.int64)
    image = pd.DataFrame({"t_ns": image_times, "valid": True, "frame_index": [0, 1, 2, 3]})
    result = exporter.image_pairs("left", image, pose, width, LinearReference(), np.zeros(3),
                                  {"image.left": -10_000_000, "width.left": 10_000_000})
    assert result.valid.tolist() == [False, True, True, False]
    assert np.array_equal(result.image_recorded_t_ns, image_times)
    assert np.array_equal(result.effective_t_ns, image_times - 10_000_000)
    assert result.effective_t_ns.dtype == np.dtype("int64")
    assert np.allclose(result.loc[result.valid, "width_m"], [0.02, 0.04])
    assert np.allclose(result.loc[result.valid, "tcp_x_m"], [1.12, 2.14])
    valid = result.valid
    assert (result.loc[valid, "width_left_corrected_t_ns"] - result.loc[valid, "width_left_recorded_t_ns"] == 10_000_000).all()
    assert result.loc[~valid, ["tcp_x_m", "tcp_qw"]].isna().all().all()
    assert np.array_equal(image.t_ns, image_times)


def test_all_invalid_image_pairs_have_no_extrapolated_tcp(exporter):
    times = np.array([0, 20_000_000], dtype=np.int64)
    image = pd.DataFrame({"t_ns": [-20_000_000], "valid": [True], "frame_index": [0]})
    width = pd.DataFrame({"t_ns": times, "valid": True, "v0": [0.01, 0.03]})
    result = exporter.image_pairs("left", image, pose_frame(times), width, LinearReference(), np.zeros(3),
                                  {"image.left": 0, "width.left": 0})
    assert not result.valid.any()
    assert np.isnan(result.tcp_x_m[0]) and np.isnan(result.tcp_qw[0])


@pytest.mark.parametrize("change", [{"recording_id": "another-recording"}, {"device_version": "V3"},
                                    {"source_sha256": "0" * 64}, {"projection_centre_in_urdf_root_m": [0, 0]},
                                    {"alignment": {"offsets_ns": {"image.left": True}}}])
def test_correction_evidence_scope_and_parameters_are_validated(exporter, tmp_path, change):
    path = tmp_path / "corrections.json"
    path.write_text(json.dumps({**correction(exporter), **change}))
    with pytest.raises(ValueError):
        exporter.load_corrections(path)


def test_original_output_directory_cannot_be_overwritten(exporter, tmp_path, monkeypatch):
    legacy = tmp_path / "original"
    legacy.mkdir()
    original = legacy / "tcp_model.json"
    original.write_bytes(b"original model bytes\n")
    monkeypatch.setattr(exporter, "LEGACY_OUT", legacy)
    for target in (legacy, legacy / "nested"):
        with pytest.raises(ValueError, match="original v1 output"):
            exporter.export(tmp_path / "missing_input", tmp_path, target)
    assert original.read_bytes() == b"original model bytes\n"


def test_nested_timing_scope_cannot_conflict_with_origin_evidence(exporter, tmp_path):
    value = correction(exporter)
    value["alignment"]["recording_id"] = "another-recording"
    path = tmp_path / "conflicting.json"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="scopes disagree"):
        exporter.load_corrections(path)


def normalized_metadata():
    streams = {}
    for hand in ("left", "right"):
        for kind in ("pose", "width", "image"):
            stream = {"clock": "realomni_recorded_header", "semantics": "header",
                      "time_source": {"field": "header.timestamp", "unit": "ns", "verified": True,
                                      "basis": "evidence/source_contract.json"}}
            if kind != "image":
                stream["unit"] = "m"
            if kind == "pose":
                stream["reference"] = "camera0_optical_center"
            streams[f"{kind}.{hand}"] = stream
    return {"streams": streams, "meta": {},
            "clocks": {"realomni_recorded_header": {"verified": True, "method": "source_specification"}}}


@pytest.mark.parametrize("stream,key,value", [
    ("image.left", "clock", "another_clock"),
    ("image.right", "semantics", "derived"),
    ("pose.left", "clock", "unknown"),
    ("width.right", "unit", "unknown"),
    ("pose.right", "reference", "tcp"),
])
def test_every_stream_requires_original_header_contract(exporter, stream, key, value):
    metadata = normalized_metadata()
    exporter.validate_normalized_contract(metadata)
    metadata["streams"][stream][key] = value
    with pytest.raises(ValueError, match=stream):
        exporter.validate_normalized_contract(metadata)


@pytest.mark.parametrize("key,value", [("verified", False), ("unit", "ms"),
                                      ("field", "video_pts"), ("basis", "")])
def test_image_timestamps_require_verified_header_source(exporter, key, value):
    metadata = normalized_metadata()
    metadata["streams"]["image.left"]["time_source"][key] = value
    with pytest.raises(ValueError, match="image.left"):
        exporter.validate_normalized_contract(metadata)


@pytest.mark.parametrize("placement", ["recording_flag", "recording_provenance", "image_axis"])
def test_already_applied_alignment_is_rejected(exporter, placement):
    metadata = normalized_metadata()
    if placement == "recording_flag":
        metadata["meta"]["empirical_alignment_applied"] = True
    elif placement == "recording_provenance":
        metadata["meta"]["empirical_alignment"] = {"applied": True}
    else:
        metadata["streams"]["image.right"]["time_source"]["empirical_alignment_applied"] = True
    with pytest.raises(ValueError, match="already applied"):
        exporter.validate_normalized_contract(metadata)


def test_reference_clock_must_be_verified_and_unmapped(exporter):
    metadata = normalized_metadata()
    metadata["clocks"]["realomni_recorded_header"]["verified"] = False
    with pytest.raises(ValueError, match="reference clock"):
        exporter.validate_normalized_contract(metadata)
    metadata["clocks"]["realomni_recorded_header"] = {"verified": True, "method": "source_specification", "to": "another_clock"}
    with pytest.raises(ValueError, match="reference clock"):
        exporter.validate_normalized_contract(metadata)
