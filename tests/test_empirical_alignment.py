"""Estimated relative alignment must preserve raw clocks and frame identities."""
import copy
import hashlib

import numpy as np
import pytest

from umi2robot.convert.alignment import apply_empirical_alignment, shift_times
from umi2robot.convert.prepare import map_clock, prepare
from umi2robot.schema.segment import read_segment, write_segment

from test_prepare_pipeline import config, recording


def specification(tmp_path):
    basis = tmp_path / "timing.json"
    basis.write_text('{"status":"relative alignment estimate"}\n')
    return {
        "version": "alignment-test-1", "status": "estimated_relative_alignment",
        "recording_id": "recording", "device_version": "test1", "basis": str(basis),
        "reference_clock": "pose",
        "offsets_ns": {"image.right": -37_000_000, "width.right": 13_000_000},
    }


def delayed_recording():
    rec = recording()
    # Image stamped 37 ms late; opening stamped 13 ms early relative to pose.
    rec.streams["image.right"].axis.t_ns = rec.streams["image.right"].axis.t_ns + 37_000_000
    rec.streams["width.right"].axis.t_ns = rec.streams["width.right"].axis.t_ns - 13_000_000
    return rec


def test_corrections_restore_image_pairing_and_width_ramp_without_mutation(tmp_path):
    expected = prepare(recording(), config())[0][0]
    rec = delayed_recording()
    before = {name: stream.axis.t_ns.copy() for name, stream in rec.streams.items()}
    cfg = {**config(), "empirical_alignment": specification(tmp_path)}
    [actual], report = prepare(rec, cfg)
    assert np.array_equal(actual.t_ns, expected.t_ns)
    assert np.array_equal(actual.image_ref, expected.image_ref)
    assert np.array_equal(actual.image_offset_ns, expected.image_offset_ns)
    assert np.allclose(actual.state, expected.state)
    assert np.allclose(actual.action, expected.action)
    for name, times in before.items():
        assert np.array_equal(rec.streams[name].axis.t_ns, times)
    matches = actual.source["empirical_alignment"]["image_matches"]["right"]
    assert np.array_equal(np.asarray(matches["aligned_ns"]), actual.t_ns + actual.image_offset_ns)
    assert np.all(np.asarray(matches["recorded_ns"]) - matches["aligned_ns"] == 37_000_000)
    assert report["empirical_alignment"]["hardware_synchronization_verified"] is False
    # Preparing a raw normalized recording repeatedly must not apply offsets twice.
    again = prepare(rec, cfg)[0][0]
    assert np.array_equal(actual.state, again.state)
    assert actual.versions == again.versions


def test_alignment_preserves_epoch_nanoseconds_and_checks_overflow():
    epoch = 1_770_000_000_000_000_001
    values = np.array([epoch, epoch + 1], dtype=np.int64)
    assert np.array_equal(shift_times(values, -37_237_106), [epoch - 37_237_106, epoch - 37_237_105])
    with pytest.raises(ValueError, match="overflows"):
        shift_times(np.array([np.iinfo(np.int64).max], dtype=np.int64), 1)
    with pytest.raises(ValueError, match="overflows"):
        shift_times(np.array([np.iinfo(np.int64).min], dtype=np.int64), -1)
    for invalid in (True, 2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="integer nanoseconds"):
            shift_times(values, invalid)


def test_each_hand_uses_its_own_offsets_on_the_common_pose_grid(tmp_path):
    from test_bimanual import two_hands
    expected = prepare(two_hands(recording()), {**config(), "hands": ["left", "right"]})[0][0]
    rec = two_hands(recording())
    for hand, image_delay, encoder_lead in (("left", 36_000_000, 8_000_000),
                                            ("right", 37_000_000, 13_000_000)):
        image, width = rec.streams[f"image.{hand}"], rec.streams[f"width.{hand}"]
        image.axis.t_ns = image.axis.t_ns + image_delay
        width.axis.t_ns = width.axis.t_ns - encoder_lead
    spec = specification(tmp_path)
    spec["offsets_ns"].update({"image.left": -36_000_000, "width.left": 8_000_000})
    [actual], _ = prepare(rec, {**config(), "hands": ["left", "right"], "empirical_alignment": spec})
    assert np.array_equal(actual.t_ns, expected.t_ns)
    assert np.array_equal(actual.image_ref, expected.image_ref)
    assert np.allclose(actual.state, expected.state)
    assert np.allclose(actual.action, expected.action)
    matched = actual.source["empirical_alignment"]["image_matches"]
    assert np.all(np.asarray(matched["left"]["recorded_ns"]) - matched["left"]["aligned_ns"] == 36_000_000)
    assert np.all(np.asarray(matched["right"]["recorded_ns"]) - matched["right"]["aligned_ns"] == 37_000_000)


def test_explicit_invalid_intervals_are_shifted_after_clock_mapping(tmp_path):
    rec = delayed_recording()
    rec.invalid_intervals = [{"stream": "width.right", "t0_ns": 2_087_000_000,
                              "t1_ns": 2_097_000_000, "reason": "encoder invalid"}]
    segments, report = prepare(rec, {**config(), "empirical_alignment": specification(tmp_path)})
    cut = next(c for c in report["cuts"] if c["reason"] == "encoder invalid")
    # source encoder clock -100 ms, then estimated stream +13 ms.
    assert [cut["t0_ns"], cut["t1_ns"]] == [2_000_000_000, 2_010_000_000]
    assert len(segments) == 2
    assert all(not np.any((s.t_ns >= cut["t0_ns"]) & (s.t_ns <= cut["t1_ns"])) for s in segments)


@pytest.mark.parametrize("change,match", [
    ({"recording_id": "other"}, "scope mismatch"),
    ({"device_version": "other"}, "scope mismatch"),
    ({"status": "verified"}, "estimated_relative_alignment"),
    ({"offsets_ns": {"absent.right": 1}}, "absent stream"),
    ({"offsets_ns": {"pose.right": 1}}, "pose remains"),
    ({"offsets_ns": {"image.right": True}}, "integer nanoseconds"),
    ({"offsets_ns": {"image.right": 1.5}}, "integer nanoseconds"),
    ({"reference_clock": "other"}, "reference clock mismatch"),
    ({"unknown": "typo"}, "schema"),
])
def test_bad_scope_or_invalid_specification_fails(tmp_path, change, match):
    spec = {**specification(tmp_path), **change}
    with pytest.raises(ValueError, match=match):
        prepare(recording(), {**config(), "empirical_alignment": spec})


def device_specification(tmp_path):
    spec = specification(tmp_path)
    del spec["recording_id"]
    return {**spec, "scope": "device", "version": "alignment-device-test-1"}


def test_device_scoped_alignment_applies_to_any_recording_of_that_device(tmp_path):
    expected = prepare(recording(), config())[0][0]
    rec = delayed_recording()
    rec.recording_id = "another-recording"
    [actual], report = prepare(rec, {**config(), "empirical_alignment": device_specification(tmp_path)})
    assert np.array_equal(actual.image_ref, expected.image_ref)
    assert np.allclose(actual.state, expected.state)
    assert report["empirical_alignment"]["scope"] == "device"
    assert "recording_id" not in report["empirical_alignment"]


@pytest.mark.parametrize("change,match", [
    ({"recording_id": "recording"}, "must not name recording_id"),
    ({"source_sha256": "0" * 64}, "must not name recording_id or source_sha256"),
    ({"device_version": "other"}, "scope mismatch"),
    ({"scope": "fleet"}, "scope must be"),
])
def test_device_scope_cannot_name_a_recording_or_cross_devices(tmp_path, change, match):
    spec = {**device_specification(tmp_path), **change}
    with pytest.raises(ValueError, match=match):
        prepare(delayed_recording(), {**config(), "empirical_alignment": spec})


def test_recording_scope_still_requires_recording_id(tmp_path):
    spec = specification(tmp_path)
    del spec["recording_id"]
    with pytest.raises(ValueError, match="needs recording_id"):
        prepare(recording(), {**config(), "empirical_alignment": spec})


def test_evidence_and_offsets_change_correction_version_and_sources_are_bound(tmp_path):
    rec, spec = recording(), specification(tmp_path)
    cfg = {**config(), "empirical_alignment": spec}
    original = prepare(rec, cfg)[0][0]
    changed = copy.deepcopy(cfg)
    changed["empirical_alignment"]["offsets_ns"]["image.right"] += 1
    assert prepare(rec, changed)[0][0].versions["correction"] != original.versions["correction"]
    from pathlib import Path
    Path(spec["basis"]).write_text('{"status":"revised alignment estimate"}\n')
    assert prepare(rec, cfg)[0][0].versions["correction"] != original.versions["correction"]
    raw = tmp_path / "recording.mcap"
    raw.write_bytes(b"raw fixture")
    rec.meta["source_file"] = str(raw)
    spec["source_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
    prepare(rec, cfg)
    raw.write_bytes(b"changed source")
    with pytest.raises(ValueError, match="source SHA256 mismatch"):
        prepare(rec, cfg)


def test_no_correction_keeps_previous_alignment_and_already_corrected_input_rejected(tmp_path):
    rec = recording()
    mapped = {name: map_clock(s.axis.t_ns, s.axis.clock, "pose", rec.clocks) for name, s in rec.streams.items()}
    same, provenance = apply_empirical_alignment(rec, mapped, None)
    assert provenance is None
    assert all(np.array_equal(same[name], times) for name, times in mapped.items())
    assert prepare(rec, config())[0][0].versions["correction"] == "none"
    rec.meta["empirical_alignment_applied"] = True
    with pytest.raises(ValueError, match="already applied"):
        prepare(rec, {**config(), "empirical_alignment": specification(tmp_path)})


def test_tcp_candidate_opt_in_and_metadata_survive_segment_roundtrip(tmp_path):
    rec = recording()
    rec.tcp_model.update(status="approximate_CAD_proxy", physically_calibrated=False,
                         recording_id=rec.recording_id, device_version="test1",
                         assumptions=["recorded origin is projection centre"],
                         uncertainty={"physical_accuracy_bound_mm": None})
    cfg = {**config(), "empirical_alignment": specification(tmp_path)}
    with pytest.raises(ValueError, match="allow_approximate_tcp"):
        prepare(rec, cfg)
    cfg["allow_approximate_tcp"] = True
    [segment], _ = prepare(rec, cfg)
    out = tmp_path / "segment"
    write_segment(segment, str(out), max_image_offset_ns=16_700_000,
                  max_pose_span_ns=50_000_000, max_width_span_ns=30_000_000, min_length_s=.2)
    recovered = read_segment(str(out))
    assert recovered.source["tcp_model"]["physically_calibrated"] is False
    assert recovered.source["tcp_model"]["assumptions"] == rec.tcp_model["assumptions"]
    assert recovered.source["empirical_alignment"] == segment.source["empirical_alignment"]
    first_version = segment.versions["tcp_model"]
    rec.tcp_model["translation_m"][0] += .01
    assert prepare(rec, cfg)[0][0].versions["tcp_model"] != first_version
