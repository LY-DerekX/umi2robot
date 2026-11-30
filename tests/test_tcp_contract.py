"""Candidate TCP usage must remain scoped and distinct from calibrated evidence."""
import json

import pytest

from umi2robot.adapters.base import RecordingRef
from umi2robot.adapters.realomni import RealOmniAdapter
from umi2robot.configuration import sha256_file
from umi2robot.geometry.tcp_contract import is_approximate_tcp, load_tcp_model, validate_tcp_usage
from umi2robot.pipeline.evidence import expected_versions, referenced_content
from umi2robot.qc.checks.l0_raw import run as run_l0
from test_prepare_pipeline import recording
from test_realomni_metadata import _config, _write_recording


def candidate():
    return {"version": "candidate-2", "status": "approximate_tcp_candidate", "physically_calibrated": False,
            "recording_id": "scoped", "device_version": "V4", "applicable_hands": ["left", "right"],
            "translation_m": [.094277, -.000629, -.041344], "rotation_xyzw": [0, 0, 0, 1],
            "physical_accuracy_bound_mm": None,
            "assumptions": ["Recorded origin follows the camera projection centre"],
            "uncertainties": {"origin_alternative_separation_mm": 20.8, "interpretation": "not an accuracy bound"}}


def test_candidate_opt_in_does_not_override_scope():
    model = candidate()
    with pytest.raises(ValueError, match="explicit allow_approximate_tcp"):
        validate_tcp_usage(model, "scoped", "V4", hands=["right"])
    validate_tcp_usage(model, "scoped", "V4", True, hands=["left", "right"])
    for rid, device, hands, message in [
        ("another", "V4", ["right"], "recording_id"),
        ("scoped", "V3", ["right"], "device_version"),
        ("scoped", "V4", ["other"], "applicable_hands"),
    ]:
        with pytest.raises(ValueError, match=message):
            validate_tcp_usage(model, rid, device, True, hands=hands)
    with pytest.raises(ValueError, match="boolean"):
        validate_tcp_usage(model, "scoped", "V4", "true")


def test_explicit_uncalibrated_child_cannot_be_promoted_by_parent():
    model = {"physically_calibrated": True, "hands": {"right": candidate()}}
    assert is_approximate_tcp(model)
    with pytest.raises(ValueError, match="Approximate TCP"):
        validate_tcp_usage(model, "scoped", "V4", hands=["right"])
    with pytest.raises(ValueError, match="does not cover hand"):
        validate_tcp_usage(model, "scoped", "V4", True, hands=["left"])


def test_legacy_numerical_model_keeps_existing_usage():
    model = {"translation_m": [0, 0, .1], "rotation_xyzw": [0, 0, 0, 1]}
    assert not is_approximate_tcp(model)
    validate_tcp_usage(model, "any", "any", hands=["right"])


def test_referenced_model_paths_and_ambiguous_config(tmp_path):
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(candidate()))
    assert load_tcp_model({"tcp_model_file": "candidate.json"}, tmp_path) == candidate()
    with pytest.raises(ValueError, match="not both"):
        load_tcp_model({"tcp_model_file": str(path), "tcp_model": candidate()})
    path.write_text("[]")
    with pytest.raises(ValueError, match="model mapping"):
        load_tcp_model({"tcp_model_file": str(path)})


def test_adapter_loads_scoped_file_and_verifies_raw_source(tmp_path):
    raw = _write_recording(tmp_path / "source.mcap")
    model = {**candidate(), "source_sha256": sha256_file(raw)}
    path = tmp_path / "tcp.json"
    path.write_text(json.dumps(model))
    cfg = _config()
    cfg.pop("tcp_model")
    cfg["tcp_model_file"] = str(path)
    ref = RecordingRef(str(raw), "realomni", extra={"_pipeline_recording_id": "scoped"})
    rec = RealOmniAdapter(cfg).normalize(ref)
    assert rec.tcp_model == model
    assert rec.meta["tcp_source_sha256"] == sha256_file(raw)
    assert rec.meta["tcp_model_file"]["sha256"] == sha256_file(path)
    assert rec.tcp_model["physical_accuracy_bound_mm"] is None
    model["source_sha256"] = "0" * 64
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="source_sha256 scope"):
        RealOmniAdapter(cfg).normalize(ref)


def test_l0_candidate_warns_only_for_explicit_exploratory_policy():
    rec = recording()
    rec.tcp_model = {**candidate(), "recording_id": rec.recording_id, "device_version": rec.meta["device_version"]}
    checks = lambda context: {r.id: r for r in run_l0(rec, context)}
    assert checks({})["l0_device_version"].status == "insufficient"
    allowed = {"thresholds": {"L0": {"tcp": {"allow_approximate": True}}}}
    result = checks(allowed)["l0_device_version"]
    assert result.status == "warn" and result.facts["approximate_tcp"] is True
    rec.tcp_model["recording_id"] = "other"
    assert checks(allowed)["l0_device_version"].status == "insufficient"


def test_file_contents_bind_evidence_but_candidate_never_claims_calibration(tmp_path):
    path = tmp_path / "tcp.json"
    model = candidate()
    path.write_text(json.dumps(model))
    cfg = {"adapter_version": "a1", "use_hands": ["right"], "tcp_model_file": str(path)}
    assert expected_versions("realomni", cfg, ["V4"], base_dir=tmp_path)["tcp_params:V4"] is None
    first_hash = referenced_content(cfg)[str(path)]
    # A renamed status does not override the explicit uncalibrated field.
    model["status"] = "approved"
    path.write_text(json.dumps(model))
    assert expected_versions("realomni", cfg, ["V4"])["tcp_params:V4"] is None
    assert referenced_content(cfg)[str(path)] != first_hash
    # Older calibrated numerical files still produce content-bound identities.
    model = {"translation_m": [0, 0, .1], "rotation_xyzw": [0, 0, 0, 1], "device_version": "V4"}
    path.write_text(json.dumps(model))
    first = expected_versions("realomni", cfg, ["V4", "V3"])
    assert first["tcp_params:V4"] and first["tcp_params:V3"] is None
    model["translation_m"][2] = .11
    path.write_text(json.dumps(model))
    assert expected_versions("realomni", cfg, ["V4"])["tcp_params:V4"] != first["tcp_params:V4"]


def test_invalid_file_does_not_fall_back_to_unrelated_transform(tmp_path):
    path = tmp_path / "tcp.json"
    path.write_text("[]")
    cfg = {"adapter_version": "a1", "tcp_model_file": str(path), "tcp_transform": {
        "V4": {"translation_m": [0, 0, .1], "rotation_xyzw": [0, 0, 0, 1]}}}
    assert expected_versions("realomni", cfg, ["V4"])["tcp_params:V4"] is None
