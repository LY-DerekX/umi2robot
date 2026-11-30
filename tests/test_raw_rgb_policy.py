"""Raw RGB may be used without promoting camera metadata into calibration evidence."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from umi2robot.adapters.base import RecordingRef
from umi2robot.configuration import config_path, read_yaml, resolve_path, sha256_file
from umi2robot.convert.prepare import prepare
from umi2robot.pipeline.jobs import load_experiment
from umi2robot.pipeline.release import training_episodes
from umi2robot.qc.core import load_policy, load_thresholds
from umi2robot.qc.runner import evaluate_object
from umi2robot.testing.synthetic import SyntheticAdapter, create_fixture

from test_realomni_metadata import _camera, _normalize, _write_recording
from test_release import row


RGB_QC = "qc/realomni_raw_rgb.yaml"
RGB_EXPERIMENT = "experiments/exp001_realomni_500g_raw_rgb.yaml"


def rgb_policy():
    return load_thresholds(str(config_path(RGB_QC)))


@pytest.mark.parametrize("with_mismatched_metadata", [False, True], ids=["missing", "mismatched"])
def test_camera_uncertainty_remains_visible_but_only_strict_profile_holds(tmp_path, with_mismatched_metadata):
    cameras = {h: [_camera(size=(640, 480))] for h in ("left", "right")} if with_mismatched_metadata else None
    path = _write_recording(tmp_path / "source.mcap", cameras=cameras)
    source_digest = sha256_file(path)
    rec = _normalize(path)
    camera_before, metadata_before = deepcopy(rec.camera), deepcopy(rec.meta)

    strict = evaluate_object(rec, "L0")
    rgb = evaluate_object(rec, "L0", rgb_policy())
    strict_check = next(c for c in strict["results"] if c["id"] == "l0_calibration")
    rgb_check = next(c for c in rgb["results"] if c["id"] == "l0_calibration")

    assert strict["decision"] == "hold" and strict["insufficient"] == ["l0_calibration"]
    assert rgb["decision"] == "release" and rgb["insufficient"] == []
    assert rgb_check == strict_check and rgb_check["status"] == "insufficient"
    assert any("l0_calibration" in d for d in rgb["diagnostics"])
    for hand in ("left", "right"):
        observation = rgb_check["facts"]["hands"][hand]["source_observation"]
        assert observation["decoded_size"] == [32, 24]
        assert observation["calibration_size"] == ([640, 480] if with_mismatched_metadata else None)
        assert observation["unresolved_reasons"]
        assert rec.camera[hand]["unresolved"] is True
    assert rec.camera == camera_before and rec.meta == metadata_before
    assert sha256_file(path) == source_digest


@pytest.mark.parametrize("fault,check,decision", [
    ("time", "l0_time_semantics", "hold"),
    ("unit", "l0_units", "hold"),
    ("tcp", "l0_device_version", "hold"),
    ("range", "l0_width_range", "drop"),
    ("constant", "l0_width_constant", "drop"),
])
def test_raw_rgb_keeps_other_data_gates(tmp_path, fault, check, decision):
    rec = _normalize(_write_recording(tmp_path / "source.mcap"))
    assert evaluate_object(rec, "L0", rgb_policy())["decision"] == "release"
    context = {}
    if fault == "time":
        rec.streams["image.left"].axis.source["verified"] = False
    elif fault == "unit":
        rec.streams["pose.left"].unit = "unknown"
    elif fault == "tcp":
        rec.tcp_model = {}
    elif fault == "range":
        rec.streams["width.left"].value[:] = [0.5, 0.6, 0.7]
    elif fault == "constant":
        rec.streams["width.left"].value[:] = 0.02
        context["opening_review"] = {"by_hand": {"left": "sensor_fault"}}

    result = evaluate_object(rec, "L0", rgb_policy(), **context)
    assert result["decision"] == decision
    assert check in result["insufficient"] + result["blocking"]
    assert "l0_calibration" not in result["insufficient"] + result["blocking"]


def test_experiment_acceptance_and_release_are_bound_to_the_new_purpose():
    strict = load_thresholds()
    rgb = rgb_policy()
    assert rgb["stages"]["L0"]["required"] == [c for c in strict["stages"]["L0"]["required"] if c != "l0_calibration"]
    assert "l0_calibration" in strict["stages"]["L0"]["required"]
    assert "l0_calibration" in rgb["stages"]["L0"]["diagnostic"]
    assert rgb["stages"]["L0"]["critical"] == strict["stages"]["L0"]["critical"]
    assert rgb["stages"]["L1"] == strict["stages"]["L1"]
    assert rgb["stages"]["L2"] == strict["stages"]["L2"]
    assert rgb["thresholds"] == strict["thresholds"] and rgb["evidence"] == strict["evidence"]
    assert rgb["purpose"] != strict["purpose"]

    experiment_path = config_path(RGB_EXPERIMENT)
    experiment = load_experiment(experiment_path)
    acceptance_path = resolve_path(experiment["acceptance"]["config"], experiment_path.parent)
    acceptance = read_yaml(acceptance_path)
    assert experiment["qc"] == rgb
    assert acceptance["scope"]["purpose"] == rgb["purpose"]
    assert acceptance["scope"]["data"] == experiment["id"]
    assert read_yaml(resolve_path(acceptance["processing"]["qc"], acceptance_path.parent)) == rgb
    assert acceptance["frozen"] is False

    rules = {level: load_policy(level, str(config_path(RGB_QC))).version for level in ("L0", "L1", "L2")}
    released = row("rgb", 0, purpose=rgb["purpose"],
                   l0_rule_version=rules["L0"], l1_rule_version=rules["L1"], l2_rule_version=rules["L2"])
    assert training_episodes([released], "m1", rgb["purpose"], rules) == [0]
    with pytest.raises(ValueError):
        training_episodes([released], "m1", strict["purpose"], rules)


def test_raw_rgb_preparation_and_pixels_do_not_depend_on_camera_intrinsics(tmp_path):
    raw = create_fixture(tmp_path / "raw", episodes=1, frames=200, fps=50, hands=["left", "right"])
    path = next(Path(raw).glob("recording_*.json"))
    adapter = SyntheticAdapter({})
    calibrated = adapter.normalize(RecordingRef(str(path), "synthetic"))
    unresolved = deepcopy(calibrated)
    unresolved.camera = {"unresolved": True}
    unresolved.meta["unresolved"] = ["camera.left: missing calibration", "camera.right: missing calibration"]
    camera_before, metadata_before = deepcopy(unresolved.camera), deepcopy(unresolved.meta)
    source_digest = sha256_file(path)
    assert evaluate_object(unresolved, "L0", rgb_policy())["decision"] == "release"
    config = read_yaml(config_path("convert/default.yaml"))
    expected, _ = prepare(calibrated, config)
    actual, _ = prepare(unresolved, config)
    assert len(expected) == len(actual) == 1
    for name in ("state", "action", "image_ref", "t_ns"):
        np.testing.assert_array_equal(getattr(actual[0], name), getattr(expected[0], name))
    for index, hand in enumerate(actual[0].hands):
        indices = actual[0].image_ref[:3, index]
        before = adapter.open_frames(calibrated, f"image.{hand}").frames(indices, (64, 48))
        after = adapter.open_frames(unresolved, f"image.{hand}").frames(indices, (64, 48))
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)
    assert unresolved.camera == camera_before and unresolved.meta == metadata_before
    assert sha256_file(path) == source_digest
