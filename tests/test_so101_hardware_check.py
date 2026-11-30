"""Checking a real SO-101 against its model: fingertip touches on marks at known places, gripper readout."""
import csv
import importlib.util
import io
from pathlib import Path

import numpy as np
import pytest

from umi2robot.configuration import config_path
from umi2robot.robot.kinematic_check import PITCH_JOINTS, check_touch_points, describe_reading, fit_placement, tip_points
from umi2robot.robot.so101 import Chain, load_robot

ROBOT = load_robot(str(config_path("robots/so101.yaml")))
POINT = np.asarray(ROBOT.cfg["gripper"]["geometry"]["fixed_tip_centre_tip_m"], float)
SCRIPT = Path(__file__).resolve().parents[1] / "scripts/so101_hardware_check.py"


def script():
    spec = importlib.util.spec_from_file_location("so101_hardware_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def touches(marks_sheet, yaw_deg=20.0, centre=(0.24, 0.03, 0.0), seeds=((0, -30, 60, 60, 0), (0, 20, 30, 20, 40))):
    """Joint angles (degrees) that put the fixed fingertip on each mark, once per seed, for a sheet placed at yaw/centre."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    base = np.asarray(marks_sheet, float) @ R + np.asarray(centre)            # sheet centre at `centre`, turned by -yaw
    finger = Chain(ROBOT.chain.joints, tcp_offset=POINT)
    joints, marks = [], []
    for seed in seeds:
        for target, mark in zip(base, marks_sheet):
            T = np.eye(4)
            T[:3, 3] = target
            r = finger.ik(T, np.radians(seed), rot_weight=0.0, max_iters=800, tol_pos=1e-7)
            assert r.pos_err_m < 1e-6
            joints.append(ROBOT._readings(r.q))                               # what LeRobot would report for this pose
            marks.append(mark)
    return np.array(joints), np.array(marks)


SHEET = np.array([[x, y, 0.0] for y in (0.07, 0.0, -0.07) for x in (-0.11, 0.0, 0.11)])


def test_placement_is_a_turn_about_the_vertical_and_a_shift():
    rng = np.random.default_rng(0)
    P = rng.uniform(-0.2, 0.2, (7, 3))
    c, s = np.cos(0.4), np.sin(0.4)
    M = P @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]).T + [0.1, -0.05, 0.02]
    yaw, t, mapped = fit_placement(P, M)
    assert yaw == pytest.approx(0.4) and np.allclose(t, [0.1, -0.05, 0.02]) and np.allclose(mapped, M)


def test_a_correct_arm_puts_the_fingertip_on_every_mark():
    joints, marks = touches(SHEET)
    assert np.ptp(joints[:, 3]) > 20                                         # the two passes use different wrist pitches
    result = check_touch_points(ROBOT, joints, marks, POINT, fit_joints=PITCH_JOINTS)
    assert result["samples"] == 18 and result["rms_mm"] < 0.01 and result["placement"]["yaw_deg"] == pytest.approx(20.0, abs=0.01)
    assert all(abs(v) < 0.02 for v in result["with_offsets"]["offsets_deg"].values()) and result["with_offsets"]["well_determined"]


def test_shifted_joint_zeros_show_up_and_are_recovered():
    # The arm's real angles are the readings plus an offset: LeRobot's zero (middle of the calibrated range) is not the URDF's.
    true_offsets = {"shoulder_lift": 2.5, "elbow_flex": -1.5, "wrist_flex": 2.0}
    joints, marks = touches(SHEET)
    readings = joints - np.array([true_offsets.get(n, 0.0) for n in ROBOT.chain.names])
    plain = check_touch_points(ROBOT, readings, marks, POINT)
    assert plain["rms_mm"] > 4.0 and "with_offsets" not in plain             # centimetre-level, without any tilt to hide in
    fitted = check_touch_points(ROBOT, readings, marks, POINT, fit_joints=PITCH_JOINTS)["with_offsets"]
    assert fitted["well_determined"] and fitted["rms_mm"] < 0.05
    assert fitted["offsets_deg"] == pytest.approx(true_offsets, abs=0.05)
    assert np.allclose(tip_points(ROBOT, readings, POINT, true_offsets), tip_points(ROBOT, joints, POINT))


def test_too_few_or_degenerate_marks_are_refused():
    joints, marks = touches(SHEET, seeds=((0, -30, 60, 60, 0),))
    with pytest.raises(ValueError, match="at least four"):
        check_touch_points(ROBOT, joints[:3], marks[:3], POINT)
    with pytest.raises(ValueError, match="one line"):
        check_touch_points(ROBOT, joints[:3].repeat(2, 0), marks[:3].repeat(2, 0), POINT)   # one row of the sheet
    with pytest.raises(ValueError, match="at least six"):
        check_touch_points(ROBOT, joints[:5], marks[:5], POINT, fit_joints=PITCH_JOINTS)
    with pytest.raises(ValueError):
        check_touch_points(ROBOT, joints, marks, POINT, fit_joints=("gripper",))


def test_reading_description_uses_the_arm_calibration():
    info = describe_reading(ROBOT, [0.0, 0.0, 0.0, 0.0, 0.0], 50.0, POINT)
    assert info["opening_mm"] == pytest.approx(85.8, abs=0.2) and info["tip_distance_mm"] == pytest.approx(88.7, abs=0.2)
    assert info["jaw_angle_deg"] == pytest.approx(53.4, abs=0.1)
    tip = ROBOT.chain.fk(ROBOT._rad(np.zeros(5)))
    assert np.allclose(np.array(info["fingertip_mm"]) / 1000, tip[:3, :3] @ POINT + tip[:3, 3], atol=1e-4)


def test_sheet_capture_and_report_work_end_to_end_without_hardware(tmp_path, capsys):
    tool = script()
    tool.write_sheet(tmp_path / "sheet.pdf", tmp_path / "marks.csv")
    assert (tmp_path / "sheet.pdf").read_bytes()[:4] == b"%PDF"
    marks = tool.read_marks(tmp_path / "marks.csv")
    assert len(marks) == 9 and marks[0] == ("P1", -110.0, 70.0, 0.0) and marks[4] == ("P5", 0.0, 0.0, 0.0)
    sheet = np.array([m[1:] for m in marks]) / 1000.0
    joints, _ = touches(sheet)
    queue = iter(joints)
    reader = lambda: (next(queue), 12.0)                                      # the arm as the operator poses it
    answers = iter([""] * 18)
    rows = tool.capture(ROBOT, reader, marks, tmp_path / "samples.csv", repeat=2, ask=lambda prompt: next(answers))
    assert len(rows) == 18
    header = next(csv.reader(open(tmp_path / "samples.csv", encoding="utf-8")))
    assert header == ["name", "x_mm", "y_mm", "z_mm", *ROBOT.chain.names, "gripper"]
    labels, loaded, loaded_marks = tool.load_samples(tmp_path / "samples.csv", ROBOT.chain.names)
    result = tool.report(ROBOT, labels, loaded, loaded_marks)
    assert result["rms_mm"] < 0.05 and "with_offsets" in result              # readings were rounded to 0.001 degrees
    printed = capsys.readouterr().out
    assert "均方根" in printed and "按官方约定的关节零位可以用" in printed
    out = io.StringIO()
    tool.watch(ROBOT, lambda: (joints[0], 50.0), interval_s=0.0, out=out, iterations=2)
    assert "开口   85.8" in out.getvalue()
    tool.main(["check", str(tmp_path / "samples.csv"), "--robot", str(config_path("robots/so101.yaml")), "--json"])
    assert '"rms_mm"' in capsys.readouterr().out


def test_skipped_marks_and_a_missing_fingertip_point_are_handled(tmp_path):
    tool = script()
    marks = [("A", 0.0, 0.0, 0.0), ("B", 10.0, 0.0, 0.0)]
    answers = iter(["s", ""])
    rows = tool.capture(ROBOT, lambda: (np.zeros(5), 0.0), marks, tmp_path / "s.csv", repeat=1, ask=lambda prompt: next(answers))
    assert [r[0] for r in rows] == ["B"]
    bare = type("R", (), {"cfg": {"gripper": {"geometry": {}}}})()
    with pytest.raises(SystemExit):
        tool.touch_point(bare)


def test_missing_motor_driver_is_reported_with_the_install_command(monkeypatch):
    tool = script()
    import lerobot.robots.so_follower as so

    def missing(config):
        raise ImportError("'feetech-servo-sdk' is required but not installed", name="scservo_sdk")
    monkeypatch.setattr(so, "SO101Follower", missing)
    with pytest.raises(SystemExit, match="feetech-servo-sdk"):
        tool.connect("/dev/null", "determ_follower_arm", config_path("robots/calibration/determ_follower_arm.json").parent)
