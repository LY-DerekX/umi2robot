"""Two SO-101 arms: per-session base calibration, paired planning with clearance, one bi_so_follower command.

Base placement is not fixed, so it is measured every session and only used to keep the arms apart;
each arm plans its own target in its own base frame.
"""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from test_robot_execution import limits, target
from test_so101 import ARM5, CFG
from umi2robot.geometry.frames import make_T
from umi2robot.robot.bimanual import (execute_bimanual, load_base_calibration, load_bimanual, plan_bimanual,
                                        polyline_distance, save_base_calibration, solve_base_transform,
                                        targets_from_relative)
from umi2robot.robot.so101 import SO101

HANDS = ["left", "right"]
T_LR = make_T(Rotation.from_euler("z", 180, degrees=True).as_matrix(), [0.6, 0.0, 0.0])   # arms facing each other


def arms():
    return {h: SO101(CFG, ARM5) for h in HANDS}


def calibration(tmp_path, T=T_LR, rms_limit=None):
    rng = np.random.default_rng(0)
    pts_left = rng.uniform([0.1, -0.2, 0.0], [0.5, 0.2, 0.2], (6, 3))
    pts_right = (pts_left - T[:3, 3]) @ T[:3, :3]                     # the same points in the right base frame
    save_base_calibration(tmp_path / "cal.json", reference="left", other="right", points_reference=pts_left,
                          points_other=pts_right, measured_at="2026-11-05T09:00:00")
    return load_base_calibration(tmp_path / "cal.json", HANDS, max_rms_m=rms_limit)


def test_kabsch_recovers_the_base_transform_and_rejects_degenerate_points():
    rng = np.random.default_rng(1)
    a = rng.uniform(-0.3, 0.3, (5, 3))
    b = (a - T_LR[:3, 3]) @ T_LR[:3, :3] + rng.normal(0, 1e-4, (5, 3))   # 0.1 mm touch noise
    T, rms, residuals = solve_base_transform(a, b)
    assert np.allclose(T, T_LR, atol=2e-3) and rms < 5e-4 and len(residuals) == 5
    with pytest.raises(ValueError, match="collinear"):
        solve_base_transform(np.c_[np.arange(4.), np.zeros(4), np.zeros(4)], np.c_[np.arange(4.), np.zeros(4), np.zeros(4)])
    with pytest.raises(ValueError, match="three"):
        solve_base_transform(a[:2], b[:2])


def test_calibration_file_is_checked_and_bound_by_digest(tmp_path):
    cal = calibration(tmp_path)
    assert np.allclose(cal["transforms"]["right"], T_LR) and len(cal["sha256"]) == 64
    with pytest.raises(ValueError, match="exceeds"):
        load_base_calibration(tmp_path / "cal.json", HANDS, max_rms_m=-1.0)
    raw = json.loads((tmp_path / "cal.json").read_text())
    raw["T_reference_base"]["right"][0][0] = 2.0                       # not a rotation
    (tmp_path / "bad.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="rigid"):
        load_base_calibration(tmp_path / "bad.json", HANDS)
    with pytest.raises(ValueError, match="lacks hands"):
        load_base_calibration(tmp_path / "cal.json", ["left", "right", "third"])


def goals(robots, q):
    return np.concatenate([target(robots[h], q[h]) for h in HANDS])


def test_paired_plan_is_accepted_and_records_distance_and_calibration(tmp_path):
    robots, cal = arms(), calibration(tmp_path)
    q = {h: np.full(5, 10.0) for h in HANDS}
    w = {h: .02 for h in HANDS}
    plan = plan_bimanual(robots, cal, q, w, goals(robots, q), .1, hands=HANDS, clearance_m=.05, limits=limits())
    assert plan.accepted, plan.reasons
    assert plan.checks["min_arm_distance_m"] > .05 and plan.checks["base_calibration_sha256"] == cal["sha256"]


def test_arms_too_close_are_rejected(tmp_path):
    robots = arms()
    near = make_T(np.eye(3), [0.02, 0.0, 0.0])                          # bases 2 cm apart: the arms overlap
    cal = calibration(tmp_path, T=near)
    q = {h: np.full(5, 10.0) for h in HANDS}
    w = {h: .02 for h in HANDS}
    plan = plan_bimanual(robots, cal, q, w, goals(robots, q), .1, hands=HANDS, clearance_m=.05, limits=limits())
    assert not plan.accepted and "inter_arm_clearance" in plan.reasons
    assert plan.checks["min_arm_distance_m"] < .05


@pytest.mark.parametrize("missing, reason", [("calibration", "missing_base_calibration"), ("clearance", "missing_clearance_limit")])
def test_calibration_and_clearance_are_required(tmp_path, missing, reason):
    robots = arms()
    cal = None if missing == "calibration" else calibration(tmp_path)
    q = {h: np.full(5, 10.0) for h in HANDS}
    w = {h: .02 for h in HANDS}
    plan = plan_bimanual(robots, cal, q, w, goals(robots, q), .1, hands=HANDS,
                         clearance_m=None if missing == "clearance" else .05, limits=limits())
    assert not plan.accepted and reason in plan.reasons


def test_relative_policy_output_becomes_each_arms_absolute_target():
    robots = arms()
    q = {"left": np.full(5, 10.0), "right": np.full(5, -15.0)}
    w = {"left": .02, "right": .03}
    still = np.r_[0, 0, 0, 1, 0, 0, 0, 1, 0, .02, 0, 0, 0, 1, 0, 0, 0, 1, 0, .03]   # no motion, same openings
    goal = targets_from_relative(robots, q, w, still, HANDS)
    assert np.allclose(goal, np.r_[target(robots["left"], q["left"], .02), target(robots["right"], q["right"], .03)])


def test_one_command_with_lerobot_prefixes_and_no_stale_send(tmp_path):
    robots, cal = arms(), calibration(tmp_path)
    q = {h: np.full(5, 10.0) for h in HANDS}
    w = {h: .02 for h in HANDS}
    plan = plan_bimanual(robots, cal, q, w, goals(robots, q), .1, hands=HANDS, clearance_m=.05, limits=limits())
    assert execute_bimanual(plan)["status"] == "dry_run"              # nothing is sent without execute=True

    class Bus:
        def __init__(self): self.sent = []
        def send_action(self, x): self.sent.append(x); return x
    bus = Bus()
    out = execute_bimanual(plan, bus, execute=True)
    assert out["status"] == "executed" and len(bus.sent) == 1
    keys = set(bus.sent[0])
    assert {"left_shoulder_pan.pos", "right_shoulder_pan.pos", "left_gripper.pos", "right_gripper.pos"} <= keys
    plan.created_monotonic_s -= 10 * plan.max_age_s + 10
    assert execute_bimanual(plan, bus, execute=True)["failure_type"] == "stale_plan" and len(bus.sent) == 1


def test_two_arm_config_overrides_each_arms_calibration(tmp_path):
    import yaml
    (tmp_path / "arm.urdf").write_text(ARM5)
    (tmp_path / "so101.yaml").write_text(yaml.safe_dump({**CFG, "urdf": "arm.urdf"}))
    (tmp_path / "bi.yaml").write_text(yaml.safe_dump({"arm_config": "so101.yaml", "hands": HANDS, "arms": {
        "left": {"gripper": {"raw_open": 50.0}}, "right": {"gripper": {"raw_open": 45.0}}}}))
    robots, cfg = load_bimanual(str(tmp_path / "bi.yaml"))
    assert robots["left"].gripper.raw_open == 50.0 and robots["right"].gripper.raw_open == 45.0
    assert robots["left"].gripper.raw_closed == CFG["gripper"]["raw_closed"]


def test_polyline_distance_matches_hand_computed_cases():
    a = np.array([[0, 0, 0], [1, 0, 0]], float)
    assert np.isclose(polyline_distance(a, np.array([[0.5, 1, 0], [0.5, 2, 0]], float)), 1.0)
    assert np.isclose(polyline_distance(a, np.array([[2, 0, 0], [3, 0, 0]], float)), 1.0)       # end to end
    assert np.isclose(polyline_distance(a, np.array([[0.5, -1, 1], [0.5, 1, 1]], float)), 1.0)  # crossing above
