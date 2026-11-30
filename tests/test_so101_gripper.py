"""SO-101 gripper: one fixed jaw, one rotating jaw. Opening and TCP follow the official CAD, not a linear map."""
import json

import numpy as np
import pytest
import yaml

from umi2robot.adapters.so101 import joints_to_streams
from umi2robot.configuration import config_path, read_json, read_yaml, resolve_path
from umi2robot.robot.bimanual import load_bimanual
from umi2robot.robot.jaw_calibration import fit_jaw_calibration, prediction_table, travel_from_lerobot_calibration
from umi2robot.robot.so101 import SO101, GripperMap, JawGripperMap, load_robot, parse_urdf
from test_so101 import ARM5, CFG

ROBOT = read_yaml(config_path("robots/so101.yaml"))
GEOMETRY = ROBOT["gripper"]["geometry"]
EVIDENCE = read_json(resolve_path("evidence/sources/so101_gripper_geometry.json"))
CAL = {"angle_closed_deg": -9.5, "angle_open_deg": 118.0, "pad_thickness_m": 0.0012}


def jaw(**kw):
    p = {"raw_closed": 0.0, "raw_open": 100.0, **CAL, **kw}
    return JawGripperMap(p["raw_closed"], p["raw_open"], p["angle_closed_deg"], p["angle_open_deg"], p["pad_thickness_m"], dict(GEOMETRY))


def jaw_config(**gripper):
    return {**{k: v for k, v in CFG.items() if k != "tcp_offset_m"}, "tcp": "pad_midpoint",
            "gripper": {"model": "jaw", "raw_closed": 0.0, "raw_open": 100.0, "geometry": dict(GEOMETRY), **CAL, **gripper}}


def test_tip_frame_sits_on_the_fixed_jaw_and_config_geometry_matches_the_pinned_urdf():
    # The official URDF calls gripper_frame_link a dummy frame. The meshes put it on the fixed jaw's pad face,
    # so "fingertip midpoint relative to gripper_frame_link" is half the opening, not one constant.
    text = (config_path("robots/so101.yaml").parent / ROBOT["urdf"]).read_text(encoding="utf-8")
    joints = parse_urdf(text)
    pivot, frame = joints[ROBOT["gripper"]["joint"]], joints["gripper_frame_joint"]
    assert pivot.parent == frame.parent and frame.child == ROBOT["tip_link"]
    offset = pivot.xyz - frame.xyz                                         # in the parent (gripper_link) axes
    assert np.isclose(offset[0], GEOMETRY["fixed_face_to_pivot_m"], atol=1e-6)
    assert np.isclose(offset[2], GEOMETRY["pivot_to_station_m"], atol=1e-6)
    axis_in_parent = pivot.origin[:3, :3] @ pivot.axis
    assert np.allclose(np.abs(axis_in_parent), [0, 1, 0], atol=1e-4)       # the jaw turns in the parent's x-z plane
    closing_in_tip = frame.origin[:3, :3].T @ np.array([1.0, 0, 0])        # fixed face -> moving jaw is the parent's +x
    assert np.allclose(closing_in_tip, GEOMETRY["closing_axis_tip"], atol=1e-4)
    assert {k: v for k, v in EVIDENCE["geometry"].items()} == GEOMETRY
    assert EVIDENCE["files_sha256"]["so101_new_calib.urdf"] == ROBOT["urdf_sha256"]


def test_opening_formula_reproduces_the_official_meshes():
    bare = jaw(pad_thickness_m=0.0)
    for row in EVIDENCE["model_vs_mesh"]["rows"]:
        model_mm = float(bare.width_at_angle(np.deg2rad(row["angle_deg"]))) * 1000
        # Up to the angle where the moving tip rises above the tip frame the faces are flat; beyond it the tip is rounded.
        assert abs(model_mm - row["mesh_opening_mm"]) < (0.1 if row["angle_deg"] <= 33 else 0.6), row
    assert np.isclose(float(bare.width_at_angle(0.0)), 0.0158, atol=1e-6)   # parallel faces: 28.1 - 12.3 mm


def test_reading_to_opening_is_not_linear_and_round_trips():
    g = jaw()
    raw = np.array([0.0, 10.0, 25.0, 50.0, 70.0])
    width = g.to_width(raw)
    assert np.all(np.diff(width) > 0) and np.allclose(g.to_raw(width), raw, atol=1e-6)
    linear = GripperMap(0.0, 100.0, g.width_closed_m, g.width_open_m).to_width(50.0)
    assert float(g.to_width(50.0)) - float(linear) > 0.02                   # the two-point line is centimetres off mid-range
    # Past the farthest point of the moving tip the opening no longer grows: readings beyond it share the maximum.
    assert np.isclose(g.to_width(95.0), g.width_open_m) and np.isclose(g.to_width(100.0), g.width_open_m)
    assert g.to_raw(g.width_open_m) < 90.0 and np.isclose(g.to_width(g.to_raw(1.0)), g.width_open_m)
    assert np.isclose(g.to_width(-5.0), g.width_closed_m) and g.width_closed_m >= 0


def test_pads_narrow_the_opening_and_closed_cannot_go_below_touching():
    bare, padded = jaw(pad_thickness_m=0.0, angle_closed_deg=0.0), jaw(pad_thickness_m=0.002, angle_closed_deg=0.0)
    assert np.isclose(bare.width_closed_m - padded.width_closed_m, 0.004, atol=1e-9)   # one pad on each jaw
    squeezed = jaw(angle_closed_deg=-20.0)                                   # calibrated end is past the touching angle
    assert squeezed.width_closed_m == pytest.approx(0.0, abs=1e-9)
    assert float(squeezed.to_raw(0.0)) > 0.0                                 # zero opening is where the pads meet


def test_uncalibrated_or_unreasonable_jaw_calibration_is_rejected():
    for bad in ({"angle_closed_deg": None}, {"pad_thickness_m": None}, {"angle_open_deg": -20.0}, {"pad_thickness_m": -0.001},
                {"raw_open": 0.0}):
        with pytest.raises(ValueError):
            jaw(**bad)
    with pytest.raises(ValueError):
        JawGripperMap(0.0, 100.0, -9.5, 118.0, 0.0, {k: v for k, v in GEOMETRY.items() if k != "moving_tip_m"})
    with pytest.raises(ValueError, match="Unknown gripper model"):
        SO101({**CFG, "gripper": {**CFG["gripper"], "model": "parallel"}}, ARM5)


def test_tcp_is_the_pad_midpoint_and_moves_with_the_opening():
    robot = SO101(jaw_config(), ARM5)
    q = np.array([10.0, 20.0, -30.0, 15.0, 5.0])
    tip = SO101({**CFG, "tcp_offset_m": [0, 0, 0]}, ARM5).fk(q)             # the tip frame itself
    axis = np.asarray(GEOMETRY["closing_axis_tip"])
    for width in (0.0, 0.03, 0.08):
        T = robot.fk(q, width_m=width)
        expect = tip[:3, 3] + tip[:3, :3] @ (axis * (CAL["pad_thickness_m"] + width / 2))
        assert np.allclose(T[:3, 3], expect, atol=1e-12) and np.allclose(T[:3, :3], tip[:3, :3])
    with pytest.raises(ValueError, match="opening"):
        robot.fk(q)                                                         # the TCP depends on the opening
    target = robot.fk(q, width_m=0.05)
    r = robot.ik(target, q + 3, width_m=0.05)
    assert r.ok and np.allclose(robot.fk(r.q, width_m=0.05)[:3, 3], target[:3, 3], atol=1e-4)
    # The same joints with another opening put the grasp centre somewhere else.
    assert np.linalg.norm(robot.fk(q, width_m=0.09)[:3, 3] - robot.fk(q, width_m=0.01)[:3, 3]) == pytest.approx(0.04)


def test_pad_midpoint_rejects_a_second_tcp_definition_or_a_linear_gripper():
    for extra in ({"tcp_offset_m": [0.01, 0, 0]}, {"tcp_transform": {"translation_m": [0, 0, 0], "rotation_xyzw": [0, 0, 0, 1]}},
                  {"tcp_width_coefficient": [0.5, 0, 0]}):
        with pytest.raises(ValueError, match="pad_midpoint"):
            SO101({**jaw_config(), **extra}, ARM5)
    with pytest.raises(ValueError, match="gripper.model: jaw"):
        SO101({**CFG, "tcp_offset_m": [0, 0, 0], "tcp": "pad_midpoint"}, ARM5)
    with pytest.raises(ValueError, match="Unknown tcp definition"):
        SO101({**jaw_config(), "tcp": "fingertip"}, ARM5)
    assert SO101({**jaw_config(), "tcp_offset_m": [0, 0, 0]}, ARM5).tcp_model["width_coefficient"] == [-0.5, 0.0, 0.0]


def test_calibration_recovers_the_arm_from_a_few_measurements():
    true = jaw()
    reading = lambda width: float(true.to_raw(width))
    tip100 = float(true.tip_distance_at_angle(true.angle_at(100.0)))
    fit = fit_jaw_calibration(GEOMETRY, objects=[(reading(0.02), 0.02), (reading(0.05), 0.05), (reading(0.09), 0.09)],
                              tips=[(100.0, tip100)])
    assert fit["redundant_measurements"] == 1 and fit["max_abs_mm"] < 0.01 and not fit["at_bound"]
    assert np.allclose([fit[k] for k in CAL], list(CAL.values()), atol=[0.02, 0.02, 2e-5])
    assert fit["saturates_above_reading"] == pytest.approx(85.5, abs=0.5)
    # Jaw travel from the LeRobot calibration and a measured pad leave one unknown: one gripped object is enough.
    one = fit_jaw_calibration(GEOMETRY, objects=[(reading(0.03), 0.03)], pad_m=CAL["pad_thickness_m"], travel_deg=127.5)
    assert np.allclose([one["angle_closed_deg"], one["angle_open_deg"]], [-9.5, 118.0], atol=0.02)
    # A wrong number among redundant measurements shows up as a residual instead of passing silently.
    off = fit_jaw_calibration(GEOMETRY, objects=[(reading(0.02), 0.02), (reading(0.05), 0.056), (reading(0.09), 0.09)],
                              tips=[(100.0, tip100)])
    assert off["max_abs_mm"] > 0.5
    rows = prediction_table(fit["gripper"])
    assert [r["reading"] for r in rows] == [0, 10, 25, 50, 75, 100] and rows[-1]["tip_distance_mm"] == pytest.approx(tip100 * 1000, abs=0.05)


def test_calibration_needs_as_many_measurements_as_unknowns(tmp_path):
    with pytest.raises(ValueError, match="3 unknowns"):
        fit_jaw_calibration(GEOMETRY, objects=[(12.0, 0.02)], touch=1.0)
    with pytest.raises(ValueError):
        fit_jaw_calibration(GEOMETRY, objects=[(12.0, -0.02)], pad_m=0.001, travel_deg=120.0)
    path = tmp_path / "left.json"
    path.write_text(json.dumps({"gripper": {"id": 6, "drive_mode": 0, "homing_offset": 0, "range_min": 2030, "range_max": 3480}}))
    assert travel_from_lerobot_calibration(path) == pytest.approx(1450 / 4096 * 360)
    with pytest.raises(ValueError):
        travel_from_lerobot_calibration(path, motor="wrist_roll")


def test_shipped_single_arm_calibration_follows_its_lerobot_file():
    # determ_follower_arm was calibrated before any pads were fitted and runs without them: reading 0 is the bare jaws
    # meeting, and the travel to reading 100 is the calibrated tick range.
    path = config_path("robots/calibration/determ_follower_arm.json")
    travel = travel_from_lerobot_calibration(path)
    assert travel == pytest.approx(1474 / 4096 * 360)
    fit = fit_jaw_calibration(GEOMETRY, touch=0.0, pad_m=0.0, travel_deg=travel)
    g = ROBOT["gripper"]
    assert [g["angle_closed_deg"], g["angle_open_deg"], g["pad_thickness_m"]] == [fit["angle_closed_deg"], fit["angle_open_deg"], 0.0]
    robot = load_robot(str(config_path("robots/so101.yaml")))
    assert robot.gripper.width_closed_m == pytest.approx(0.0, abs=1e-6) and robot.gripper.width_open_m == pytest.approx(0.1101, abs=2e-4)
    assert float(robot.gripper.to_width(50.0)) == pytest.approx(0.0858, abs=2e-4)
    assert robot.tcp_model["translation_m"] == [0.0, 0.0, 0.0] and robot.tcp_model["width_coefficient"] == [-0.5, 0.0, 0.0]


def test_two_arm_config_shares_the_calibration_until_an_arm_has_its_own(tmp_path):
    # Both arms are the same hardware and only one LeRobot calibration file exists: they share its gripper calibration.
    robots, bi = load_bimanual(str(config_path("robots/bi_so101.yaml")))
    single = load_robot(str(config_path("robots/so101.yaml")))
    for hand in ("left", "right"):
        g = robots[hand].gripper
        assert (g.angle_closed_deg, g.angle_open_deg, g.pad_thickness_m) == (-11.411, 118.14, 0.0)
        assert np.isclose(g.to_width(40.0), single.gripper.to_width(40.0)) and robots[hand].tcp_model == single.tcp_model
        assert robots[hand].chain.joints[-1].child == "gripper_frame_link"
    assert all("tcp_offset_m" not in (arm or {}) for arm in bi["arms"].values())
    # An arm with its own calibration overrides the shared one; an arm left unmeasured is refused, never guessed.
    arm = {**ROBOT, "urdf": str((config_path("robots/so101.yaml").parent / ROBOT["urdf"]).resolve())}
    (tmp_path / "so101.yaml").write_text(yaml.safe_dump(arm, allow_unicode=True))
    bi["arms"] = {"left": {"gripper": dict(CAL)}, "right": {"gripper": {**CAL, "pad_thickness_m": 0.002}}}
    (tmp_path / "bi.yaml").write_text(yaml.safe_dump(bi, allow_unicode=True))
    robots, _ = load_bimanual(str(tmp_path / "bi.yaml"))
    assert robots["left"].gripper.width_open_m > robots["right"].gripper.width_open_m        # thicker pads, smaller opening
    left, right = (robots[h].tcp_model["translation_m"] for h in ("left", "right"))
    assert left == [-0.0012, 0.0, 0.0] and right == [-0.002, 0.0, 0.0]      # towards the moving jaw, one pad out
    bi["arms"]["right"] = {"gripper": {"angle_open_deg": None}}
    (tmp_path / "bi.yaml").write_text(yaml.safe_dump(bi, allow_unicode=True))
    with pytest.raises(ValueError, match="calibrate_so101_gripper"):
        load_bimanual(str(tmp_path / "bi.yaml"))


def test_so101_recordings_get_openings_and_poses_from_the_jaw_model():
    robot = SO101(jaw_config(), ARM5)
    q = np.array([[10, 20, -30, 15, 5], [12, 21, -29, 14, 6], [14, 22, -28, 13, 7]], float)
    raw = np.array([5.0, 30.0, 60.0])
    t = np.array([0, 33_333_333, 66_666_666], dtype=np.int64)
    streams = joints_to_streams(t, q, raw, robot, "so101:host")
    assert np.allclose(streams["width.right"].value, robot.gripper.to_width(raw))
    for k in range(3):
        assert np.allclose(streams["pose.right"].pos[k], robot.fk(q[k], width_m=float(streams["width.right"].value[k]))[:3, 3])
