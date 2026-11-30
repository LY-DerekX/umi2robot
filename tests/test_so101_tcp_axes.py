"""SO-101 TCP axes mean the same as the dataset's: x along the fingers, y right pad -> left pad, z the camera's side."""
import hashlib
import json

import numpy as np
import pytest

from umi2robot.configuration import config_path, read_json, read_yaml, resolve_path
from umi2robot.geometry.rotations import quat_xyzw_to_rotmat
from umi2robot.robot.bimanual import load_bimanual
from umi2robot.robot.so101 import SO101, load_robot, parse_urdf

ROBOT = read_yaml(config_path("robots/so101.yaml"))
EVIDENCE = read_json(resolve_path("evidence/sources/so101_tcp_axes.json"))
URDF = (config_path("robots/so101.yaml").parent / ROBOT["urdf"]).read_text(encoding="utf-8")
R_TIP_TCP = quat_xyzw_to_rotmat(np.asarray(ROBOT["tcp_rotation_xyzw"], float))


def test_configured_rotation_is_the_recorded_derivation_from_the_pinned_inputs():
    assert ROBOT["tcp_rotation_xyzw"] == EVIDENCE["so101"]["tcp_rotation_xyzw"] == [-0.5, -0.5, -0.5, 0.5]
    assert np.allclose(R_TIP_TCP, EVIDENCE["so101"]["R_tip_tcp"]) and np.allclose(R_TIP_TCP, [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    assert EVIDENCE["files_sha256"]["so101_new_calib.urdf"] == ROBOT["urdf_sha256"]
    # The alignment is against one dataset TCP model: a changed model means the axes have to be derived again.
    model = config_path("tcp/realomni_v4_device_candidate.json")
    assert EVIDENCE["dataset"]["tcp_model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()


def test_axes_follow_the_gripper_itself_fingers_then_closing_direction():
    joints = parse_urdf(URDF)
    frame, pivot = joints["gripper_frame_joint"], joints[ROBOT["gripper"]["joint"]]
    R_parent_tip = frame.origin[:3, :3]
    closing = np.asarray(ROBOT["gripper"]["geometry"]["closing_axis_tip"])          # fixed pad face -> moving jaw
    pivot_axis = R_parent_tip.T @ pivot.origin[:3, :3] @ pivot.axis
    ahead = R_parent_tip.T @ (frame.xyz - pivot.xyz)                               # the tip frame is ahead of the pivot
    ahead = ahead - closing * (ahead @ closing) - pivot_axis * (ahead @ pivot_axis)
    x, y, z = R_TIP_TCP.T                                                          # TCP axes in tip-frame coordinates
    assert np.allclose(x, ahead / np.linalg.norm(ahead), atol=1e-3)                # x: along the fingers to the tips
    assert np.allclose(y, -closing)                                                # y: moving jaw -> fixed jaw, so fixed = left pad
    assert np.allclose(z, np.cross(x, y)) and abs(abs(z @ pivot_axis) - 1) < 1e-4  # z: along the jaw pivot axis
    assert EVIDENCE["so101"]["jaw_roles"] == {"left_pad": "fixed jaw", "right_pad": "moving jaw"}


def test_camera_is_behind_and_above_the_tcp_on_both_devices():
    # Dataset: the recorded pose origin is the camera centre, so the camera's place in TCP axes follows from the TCP model.
    table = read_json(config_path("tcp/realomni_v4_device_candidate.json"))["table"]
    for row in (table[0], table[len(table) // 2], table[-1]):
        T = np.asarray(row["T_reference_tcp"], float)
        camera = T[:3, :3].T @ (-T[:3, 3])
        assert camera[0] < -0.05 and camera[2] > 0.05 and abs(camera[1]) < 0.005
    official = EVIDENCE["so101"]["official_camera_mount"]
    for centre in official["plate_centre_in_tcp_axes_mm"].values():
        assert centre[0] < -50 and centre[2] > 50                                  # same side: behind (-x), above (+z)
    assert official["looks_along_in_tcp_axes"][0] > 0.9 and official["looks_along_in_tcp_axes"][2] < 0
    assert EVIDENCE["dataset"]["camera_optical_axes_in_tcp_axes"]["forward"][0] > 0.9
    assert EVIDENCE["dataset"]["camera_optical_axes_in_tcp_axes"]["image_right"] == [0.0, -1.0, 0.0]   # image right = right pad


def test_upright_working_pose_holds_the_gripper_the_way_the_dataset_does():
    robot = load_robot(str(config_path("robots/so101.yaml")))
    roll = EVIDENCE["wrist_roll"]
    zero = ROBOT["joint_zero_offsets"]["wrist_roll"]                              # URDF angle = reading + zero
    assert roll["upright_at_deg"] - zero == pytest.approx(0.0, abs=0.05)           # upright is this arm's reading 0
    q = [0.0, -60.0, 50.0, 40.0, roll["upright_at_deg"] - zero]
    T = robot.fk(q, width_m=0.05)
    x, y, z = T[:3, :3].T                                                          # TCP axes in the base frame, z up
    assert x[0] > 0.8 and x[2] == pytest.approx(-0.5, abs=0.02)                    # reaching forwards, 30 degrees down
    assert abs(y[2]) < 0.01 and y[1] > 0.99                                        # closing axis level, pointing left
    assert z[2] > 0.86                                                             # camera side up
    # The fixed jaw is the left pad: the tip frame, on the fixed pad face, is half an opening to the TCP's left.
    tip = SO101({**{k: v for k, v in ROBOT.items() if k not in ("tcp", "tcp_rotation_xyzw")}, "tcp_offset_m": [0, 0, 0]}, URDF).fk(q)
    assert np.allclose(tip[:3, 3] - T[:3, 3], y * 0.025, atol=1e-9)
    # Rolling the camera side over towards the left runs into the wrist roll limit at the recorded angle.
    low = robot.fk([0.0, -60.0, 50.0, 40.0, roll["limits_deg"][0] - zero], width_m=0.05)
    reached = np.degrees(np.arctan2(np.cross(z, low[:3, 2]) @ x, z @ low[:3, 2]))
    assert reached == pytest.approx(roll["reachable_roll_from_upright_deg"][1], abs=0.3)
    hands = roll["dataset"]["hands"]
    assert all(h["outside_reachable_roll_percent"] < 1.0 for h in hands.values())  # under 1% of frames ask for more


def test_both_arms_share_the_axes_and_the_other_camera_side_is_the_documented_flip():
    robots, _ = load_bimanual(str(config_path("robots/bi_so101.yaml")))
    q = [10.0, -40.0, 30.0, 20.0, -60.0]
    assert np.allclose(robots["left"].fk(q, width_m=0.03), robots["right"].fk(q, width_m=0.03))
    flipped = quat_xyzw_to_rotmat(np.array([0.5, -0.5, 0.5, 0.5]))
    assert np.allclose(flipped[:, 0], R_TIP_TCP[:, 0]) and np.allclose(flipped[:, 1:], -R_TIP_TCP[:, 1:])
    other = SO101({**ROBOT, "tcp_rotation_xyzw": [0.5, -0.5, 0.5, 0.5]}, URDF).fk(q, width_m=0.03)
    same = robots["left"].fk(q, width_m=0.03)
    assert np.allclose(other[:3, 3], same[:3, 3]) and np.allclose(other[:3, 2], -same[:3, 2])   # same point, z turned over
