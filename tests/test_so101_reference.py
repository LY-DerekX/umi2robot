"""What the user's earlier single-arm recordings (DerekLX/lerobot_tableclean) established. They are reference material
for the arm and for LeRobot's layout; they are not converted. The project's data structure is two-handed."""
import hashlib
import inspect
import re

import numpy as np
import pytest

from umi2robot.configuration import config_path, read_json, read_yaml, resolve_path
from umi2robot.robot.bimanual import load_bimanual
from umi2robot.robot.so101 import load_robot

PROBE = read_json(resolve_path("evidence/sources/so101_tableclean_probe.json"))
REVIEW = read_json(resolve_path("evidence/reviews/so101_tableclean_wrist_roll.json"))


def test_reference_recordings_fix_the_units_and_the_calibration_in_use():
    robot = load_robot(str(config_path("robots/so101.yaml")))
    assert robot.deg and PROBE["units"]["arm_joints"] == "degrees"            # every arm joint steps by 360/4095 degrees
    for joint in robot.chain.names:
        assert abs(PROBE["units"]["per_column"][joint]["state_step"] - 360 / 4095) < 1e-3
    # The gripper's 0-100 step gives its tick range: the recordings were made with the calibration the model uses.
    calibration = config_path("robots/calibration/determ_follower_arm.json")
    assert PROBE["units"]["recorded_with_this_calibration"] and PROBE["units"]["gripper_ticks_in_calibration"] == 1474
    assert PROBE["calibration"]["sha256"] == hashlib.sha256(calibration.read_bytes()).hexdigest()


def test_wrist_roll_zero_follows_the_reviewed_recordings_not_the_urdf():
    robot = read_yaml(config_path("robots/so101.yaml"))
    assert robot["joint_zero_offsets"] == REVIEW["decision"]["joint_zero_offsets"] == {"wrist_roll": -87.2}
    for frame in REVIEW["frames"]:
        assert hashlib.sha256(resolve_path(frame["image"]).read_bytes()).hexdigest() == frame["image_sha256"]
    # With the correction the recorded gripper is held the way the UMI data holds it: camera side up, within a few degrees.
    assert PROBE["pose_statistics"]["joint_zero_offsets"] == {"wrist_roll": -87.2}
    low, mid, high = PROBE["pose_statistics"]["roll_of_camera_side_from_upright_deg_p5_p50_p95"]
    assert -15 < low and abs(mid) < 5 and high < 20
    assert abs(REVIEW["numbers"]["without_offset_roll_of_camera_side_from_upright_deg_p50"] + 87) <= 3
    # The base stood on the table, so a fingertip under it means the pitch joints' zeros are off; recorded as open.
    height = PROBE["fingertip_height"]
    assert height["base_on_table"] and height["min_mm"] < -30 and "zeros" in REVIEW["not_settled"]
    assert height["zero_corrections_that_clear_the_table"]["single_joint_deg"]["shoulder_lift"] == -8.0


def test_so101_source_template_is_the_two_arm_layout_lerobot_records():
    source = read_yaml(config_path("sources/so101.yaml"))
    assert source["name"] == "so101" and source["bimanual_config"] == "configs/robots/bi_so101.yaml"
    assert "arm_indices" not in source and "robot_config" not in source      # no single-arm keys left in the template
    arms = source["arms"]
    assert list(arms) == ["left", "right"] == read_yaml(config_path("robots/bi_so101.yaml"))["hands"]
    assert arms["left"] == {"arm_indices": [0, 1, 2, 3, 4], "gripper_index": 5, "image_key": "observation.images.left_wrist"}
    assert arms["right"] == {"arm_indices": [6, 7, 8, 9, 10], "gripper_index": 11, "image_key": "observation.images.right_wrist"}
    # The indices assume LeRobot's own order: six motors per arm in id order, left arm first, cameras prefixed per arm.
    follower = pytest.importorskip("lerobot.robots.so_follower.so_follower")
    bi = pytest.importorskip("lerobot.robots.bi_so_follower.bi_so_follower")
    motors = re.findall(r'"(\w+)": Motor\((\d)', inspect.getsource(follower.SOFollower.__init__))
    assert motors == [("shoulder_pan", "1"), ("shoulder_lift", "2"), ("elbow_flex", "3"), ("wrist_flex", "4"), ("wrist_roll", "5"), ("gripper", "6")]
    prefixes = inspect.getsource(bi.BiSOFollower._motors_ft.fget)
    assert 0 < prefixes.index('f"left_{k}"') < prefixes.index('f"right_{k}"')
    cameras = inspect.getsource(bi.BiSOFollower._cameras_ft.fget)
    assert 'f"left_{k}"' in cameras and 'f"right_{k}"' in cameras           # a per-arm camera named wrist -> left_wrist / right_wrist
    convert = read_yaml(config_path("convert/so101.yaml"))
    assert convert["lerobot"]["robot_type"] == "bi_so101" and convert["view"]["action"] == "command_target"
    assert source["action_semantics"] == "joint_position_target"


def test_raw_rgb_qc_differs_from_the_strict_template_only_where_stated():
    strict, raw = read_yaml(config_path("qc/so101.yaml")), read_yaml(config_path("qc/so101_raw_rgb.yaml"))
    assert raw["purpose"] != strict["purpose"] and raw["version"] != strict["version"]
    assert set(strict["stages"]["L0"]["required"]) - set(raw["stages"]["L0"]["required"]) == {"l0_calibration"}
    assert "l0_calibration" in raw["stages"]["L0"]["diagnostic"] and raw["stages"]["L0"]["critical"] == strict["stages"]["L0"]["critical"]
    assert raw["thresholds"]["L0"]["units"]["gripper_range_m"] == [0.0, 0.1102]
    strict["thresholds"]["L0"]["units"]["gripper_range_m"] = raw["thresholds"]["L0"]["units"]["gripper_range_m"]
    for key in ("version", "purpose"):
        strict[key] = raw[key]
    strict["stages"]["L0"] = raw["stages"]["L0"]
    assert strict == raw


def test_registered_wrist_camera_pose_is_the_official_mounts_and_sits_behind_and_above():
    _, bi = load_bimanual(str(config_path("robots/bi_so101.yaml")))
    T = np.array(bi["camera"]["T_tcp_camera"]["right"], float)
    assert bi["camera"]["T_tcp_camera"]["left"] == bi["camera"]["T_tcp_camera"]["right"]
    R, t = T[:3, :3], T[:3, 3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-3) and np.isclose(np.linalg.det(R), 1.0, atol=1e-3) and np.allclose(T[3], [0, 0, 0, 1])
    assert t[0] < -0.05 and t[2] > 0.05                                    # behind and above the TCP, like the dataset's camera
    assert np.allclose(R[:, 0], [0, -1, 0]) and R[0, 2] > 0.9 and R[2, 2] < 0   # image right = right pad; looking forwards and down
    mount = read_json(resolve_path("evidence/sources/so101_tcp_axes.json"))["so101"]["official_camera_mount"]
    assert np.allclose(t * 1000, mount["plate_centre_in_tcp_axes_mm"]["closed"], atol=0.02)
    assert np.allclose(R[:, 2], mount["looks_along_in_tcp_axes"], atol=1e-3)
