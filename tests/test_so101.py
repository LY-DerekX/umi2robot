import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from umi2robot.adapters.so101 import joints_to_streams
from umi2robot.robot.so101 import SO101, Chain, GripperMap, parse_urdf, rpy_to_rotmat
from umi2robot.schema.normalized import META_REQUIRED, NormalizedRecording

PLANAR = """<robot name="planar">
  <link name="base"/><link name="l1"/><link name="l2"/>
  <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-3.2" upper="3.2"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/>
    <origin xyz="0.3 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-3.2" upper="3.2"/></joint>
</robot>"""

# 结构类似 SO-101：肩转（z）、肩抬、肘、腕屈（y）、腕转（x），末端再接一个固定关节
ARM5 = """<robot name="arm5">
  <link name="base"/><link name="a"/><link name="b"/><link name="c"/><link name="d"/><link name="e"/><link name="gripper"/>
  <joint name="shoulder_pan" type="revolute"><parent link="base"/><child link="a"/>
    <origin xyz="0 0 0.05"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
  <joint name="shoulder_lift" type="revolute"><parent link="a"/><child link="b"/>
    <origin xyz="0 0 0.05"/><axis xyz="0 1 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="elbow_flex" type="revolute"><parent link="b"/><child link="c"/>
    <origin xyz="0.11 0 0"/><axis xyz="0 1 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="wrist_flex" type="revolute"><parent link="c"/><child link="d"/>
    <origin xyz="0.13 0 0"/><axis xyz="0 1 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="wrist_roll" type="revolute"><parent link="d"/><child link="e"/>
    <origin xyz="0.05 0 0"/><axis xyz="1 0 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="tip" type="fixed"><parent link="e"/><child link="gripper"/><origin xyz="0.02 0 0" rpy="0 0 0"/></joint>
</robot>"""

CFG = {"base_link": "base", "tip_link": "gripper", "tcp_offset_m": [0.03, 0, 0],
       "arm_joints": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"], "joint_units": "degrees",
       "gripper": {"raw_closed": 2.0, "raw_open": 40.0, "width_closed_m": 0.0, "width_open_m": 0.08},
       "ik": {"rot_weight": 0.3, "max_iters": 300, "tol_pos": 1e-4, "tol_rot": 1e-3}}


def test_planar_fk_hand_computed():
    ch = Chain.from_urdf(PLANAR, "base", "l2", tcp_offset=(0.2, 0, 0))     # 两段长 0.3、0.2
    assert np.allclose(ch.fk([0, 0])[:3, 3], [0.5, 0, 0])
    assert np.allclose(ch.fk([np.pi / 2, 0])[:3, 3], [0, 0.5, 0])
    assert np.allclose(ch.fk([np.pi / 2, -np.pi / 2])[:3, 3], [0.2, 0.3, 0])  # 第一段指向 +y，第二段转回 +x


def test_urdf_rpy_is_fixed_axis_roll_pitch_yaw():
    R = rpy_to_rotmat([0.1, 0.2, 0.3])
    expect = (Rotation.from_euler("z", 0.3) * Rotation.from_euler("y", 0.2) * Rotation.from_euler("x", 0.1)).as_matrix()
    assert np.allclose(R, expect)
    assert parse_urdf(ARM5)["tip"].type == "fixed"


def test_ik_round_trip_on_reachable_pose():
    ch = Chain.from_urdf(ARM5, "base", "gripper", (0.03, 0, 0))
    rng = np.random.default_rng(0)
    for _ in range(5):
        q_true = rng.uniform(-1.0, 1.0, 5)
        T = ch.fk(q_true)
        r = ch.ik(T, q_true + rng.normal(0, 0.2, 5), rot_weight=0.3, max_iters=300, tol_pos=1e-4, tol_rot=1e-3)
        assert r.ok and r.pos_err_m < 1e-4 and r.rot_err_rad < 1e-3


def test_ik_reports_residual_for_unreachable_orientation():
    ch = Chain.from_urdf(ARM5, "base", "gripper", (0.03, 0, 0))
    T = ch.fk(np.zeros(5))
    T[:3, :3] = T[:3, :3] @ Rotation.from_euler("z", 60, degrees=True).as_matrix()   # 5 自由度做不到的偏航
    r = ch.ik(T, np.zeros(5), rot_weight=0.3, tol_pos=1e-3, tol_rot=1e-3)
    assert not r.ok and r.rot_err_rad > 0.1


def test_chain_must_reach_base_and_match_config():
    with pytest.raises(ValueError):
        Chain.from_urdf(ARM5, "nowhere", "gripper")
    bad = {**CFG, "arm_joints": ["shoulder_pan", "elbow_flex"]}
    with pytest.raises(ValueError):
        SO101(bad, ARM5)


def test_gripper_map_linear_clipped_and_validated():
    g = GripperMap(2.0, 40.0, 0.0, 0.08)
    assert np.allclose(g.to_width([2.0, 21.0, 40.0, 60.0]), [0.0, 0.04, 0.08, 0.08])
    assert np.allclose(g.to_raw(g.to_width([10.0, 30.0])), [10.0, 30.0])
    with pytest.raises(ValueError):
        GripperMap(None, 40.0, 0.0, 0.08)                              # 没标定
    with pytest.raises(ValueError):
        GripperMap(2.0, 2.0, 0.0, 0.08)


def test_degrees_and_streams_feed_a_valid_normalized_recording():
    robot = SO101(CFG, ARM5)
    q_deg = np.array([[10, 20, -30, 15, 5], [12, 21, -29, 14, 6], [14, 22, -28, 13, 7]], float)
    T = robot.fk(q_deg[0])
    r = robot.ik(T, q_deg[0] + 3)
    assert r.ok and np.allclose(robot.fk(r.q)[:3, 3], T[:3, 3], atol=1e-4)
    t = np.array([0, 33_333_333, 66_666_666], dtype=np.int64)
    streams = joints_to_streams(t, q_deg, np.array([2.0, 21.0, 40.0]), robot, "so101:host",
                                target_q=q_deg + 1, target_gripper_raw=np.array([5.0, 6.0, 7.0]))
    assert np.allclose(streams["width.right"].value, [0.0, 0.04, 0.08])
    assert streams["pose.right"].frame == "so101_base" and "target_pose.right" in streams
    meta = {**{k: "x" for k in META_REQUIRED}, "session_method": "chunk"}
    rec = NormalizedRecording("ep0", streams, {"so101:host": {"description": "采集电脑时钟"}}, meta=meta)
    assert rec.validate() == []


def test_joint_zero_offsets_shift_readings_into_urdf_angles_and_back():
    # LeRobot's zero for a joint is set by that arm's calibration; for wrist roll it is wherever the gripper was held.
    plain = SO101(CFG, ARM5)
    shifted = SO101({**CFG, "joint_zero_offsets": {"wrist_roll": -87.2, "elbow_flex": 3.0}}, ARM5)
    q = np.array([10.0, 20.0, -30.0, 15.0, 5.0])
    moved = q + [0, 0, 3.0, 0, -87.2]
    assert np.allclose(shifted.fk(q), plain.fk(moved))                    # URDF angle = reading + offset
    assert np.allclose(shifted._readings(shifted._rad(q)), q)
    target = shifted.fk(q)
    r = shifted.ik(target, q + 2)
    assert r.ok and np.allclose(shifted.fk(r.q)[:3, 3], target[:3, 3], atol=1e-4) and abs(r.q[4] - q[4]) < 10   # answers in readings
    with pytest.raises(ValueError, match="unknown joints"):
        SO101({**CFG, "joint_zero_offsets": {"gripper": 1.0}}, ARM5)
    with pytest.raises(ValueError, match="finite"):
        SO101({**CFG, "joint_zero_offsets": {"wrist_roll": float("nan")}}, ARM5)
