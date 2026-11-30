"""独立参照样例：手算的轴向旋转和 TCP 偏移。

写入和读回再一致也发现不了“TCP 变换方向写反”，所以这里用手算结果对照。
相机在世界系 (1, 2, 0.5)，绕世界 x 轴转 90°：相机的 y 轴指向世界 z，相机的 z 轴指向世界 -y。
TCP 在相机系下沿相机 z 轴前方 0.1 m，所以世界系下 TCP = (1, 2 - 0.1, 0.5) = (1, 1.9, 0.5)。
"""
import numpy as np

from umi2robot.geometry.frames import cam_to_tcp, invert_T, make_T
from umi2robot.geometry.rotations import quat_xyzw_to_rotmat

S = np.sqrt(0.5)


def test_quaternion_convention_rx90():
    R = quat_xyzw_to_rotmat(np.array([S, 0, 0, S]))                 # xyzw：绕 x 轴 90°
    assert np.allclose(R, [[1, 0, 0], [0, 0, -1], [0, 1, 0]])


def test_tcp_offset_hand_computed():
    T_world_cam = make_T(quat_xyzw_to_rotmat(np.array([S, 0, 0, S])), np.array([1.0, 2.0, 0.5]))
    T_cam_tcp = make_T(np.eye(3), np.array([0.0, 0.0, 0.1]))
    p = cam_to_tcp(T_world_cam, T_cam_tcp)[:3, 3]
    assert np.allclose(p, [1.0, 1.9, 0.5])
    wrong_order = (T_cam_tcp @ T_world_cam)[:3, 3]                  # 乘反了
    wrong_inverse = (T_world_cam @ invert_T(T_cam_tcp))[:3, 3]      # 方向反了
    assert not np.allclose(wrong_order, p) and not np.allclose(wrong_inverse, p)
