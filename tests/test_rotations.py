import numpy as np

from umi2robot.geometry.rotations import (orthonormality_error, quat_xyzw_to_rotmat, rot6d_to_rotmat,
                                            rotation_angle_between, rotmat_to_quat_xyzw, rotmat_to_rot6d, slerp_rotmats)

rng = np.random.default_rng(0)


def random_quats(n):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def test_quat_6d_roundtrip():
    R = quat_xyzw_to_rotmat(random_quats(1000))
    R2 = rot6d_to_rotmat(rotmat_to_rot6d(R))
    assert np.abs(R - R2).max() < 1e-12
    assert orthonormality_error(R2).max() < 1e-12


def test_quat_roundtrip_sign():
    q = random_quats(200)
    q2 = rotmat_to_quat_xyzw(quat_xyzw_to_rotmat(q))
    assert np.allclose(np.abs(np.sum(q * q2, axis=1)), 1.0, atol=1e-12)
    assert np.all(q2[:, 3] >= 0)


def test_6d_names_order():
    R = quat_xyzw_to_rotmat(random_quats(1))[0]
    x = rotmat_to_rot6d(R)
    assert np.allclose(x, [R[0, 0], R[1, 0], R[2, 0], R[0, 1], R[1, 1], R[2, 1]])


def test_gram_schmidt_noisy_input_is_orthonormal():
    x = rotmat_to_rot6d(quat_xyzw_to_rotmat(random_quats(500))) + rng.normal(scale=0.05, size=(500, 6))
    assert orthonormality_error(rot6d_to_rotmat(x)).max() < 1e-12


def test_slerp_endpoints_and_midpoint():
    R = quat_xyzw_to_rotmat(random_quats(2))
    t = np.array([0.0, 1.0])
    out = slerp_rotmats(t, R, np.array([0.0, 0.5, 1.0]))
    assert rotation_angle_between(out[0], R[0]) < 1e-9 and rotation_angle_between(out[2], R[1]) < 1e-9
    a = rotation_angle_between(R[0], R[1])
    assert abs(rotation_angle_between(out[0], out[1]) - a / 2) < 1e-9


def test_proper_rotation_mask_rejects_nan_and_reflection():
    from umi2robot.geometry.rotations import proper_rotation_mask
    R = quat_xyzw_to_rotmat(random_quats(4))
    R[1, 0, 0] = np.nan                       # 评审反例：NaN
    R[2] = R[2] @ np.diag([1, 1, -1])         # 评审反例：镜像，正交但行列式为 -1
    R[3] = R[3] * 1.01                        # 不正交
    assert proper_rotation_mask(R).tolist() == [True, False, False, False]
