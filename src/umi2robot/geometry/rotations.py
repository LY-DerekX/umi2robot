"""旋转表示的互转与插值。

约定：
- 四元数顺序为 xyzw（与简智 eef_pose 一致）。
- 6D 表示取旋转矩阵的前两列，按列展开为 [r00, r10, r20, r01, r11, r21]，与交付层的 names 一致。
- 6D 还原用 Gram-Schmidt 正交化。
所有函数都支持批量输入（最后的维度是表示本身）。
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROT6D_NAMES = ("r00", "r10", "r20", "r01", "r11", "r21")


def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    """(..., 4) xyzw -> (..., 3, 3)。四元数会先归一化。"""
    q = np.asarray(q, dtype=np.float64)
    flat = q.reshape(-1, 4)
    R = Rotation.from_quat(flat).as_matrix()       # scipy 默认就是 xyzw（scalar-last）
    return R.reshape(q.shape[:-1] + (3, 3))


def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 4) xyzw，w 取非负。"""
    R = np.asarray(R, dtype=np.float64)
    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat()
    q[q[:, 3] < 0] *= -1
    return q.reshape(R.shape[:-2] + (4,))


def rotmat_to_rot6d(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 6)：前两列按列展开。"""
    R = np.asarray(R, dtype=np.float64)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def rot6d_to_rotmat(x: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 3, 3)，Gram-Schmidt 正交化，输入可以带噪声。"""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1:] != (6,) or not np.all(np.isfinite(x)):
        raise ValueError("6D rotations require six finite values")
    a1, a2 = x[..., 0:3], x[..., 3:6]
    n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    if np.any(n1 <= 1e-8):
        raise ValueError("Degenerate 6D rotation: first vector is zero")
    b1 = a1 / n1
    a2p = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    n2 = np.linalg.norm(a2p, axis=-1, keepdims=True)
    if np.any(n2 <= 1e-8 * np.maximum(1, np.linalg.norm(a2, axis=-1, keepdims=True))):
        raise ValueError("Degenerate 6D rotation: vectors are collinear")
    b2 = a2p / n2
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def orthonormality_error(R: np.ndarray) -> np.ndarray:
    """||R^T R - I||_F，逐个返回。用于质检。"""
    R = np.asarray(R, dtype=np.float64)
    eye = np.eye(3)
    return np.linalg.norm(np.swapaxes(R, -1, -2) @ R - eye, axis=(-2, -1))


def proper_rotation_mask(R: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    """逐个判断是否为合法旋转：数值有限、正交误差不超过 tol、行列式接近 +1（排除镜像）。

    NaN 与阈值比较总是 False，所以先单独查有限值，不能只靠正交误差判断。
    """
    R = np.asarray(R, dtype=np.float64)
    flat = R.reshape(-1, 3, 3)
    finite = np.all(np.isfinite(flat), axis=(-2, -1))
    ok = np.zeros(len(flat), dtype=bool)
    if finite.any():
        Rf = flat[finite]
        ortho = np.linalg.norm(np.swapaxes(Rf, -1, -2) @ Rf - np.eye(3), axis=(-2, -1)) <= tol
        det = np.abs(np.linalg.det(Rf) - 1.0) <= tol
        ok[finite] = ortho & det
    return ok.reshape(R.shape[:-2])


def rotation_angle_between(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """两组旋转之间的夹角（弧度）。用旋转向量的模计算，小角度时比 arccos 精确。"""
    Rrel = np.swapaxes(np.asarray(Ra, dtype=np.float64), -1, -2) @ np.asarray(Rb, dtype=np.float64)
    ang = Rotation.from_matrix(Rrel.reshape(-1, 3, 3)).magnitude()
    return ang.reshape(Rrel.shape[:-2]) if Rrel.ndim > 2 else float(ang[0])


def slerp_rotmats(t_src: np.ndarray, R_src: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """按时间对旋转做 SLERP。t_src 必须严格递增，t_query 必须落在 [t_src[0], t_src[-1]] 内。

    是否跨越无效区间由调用方（convert.resample）负责，这里只做插值。
    """
    t_src = np.asarray(t_src, dtype=np.float64)
    t_query = np.asarray(t_query, dtype=np.float64)
    if np.any(np.diff(t_src) <= 0):
        raise ValueError("t_src 必须严格递增")
    if t_query.min() < t_src[0] or t_query.max() > t_src[-1]:
        raise ValueError("t_query 超出 t_src 范围，不外推")
    return Slerp(t_src, Rotation.from_matrix(R_src))(t_query).as_matrix()
