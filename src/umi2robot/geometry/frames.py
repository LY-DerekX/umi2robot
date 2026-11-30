"""齐次变换与 TCP 换算。

记号：T_a_b 表示把 b 系下的点换到 a 系，p_a = T_a_b @ p_b。
原始位姿参考系和 TCP 定义由来源模型指定：
    T_world_tcp = T_world_reference @ T_reference_tcp
RealOmni 发布方称参考点为 camera0 光心；其局部轴不能由此认定为光学轴，
URDF 根原点也不能直接当作真实光心。V4 近似模型显式记录原点修正和条件假设。
夹持中心随开口变化时，T_reference_tcp 是开口宽度的函数；V3 模型不推广到未知型号。
"""
from __future__ import annotations

import numpy as np


def make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(..., 3, 3), (..., 3) -> (..., 4, 4)"""
    R = np.asarray(R, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    T = np.zeros(R.shape[:-2] + (4, 4))
    T[..., :3, :3] = R
    T[..., :3, 3] = p
    T[..., 3, 3] = 1.0
    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    R, p = T[..., :3, :3], T[..., :3, 3]
    Rt = np.swapaxes(R, -1, -2)
    return make_T(Rt, -(Rt @ p[..., None])[..., 0])


def compose(*Ts: np.ndarray) -> np.ndarray:
    out = Ts[0]
    for T in Ts[1:]:
        out = out @ T
    return out


def cam_to_tcp(T_world_cam: np.ndarray, T_cam_tcp: np.ndarray) -> np.ndarray:
    """逐帧把相机光心位姿换成 TCP 位姿。T_cam_tcp 可以是单个 (4,4) 或逐帧 (N,4,4)。"""
    return np.asarray(T_world_cam) @ np.asarray(T_cam_tcp)
