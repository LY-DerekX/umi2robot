"""第 3 层的基线（v0.3）。

- hold：预测未来状态等于当前状态。
- constant_velocity：用上一帧到当前帧的变化外推，位置线性、姿态按恒定角速度、开口线性并截在量程内。
  它要用 2 帧历史，所以模型也要用同样长度的历史输入（interfaces.history_frames），否则比较不公平。
- state_only：去掉图像、只用状态的模型，是训练出来的基线，不在这里实现，按冻结的训练配置另训，种子数与主模型相同。

时域越短，匀速外推越接近噪声底，所以主指标放在长时域上，短时域只作描述。
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..geometry.rotations import rot6d_to_rotmat, rotmat_to_rot6d

HISTORY = {"hold": 1, "constant_velocity": 2}


def hold(state: np.ndarray, h: int) -> np.ndarray:
    return np.asarray(state, np.float64).copy()


def constant_velocity(state: np.ndarray, h: int, width_range=(0.0, 0.103)) -> np.ndarray:
    """Extrapolate each hand's 10-d block on its own."""
    s = np.asarray(state, np.float64)
    if s.shape[-1] > 10:
        return np.concatenate([constant_velocity(s[:, k:k+10], h, width_range) for k in range(0, s.shape[-1], 10)],
                              axis=-1)
    pred = s.copy()
    if len(s) < 2:
        return pred
    p, R, w = s[:, :3], rot6d_to_rotmat(s[:, 3:9]), s[:, 9]
    pred[1:, :3] = p[1:] + h * (p[1:] - p[:-1])
    dR = np.einsum("nji,njk->nik", R[:-1], R[1:])                  # R_{t-1}^T R_t，体坐标系下的一帧旋转
    step = Rotation.from_matrix(dR).as_rotvec() * h
    pred[1:, 3:9] = rotmat_to_rot6d(R[1:] @ Rotation.from_rotvec(step).as_matrix())
    pred[1:, 9] = np.clip(w[1:] + h * (w[1:] - w[:-1]), *width_range)
    return pred                                                     # 第 0 帧没有历史，等同保持


BASELINES = {"hold": hold, "constant_velocity": constant_velocity}


def check_history(model_history: int, baselines: list[str]) -> list[str]:
    """模型和基线的历史长度要一致。返回问题列表。"""
    p = []
    if isinstance(model_history, bool) or not isinstance(model_history, int) or model_history < 1:
        return ["没有有效的冻结历史长度"]
    for b in baselines:
        need = HISTORY.get(b)
        if need is not None and need > model_history:
            p.append(f"基线 {b} 用了 {need} 帧历史，模型只用 {model_history} 帧")
    return p
