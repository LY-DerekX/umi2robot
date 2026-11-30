"""训练视图：在写库之前确定生成 state/action，以及训练和评估时用的相对位姿处理器（v0.3）。

库里存的（round1-abs-v1）：
- state = [TCP 位置 xyz（米）, 6D 旋转（旋转矩阵前两列）, 开口（米）]，在数据源自己的坐标系下。
  RealOmni 是每份录制自己的 VIO 世界系，SO-101 是基座系。
- action = d 帧之后的 state（默认 d = 1，即下一帧实测值）。段尾最后 d 帧没有目标，直接去掉，不补齐。
- 偏移 d、执行延迟、夹爪映射都写进 AlignedSegment.versions["view"]。

相对位姿处理器（rel-tcp-v1，v0.3 从第二轮提前）：
- 绝对位姿在 RealOmni 的世界系和 SO-101 的基座系之间没有对应关系，预训练学到的位置信息接不到真机上。
- 把 h 帧之后的位姿换到当前 TCP 坐标系下：dp = R_t^T (p_{t+h} - p_t)，dR = R_t^T R_{t+h}，开口保持绝对值。
  对整条轨迹做任意刚体变换，结果不变，所以两种数据源可以共用。
- 执行时用 apply_relative 换回基座系的目标位姿，再交给 IK。
- 第 3、4 层用同一个处理器，第 3 层的结论才能接到第 4 层。模型的状态输入用哪些量在阶段 0 冻结。

SO-101 真机数据：action 是主臂指令经 FK 得到的目标，与公开数据的“下一帧实测值”语义不同，作为独立来源保留，
不能因为同为 10 维就当成同一种动作。
"""
from __future__ import annotations

import numpy as np

from ..geometry.rotations import rot6d_to_rotmat, rotmat_to_rot6d

VIEW_VERSION = "round1-abs-v1"
REL_VIEW_VERSION = "rel-tcp-v1"


def make_state(pos: np.ndarray, R: np.ndarray, width: np.ndarray) -> np.ndarray:
    pos = np.asarray(pos, np.float64)
    return np.concatenate([pos, rotmat_to_rot6d(R), np.asarray(width, np.float64)[:, None]], axis=1)


def make_state_action(pos: np.ndarray, R: np.ndarray, width: np.ndarray, offset_frames: int = 1):
    """返回 (state, action, keep)：state 与 action 都比输入短 offset_frames 帧，keep 是保留帧在输入中的下标。"""
    if offset_frames < 1:
        raise ValueError("offset_frames 至少为 1")
    s = make_state(pos, R, width)
    if len(s) <= offset_frames:
        return s[:0], s[:0], np.arange(0)
    keep = np.arange(len(s) - offset_frames)
    return s[keep], s[keep + offset_frames], keep


def relative_targets(pos: np.ndarray, R: np.ndarray, width: np.ndarray, horizons: list[int]):
    """返回 (rel, mask)：rel 形状 (N, H, 10)，第 h 个时域是 [dp, 6D(dR), 开口]，mask 标出有目标的帧。"""
    pos, R, width = np.asarray(pos, np.float64), np.asarray(R, np.float64), np.asarray(width, np.float64)
    n = len(pos)
    rel = np.full((n, len(horizons), 10), np.nan)
    mask = np.zeros((n, len(horizons)), dtype=bool)
    for k, h in enumerate(horizons):
        if h < 1:
            raise ValueError("时域至少 1 帧")
        if n <= h:
            continue
        Rt = R[:-h]
        dp = np.einsum("nji,nj->ni", Rt, pos[h:] - pos[:-h])          # R_t^T (p_{t+h} - p_t)
        dR = np.einsum("nji,njk->nik", Rt, R[h:])                      # R_t^T R_{t+h}
        rel[:-h, k] = np.concatenate([dp, rotmat_to_rot6d(dR), width[h:, None]], axis=1)
        mask[:-h, k] = True
    return rel, mask


def apply_relative(pos_t: np.ndarray, R_t: np.ndarray, rel: np.ndarray):
    """把相对位姿换回当前坐标系（UMI 数据的世界系或 SO-101 的基座系）。返回 (位置, 旋转, 开口)。"""
    rel = np.asarray(rel, np.float64)
    p = np.asarray(pos_t, np.float64) + np.einsum("...ij,...j->...i", R_t, rel[..., :3])
    Rr = np.asarray(R_t, np.float64) @ rot6d_to_rotmat(rel[..., 3:9])
    return p, Rr, rel[..., 9]
