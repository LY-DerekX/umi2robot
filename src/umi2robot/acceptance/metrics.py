"""第 3 层的指标（v0.3）。

- 目标在评估时从逐帧状态算：时域 h 帧的目标就是 h 帧之后的状态，库里照旧只存下一帧动作。
  LeRobot 训练时取未来动作本来就靠 delta_timestamps，不需要改库。
- 位置误差（米）、姿态误差（弧度，测地角）、开口误差（米）分开报。
- 子集：运动、静止按 TCP 速度划分，开合事件是开口变化率超过阈值的帧及其前后窗口。
- 每段先在帧上取平均，再交给 stats 按会话和种子做两级重采样。不在帧上直接算置信区间。
"""
from __future__ import annotations

import numpy as np

from ..geometry.rotations import rot6d_to_rotmat, rotation_angle_between

METRICS = ("pos_err_m", "rot_err_rad", "width_err_m")


def horizons_to_frames(horizons_s: list[float], fps: float) -> list[int]:
    if not np.isfinite(fps) or fps<=0 or not horizons_s or any(not np.isfinite(h) or h<=0 for h in horizons_s):
        raise ValueError("帧率与时域必须为有限正数")
    frames = [max(1, int(round(h * fps))) for h in horizons_s]
    if len(set(frames)) != len(frames):
        raise ValueError(f"时域换成帧数后有重复：{dict(zip(horizons_s, frames))}")
    return frames


def future_targets(state: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray]:
    """返回 (target, mask)：target[t] = state[t + h]，没有目标的末尾 h 帧 mask 为 False。"""
    s = np.asarray(state, dtype=np.float64)
    if isinstance(h,bool) or not isinstance(h,(int,np.integer)) or h<1:
        raise ValueError("未来时域必须为正整数帧")
    target = np.full_like(s, np.nan)
    mask = np.zeros(len(s), dtype=bool)
    if len(s) > h:
        target[:-h] = s[h:]
        mask[:-h] = True
    return target, mask


def errors(pred: np.ndarray, target: np.ndarray, hands: list[str] | None = None) -> dict[str, np.ndarray]:
    """逐帧误差。pred、target 都是 (N, 10H)：每只手位置 3、6D 旋转 6、开口 1。

    多只手时，pos_err_m 等基础指标取各手的平均（主指标名不变），另给逐手指标 pos_err_m.left 等。
    """
    pred, target = np.asarray(pred, np.float64), np.asarray(target, np.float64)
    if pred.ndim != 2 or pred.shape[1] % 10 or pred.shape[1] == 0 or pred.shape != target.shape:
        raise ValueError("pred/target 必须是相同的 (N,10H)")
    nh = pred.shape[1] // 10
    if nh > 1:
        names = list(hands) if hands else [f"hand{k}" for k in range(nh)]
        per = {h: _errors(pred[:, 10*k:10*k+10], target[:, 10*k:10*k+10]) for k, h in enumerate(names)}
        out = {m: np.mean([per[h][m] for h in names], axis=0) for m in per[names[0]]}
        out.update({f"{m}.{h}": v for h in names for m, v in per[h].items()})
        return out
    return _errors(pred, target)


def _errors(pred: np.ndarray, target: np.ndarray) -> dict[str, np.ndarray]:
    out = {"pos_err_m": np.linalg.norm(pred[:, :3] - target[:, :3], axis=1),
           "width_err_m": np.abs(pred[:, 9] - target[:, 9])}
    rot = np.full(len(pred), np.nan)
    ok = np.isfinite(pred[:, 3:9]).all(1) & np.isfinite(target[:, 3:9]).all(1)
    for x in (pred, target):
        a, b = x[:, 3:6], x[:, 6:9]
        ok &= (np.linalg.norm(a, axis=1) > 1e-8) & (np.linalg.norm(np.cross(a, b), axis=1) > 1e-8)
    if ok.any():
        rot[ok] = rotation_angle_between(rot6d_to_rotmat(pred[ok, 3:9]), rot6d_to_rotmat(target[ok, 3:9]))
    out["rot_err_rad"] = rot
    return out


def speed(state: np.ndarray, fps: float) -> np.ndarray:
    """TCP speed; with several hands, the fastest hand at each frame."""
    s = np.asarray(state, np.float64)
    if len(s) < 2:
        return np.zeros(len(s))
    nh = s.shape[1] // 10
    return np.max([np.linalg.norm(np.gradient(s[:, 10*k:10*k+3], 1.0 / fps, axis=0), axis=1)
                   for k in range(nh)], axis=0)


def subset_masks(state: np.ndarray, fps: float, subsets: dict) -> dict[str, np.ndarray]:
    """按配置生成子集掩码。all 总是有。"""
    n = len(state)
    out = {"all": np.ones(n, dtype=bool)}
    v = speed(state, fps)
    if "moving" in subsets:
        out["moving"] = v >= subsets["moving"]["speed_min_mps"]
    if "static" in subsets:
        out["static"] = v <= subsets["static"]["speed_max_mps"]       # every hand still
    if "gripper_event" in subsets:
        g = subsets["gripper_event"]
        w = np.asarray(state, np.float64)[:, 9::10]                    # every hand's opening
        rate = np.abs(np.gradient(w, 1.0 / fps, axis=0)).max(axis=1) if n > 1 else np.zeros(n)
        hit = np.flatnonzero(rate >= g["width_rate_min_mps"])
        half = int(round(g["window_s"] * fps / 2))
        m = np.zeros(n, dtype=bool)
        for i in hit:
            m[max(0, i - half):i + half + 1] = True
        out["gripper_event"] = m
    return out


def episode_means(err: dict[str, np.ndarray], valid: np.ndarray, masks: dict[str, np.ndarray]) -> dict:
    """Empty target subsets are unavailable; invalid predictions are errors, never discarded."""
    valid = np.asarray(valid)
    if valid.ndim != 1 or valid.dtype != np.bool_:
        raise ValueError("目标有效掩码必须是布尔向量")
    out = {}
    for name, mask in masks.items():
        mask = np.asarray(mask)
        if mask.shape != valid.shape or mask.dtype != np.bool_:
            raise ValueError("子集掩码必须和目标掩码一致")
        sel = valid & mask
        result = {}
        for metric, values in err.items():
            values = np.asarray(values, dtype=float)
            if values.shape != valid.shape:
                raise ValueError("误差长度与目标掩码不一致")
            bad = sel & ~np.isfinite(values)
            if bad.any():
                raise ValueError(f"{name}/{metric}: {int(bad.sum())}/{int(sel.sum())} 个有效目标的预测非法，不得删除")
            result[metric] = float(values[sel].mean()) if sel.any() else float("nan")
        out[name] = result
    return out
