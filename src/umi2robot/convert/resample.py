"""t0 + k/fps 网格重采样（prepare 内部用）。

- 网格从片段第一个有效时刻 t0 开始，按 k/fps 递增，不用相机时间戳当主时钟（相机若实为 29.97 Hz，直接按 k/30 写会漂移）。
- 图像取离网格时刻最近的有效源帧，偏差超过半帧（30 fps 时 16.7 ms）的网格点记为无效（match_nearest）。
- 位置线性插值、旋转 SLERP、开口线性插值，只在紧挨着的两个有效样本之间做，跨度有上限（bracket）。
- 所有比较都在同一时钟上做。不同时钟的数据流先按 NormalizedRecording.clocks 的规则换算，再对齐。
- 每个网格点采用的源帧编号、图像偏差和插值跨度都写进 AlignedSegment，供 L1 检查和追溯。
"""
from __future__ import annotations

import numpy as np

NS = 1_000_000_000


def frame_offsets(k, fps: float) -> np.ndarray:
    """第 k 帧相对网格起点的整数纳秒。网格、动作目标时刻和帧网格数据源共用这一条取整规则，
    否则同一帧在两边可能差几纳秒，零阶保持就会取到上一条。"""
    k = np.asarray(k, dtype=np.int64)
    return (k * NS) // int(round(fps)) if float(fps).is_integer() else np.round(k * NS / fps).astype(np.int64)


def make_grid(t0_ns: int, t_end_ns: int, fps: float) -> np.ndarray:
    """[t0, t_end] 内的网格时刻（int64 纳秒），用整数运算避免累积误差。"""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if t_end_ns < t0_ns:
        return np.empty(0, dtype=np.int64)
    n = int(np.floor((t_end_ns - t0_ns) * fps / NS)) + 1
    return t0_ns + frame_offsets(np.arange(n, dtype=np.int64), fps)


def match_nearest(grid_ns: np.ndarray, src_ns: np.ndarray, max_offset_ns: int,
                  src_valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每个网格点找最近的有效源帧。

    返回 (idx, offset_ns, ok)：idx 为源帧下标（无匹配时为 -1），offset_ns = 源帧时刻 - 网格时刻，
    ok 表示 |offset| <= max_offset_ns 且源帧有效。
    """
    grid_ns = np.asarray(grid_ns, dtype=np.int64)
    src_ns = np.asarray(src_ns, dtype=np.int64)
    valid = np.ones(len(src_ns), bool) if src_valid is None else np.asarray(src_valid, bool)
    cand = np.flatnonzero(valid)
    idx = np.full(len(grid_ns), -1, dtype=np.int64)
    off = np.zeros(len(grid_ns), dtype=np.int64)
    if len(cand) == 0 or len(grid_ns) == 0:
        return idx, off, np.zeros(len(grid_ns), bool)
    t = src_ns[cand]
    j = np.clip(np.searchsorted(t, grid_ns), 1, len(t) - 1) if len(t) > 1 else np.zeros(len(grid_ns), np.int64)
    if len(t) > 1:
        left_better = np.abs(grid_ns - t[j - 1]) <= np.abs(t[j] - grid_ns)
        j = np.where(left_better, j - 1, j)
    idx = cand[j]
    off = src_ns[idx] - grid_ns
    ok = np.abs(off) <= max_offset_ns
    return idx, off, ok


def bracket(src_ns: np.ndarray, src_valid: np.ndarray, grid_ns: np.ndarray, max_span_ns: int):
    """为每个网格点找插值用的相邻两个源样本，不跳过坏点。

    只用紧挨着的两个样本 i、i+1（t_i <= g < t_{i+1}）。任何一个无效，或两者相隔超过 max_span_ns，这个网格点就无效。
    不会为了凑出有效邻居而越过中间的坏点，所以孤立坏点不会被“删掉后把前后拼起来”。
    网格点恰好落在一个有效样本上时直接用它（跨度为 0）。

    返回 (i, j, alpha, span_ns, ok)，插值结果 = (1 - alpha) * x[i] + alpha * x[j]。
    """
    t = np.asarray(src_ns, np.int64)
    v = np.asarray(src_valid, bool)
    g = np.asarray(grid_ns, np.int64)
    n = len(t)
    if n == 0:
        z = np.zeros(len(g), dtype=np.int64)
        return z, z.copy(), np.zeros(len(g)), z.copy(), np.zeros(len(g), bool)
    i = np.searchsorted(t, g, side="right") - 1
    exact = (i >= 0) & (i < n) & (t[np.clip(i, 0, n - 1)] == g)
    inside = (i >= 0) & (i < n - 1)
    ii = np.clip(i, 0, max(n - 2, 0))
    jj = np.clip(ii + 1, 0, n - 1)
    span = np.where(inside, t[jj] - t[ii], 0)
    alpha = np.where(inside & (span > 0), (g - t[ii]) / np.where(span > 0, span, 1), 0.0)
    ok_pair = inside & v[ii] & v[jj] & (span <= max_span_ns)
    ok_exact = exact & v[np.clip(i, 0, n - 1)]
    i_out = np.where(ok_exact, np.clip(i, 0, n - 1), ii)
    j_out = np.where(ok_exact, np.clip(i, 0, n - 1), jj)
    alpha = np.where(ok_exact, 0.0, alpha)
    span = np.where(ok_exact, 0, span)
    return i_out, j_out, alpha, span.astype(np.int64), ok_exact | ok_pair


def interp_linear(x: np.ndarray, i: np.ndarray, j: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    a = alpha.reshape((-1,) + (1,) * (x.ndim - 1))
    return (1 - a) * x[i] + a * x[j]


def interp_rot(R: np.ndarray, i: np.ndarray, j: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """相邻两个旋转之间做 SLERP：R_i · exp(alpha · log(R_iᵀ R_j))。"""
    from scipy.spatial.transform import Rotation

    R = np.asarray(R, np.float64)
    Ri, Rj = R[i], R[j]
    rel = Rotation.from_matrix(np.swapaxes(Ri, -1, -2) @ Rj).as_rotvec()
    return Ri @ Rotation.from_rotvec(rel * alpha[:, None]).as_matrix()
