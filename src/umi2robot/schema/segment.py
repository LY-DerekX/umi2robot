"""第二层中间数据：已对齐片段（prepare 的输出，L1 检查和写库的对象）。

L1 检查的就是这里的数据，写库也只写这里的数据，QC 不另写一套重采样去推测 writer 会写什么。

- 时间轴是固定网格 t0 + k/fps。
- state/action 已由训练视图确定生成（首轮：10 维绝对表示，action 为下一帧实测 TCP 与开口），统计量随之绑定。
- 每个网格点记下实际采用的源帧编号、图像时间偏差、位姿与开口插值所用相邻样本的时间跨度，便于追溯。
- 最终片段的必需观测和动作目标必须全部有效。无效样本处已切段，不会把前后两段拼成连续时间轴。

- 命令目标（SO-101）另记每帧实际采用的命令行（target_ref、target_width_ref）和该命令已生效的时长
  （target_age_ns），L1 据此核对 command_offset_frames 的约定，而不是只信任配置。

- 多只手（schema 0.4）：source.hands 给出手的顺序。state/action 按这个顺序拼接每只手的 10 维，
  逐帧来源数组（图像引用与偏差、插值跨度、命令来源行与时长）每只手一列，形状 (N, 手数)。
  单手片段保持 0.3 的布局，逐帧数组仍是一维；读取 0.3 的文件兼容。

一段一个目录：
    data.parquet    t_ns、state_0..state_{10H-1}、action_0..、image_ref、image_offset_ns、pose_span_ns、width_span_ns，
                    命令目标另有 target_ref、target_width_ref、target_age_ns；多手时逐帧数组的列名带手名后缀，如 image_ref_left
    meta.json       segment_id、来源（录制、文件、手、起止时刻）、任务、fps、各环节版本
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from .hands import PER_HAND, normalize_hands, per_frame

SCHEMA_VERSION = "0.4"
STATE_DIM = PER_HAND                # 每只手的维数
SOURCE_REQUIRED = ("recording_id", "source_file", "t_start_ns", "t_end_ns")   # 另需 hands（或旧的 hand）
VERSION_REQUIRED = ("adapter", "prepare", "view", "tcp_model", "correction")
COMMAND_LINEAGE = ("target_ref", "target_width_ref", "target_age_ns")
PER_FRAME = ("image_ref", "image_offset_ns", "pose_span_ns", "width_span_ns")


@dataclass
class AlignedSegment:
    segment_id: str                 # 稳定编号，见 pipeline.release.make_segment_id
    t_ns: np.ndarray                # (N,) int64，固定网格
    fps: float
    state: np.ndarray               # (N, 10H)：每只手 tcp xyz、6D 旋转（r00 r10 r20 r01 r11 r21）、开口
    action: np.ndarray              # (N, 10H)：由训练视图生成
    image_ref: np.ndarray           # (N,) 或 (N, H) int64，采用的源帧编号（ImageStream.frame_index）
    image_offset_ns: np.ndarray     # 同上，源帧时刻减网格时刻
    pose_span_ns: np.ndarray        # 同上，位姿插值所用相邻样本的时间跨度（恰好对上为 0）
    width_span_ns: np.ndarray       # 同上
    task: str
    source: dict = field(default_factory=dict)
    versions: dict = field(default_factory=dict)
    target_t_ns: np.ndarray | None = None   # Exact target times, including frame offset and latency.
    target_ref: np.ndarray | None = None        # 命令目标：每帧采用的命令位姿样本行
    target_width_ref: np.ndarray | None = None  # 命令目标：每帧采用的命令开口样本行
    target_age_ns: np.ndarray | None = None     # 命令目标：目标时刻减所用命令的时刻（取两路中较大者）

    @property
    def is_command(self) -> bool:
        return self.source.get("action_kind") == "command_target"

    @property
    def hands(self) -> list[str]:
        """Hand order of the state/action blocks; legacy single-hand segments carry only ``hand``."""
        h = self.source.get("hands") or self.source.get("hand")
        return normalize_hands(h) if h else []

    def frames(self, name: str) -> np.ndarray:
        """A per-frame provenance array as (N, H)."""
        return per_frame(getattr(self, name), max(len(self.hands), 1))

    def image_streams(self) -> dict:
        """hand -> source image stream (one wrist camera per hand)."""
        if self.source.get("image_streams"):
            return dict(self.source["image_streams"])
        return {h: self.source.get("image_stream", f"image.{h}") for h in self.hands}

    def validate(self, max_image_offset_ns: int, max_pose_span_ns: int, max_width_span_ns: int,
                 min_length_s: float = 2.0, rot_tol: float = 1e-4, max_command_age_ns: int | None = None) -> list[str]:
        """返回问题列表。每条对应 L1 的一项必需检查，空列表表示可以写库。"""
        p = []
        # 先查类型，再查数值。整数字段必须本来就是整数类型：浮点里的 NaN 一旦强转成整数，
        # “缺失的帧引用”会变成某个合法编号，“未知跨度”会变成某个数，错误就被抹掉了。
        int_fields = {"t_ns": "l1_grid", "image_ref": "l1_image_refs", "image_offset_ns": "l1_image_refs",
                      "pose_span_ns": "l1_interp_span", "width_span_ns": "l1_interp_span"}
        for k, cid in int_fields.items():
            a = np.asarray(getattr(self, k))
            if a.ndim not in (1, 2) or (k == "t_ns" and a.ndim != 1) or not np.issubdtype(a.dtype, np.integer):
                p.append(f"{cid}：{k} 必须是整数数组（t_ns 一维，逐帧来源数组为 (N,) 或 (N, 手数)），实际为 {a.dtype}、{a.ndim} 维")
        if self.target_t_ns is not None:
            a = np.asarray(self.target_t_ns)
            if a.shape != np.shape(self.t_ns) or not np.issubdtype(a.dtype, np.integer):
                p.append("l1_provenance：target_t_ns 必须与观测时间轴等长且为整数")
            elif np.any(a < self.t_ns):
                p.append("l1_provenance：动作目标早于观测")
        if self.is_command:
            for k in COMMAND_LINEAGE:
                a = getattr(self, k)
                if a is None or np.shape(a)[:1] != np.shape(self.t_ns) or not np.issubdtype(np.asarray(a).dtype, np.integer):
                    p.append(f"l1_provenance：命令目标缺少逐帧 {k}（必须与观测时间轴等长且为整数）")
        for k in ("state", "action"):
            a = np.asarray(getattr(self, k))
            if a.ndim != 2 or not np.issubdtype(a.dtype, np.floating):
                p.append(f"l1_values：{k} 必须是二维浮点数组，实际为 {a.dtype}、{a.ndim} 维")
        if not (isinstance(self.fps, (int, float)) and np.isfinite(self.fps) and self.fps > 0):
            p.append(f"l1_grid：fps 无效（{self.fps!r}）")
        try:
            hands = self.hands
        except ValueError as e:
            hands = []
            p.append(f"l1_provenance：{e}")
        if not hands and not p:
            p.append("l1_provenance：缺少 hands（手的顺序）")
        if p:
            return p
        n, nh = len(self.t_ns), len(hands)
        per = (n,) if nh == 1 else (n, nh)
        shapes = {"state": (n, STATE_DIM * nh), "action": (n, STATE_DIM * nh)}
        shapes.update({k: per for k in ("image_ref", "image_offset_ns", "pose_span_ns", "width_span_ns")})
        if self.is_command:
            shapes.update({k: per for k in COMMAND_LINEAGE})
        bad_shape = [k for k, s in shapes.items()
                     if np.shape(getattr(self, k)) != s and not (nh == 1 and np.shape(getattr(self, k)) == (n, 1))]
        if n == 0 or bad_shape:
            return [f"形状不一致：{'、'.join(bad_shape) or '空片段'}"]
        step = int(round(1e9 / self.fps))
        d = np.diff(np.asarray(self.t_ns, np.int64))
        if np.any(np.abs(d - step) > 1):
            p.append("l1_grid：网格间隔不均匀或不递增")
        if (n - 1) / self.fps < min_length_s:
            p.append(f"l1_min_length：片段短于 {min_length_s:g} 秒")
        for k in ("state", "action"):
            x = np.asarray(getattr(self, k), np.float64)
            if not np.all(np.isfinite(x)):
                p.append(f"l1_values：{k} 含非有限值")
                continue
            xb = x.reshape(n, nh, STATE_DIM)                 # 每只手各自的 6D 旋转
            a1, a2 = xb[..., 3:6], xb[..., 6:9]
            n1, n2 = np.linalg.norm(a1, axis=-1), np.linalg.norm(a2, axis=-1)
            if np.any(np.abs(n1 - 1) > rot_tol) or np.any(np.abs(n2 - 1) > rot_tol) or \
               np.any(np.abs(np.sum(a1 * a2, axis=-1)) > rot_tol):
                p.append(f"l1_values：{k} 的 6D 旋转不是旋转矩阵的前两列")
        if np.any(np.asarray(self.image_ref) < 0):
            p.append("l1_image_refs：有网格点没有对应的源帧")
        if np.any(np.abs(np.asarray(self.image_offset_ns)) > max_image_offset_ns):
            p.append("l1_image_refs：图像时间偏差超过上限")
        if np.any(np.asarray(self.pose_span_ns) > max_pose_span_ns) or np.any(np.asarray(self.width_span_ns) > max_width_span_ns):
            p.append("l1_interp_span：插值跨越的时间超过上限，可能跨过了缺口")
        if np.any(np.asarray(self.pose_span_ns) < 0) or np.any(np.asarray(self.width_span_ns) < 0):
            p.append("l1_interp_span：插值跨度为负")
        if self.is_command:
            if np.any(np.asarray(self.target_ref) < 0) or np.any(np.asarray(self.target_width_ref) < 0):
                p.append("l1_provenance：命令目标的来源行无效")
            age, tol = np.asarray(self.target_age_ns), int(self.source.get("command_time_tolerance_ns", 0))
            if np.any(age < -tol) or (max_command_age_ns is not None and np.any(age > max_command_age_ns)):
                p.append("l1_interp_span：所用命令不是目标时刻正在生效的那一条（保持时长超出上限）")
        miss = [k for k in SOURCE_REQUIRED if k not in self.source] + [f"versions.{k}" for k in VERSION_REQUIRED
                                                                        if k not in self.versions]
        if not self.segment_id or miss:
            p.append("l1_provenance：缺少 " + "、".join((["segment_id"] if not self.segment_id else []) + miss))
        else:
            t0, t1 = self.source["t_start_ns"], self.source["t_end_ns"]
            if not (isinstance(t0, (int, np.integer)) and isinstance(t1, (int, np.integer))) or t0 > t1:
                p.append("l1_provenance：来源起止时刻必须是整数且起点不晚于终点")
            elif self.target_t_ns is not None and (self.t_ns[0] < t0 or self.target_t_ns[-1] > t1):
                p.append("l1_provenance：观测或目标时间超出来源时段")
        return p


def write_segment(seg: AlignedSegment, out_dir: str, **limits) -> None:
    """写一个已对齐片段。limits 传给 validate，不通过就不写。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    errs = seg.validate(**limits)
    if errs:
        raise ValueError("已对齐片段校验不通过：" + "，".join(errs))
    os.makedirs(out_dir, exist_ok=True)
    as_i64 = lambda a: pa.array(np.asarray(a).astype(np.int64, casting="safe"))   # 只做无损转换，否则报错
    hands = seg.hands
    cols = {"t_ns": as_i64(seg.t_ns)}
    if seg.target_t_ns is not None:
        cols["target_t_ns"] = as_i64(seg.target_t_ns)
    for k in range(STATE_DIM * len(hands)):
        cols[f"state_{k}"] = np.asarray(seg.state[:, k], np.float32)
        cols[f"action_{k}"] = np.asarray(seg.action[:, k], np.float32)
    names = list(PER_FRAME) + [k for k in COMMAND_LINEAGE if getattr(seg, k) is not None]
    for k in names:
        a = per_frame(getattr(seg, k), len(hands))
        if len(hands) == 1:                       # 单手保持 0.3 的列名
            cols[k] = as_i64(a[:, 0])
        else:
            for j, h in enumerate(hands):
                cols[f"{k}_{h}"] = as_i64(a[:, j])
    pq.write_table(pa.table(cols), os.path.join(out_dir, "data.parquet"))
    meta = {"schema_version": SCHEMA_VERSION, "segment_id": seg.segment_id, "fps": seg.fps, "task": seg.task,
            "source": seg.source, "versions": seg.versions}
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


def read_segment(seg_dir: str) -> AlignedSegment:
    import pyarrow.parquet as pq

    t = pq.read_table(os.path.join(seg_dir, "data.parquet")).to_pydict()
    with open(os.path.join(seg_dir, "meta.json"), encoding="utf-8") as f:
        m = json.load(f)
    hands = normalize_hands(m["source"].get("hands") or m["source"].get("hand"))   # 0.3 只有 hand
    width = STATE_DIM * len(hands)
    st = np.stack([np.asarray(t[f"state_{k}"], np.float32) for k in range(width)], axis=-1)
    ac = np.stack([np.asarray(t[f"action_{k}"], np.float32) for k in range(width)], axis=-1)

    def column(k):
        if len(hands) == 1:
            return np.asarray(t[k], np.int64) if k in t else None
        if all(f"{k}_{h}" in t for h in hands):
            return np.stack([np.asarray(t[f"{k}_{h}"], np.int64) for h in hands], axis=-1)
        return None

    lineage = {k: column(k) for k in COMMAND_LINEAGE}
    return AlignedSegment(segment_id=m["segment_id"], t_ns=np.asarray(t["t_ns"], np.int64), fps=m["fps"], state=st,
                          action=ac, **{k: column(k) for k in PER_FRAME},
                          task=m["task"], source=m["source"], versions=m["versions"],
                          target_t_ns=np.asarray(t["target_t_ns"],np.int64) if "target_t_ns" in t else None,
                          **{k: v for k, v in lineage.items() if v is not None})
