"""第一层中间数据：规范化记录（适配层的输出，prepare 的输入）。

原则（v0.2，按外部评审修订）：
- 各数据流保留自己的时间轴，这一层不做任何对齐或插值。位姿 30 Hz、编码器 80 Hz 就各存各的。
- 每条时间轴写明时间戳含义（曝光、曝光中点、消息头、接收）和所属时钟。不同时钟的时间不能直接比较，
  时钟之间的换算规则写在 clocks 里。
- 位姿保持记录时的参考点（RealOmni 发布方定义为夹爪中间相机光心，实物原点与 CAD 原点需另行区分），TCP 变换在对齐之后由 prepare 做，
  因为 TCP 偏移可能随开口变化，而开口在另一条时间轴上。
- 图像只存稳定帧编号和取帧所需的定位信息，不存像素。转换器通过 locator 取帧，不需要知道数据源的话题结构。
- 局部缺口、跳变、跟踪丢失写成无效区间和逐样本有效位，不在这一层丢弃整份文件。
- v0.3：meta 增加会话键、会话键来源、房间、chunk，供第 3 层按会话切分。会话键由 pipeline.sessions 统一分配，
  适配层只负责填进来。

一份录制一个目录：
    meta.json                 录制级信息、各数据流的描述、时钟定义、无效区间
    stream_<名称>.parquet      每路一个文件
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from ..geometry.rotations import proper_rotation_mask

SCHEMA_VERSION = "0.4"


def _is_bool(a) -> bool:
    return np.asarray(a).dtype == np.bool_


def _is_int(a) -> bool:
    return np.issubdtype(np.asarray(a).dtype, np.integer)


def _is_num(a) -> bool:
    return np.issubdtype(np.asarray(a).dtype, np.floating) or _is_int(a)
TIME_SEMANTICS = ("exposure", "exposure_mid", "header", "receive", "derived", "frame_grid", "unknown")
META_REQUIRED = ("source", "source_file", "device_version", "task", "adapter_version",
                 "session_key", "session_method", "scene", "chunk")
SESSION_METHODS = ("device_time", "chunk", "recording", "dataset_episode")


@dataclass
class TimeAxis:
    t_ns: np.ndarray                # (N,) int64
    semantics: str                  # TIME_SEMANTICS 之一
    clock: str                      # 时钟标识，如 "realomni:robot1"
    source: dict = field(default_factory=dict)  # field/unit/basis; derived grids never imply exposure timing

    def problems(self, name: str) -> list[str]:
        p = []
        if self.semantics not in TIME_SEMANTICS:
            p.append(f"{name}：未知时间戳含义 {self.semantics!r}")
        t = np.asarray(self.t_ns)
        if t.dtype != np.int64 or t.ndim != 1:
            p.append(f"{name}：时间戳应为一维 int64 纳秒")
        elif len(t) > 1 and np.any(np.diff(t) <= 0):
            p.append(f"{name}：时间戳不是严格递增")
        return p


@dataclass
class PoseStream:
    axis: TimeAxis
    pos: np.ndarray                 # (N, 3) 米
    rot: np.ndarray                 # (N, 3, 3)
    valid: np.ndarray               # (N,) bool
    reference: str                  # 位姿参考点，如 "camera0_optical_center"、"tcp"
    frame: str                      # 所在坐标系，如 "realomni_world"
    kind: str = "pose"
    unit: str = "m"

    def problems(self, name: str) -> list[str]:
        p = self.axis.problems(name)
        n = len(self.axis.t_ns)
        if np.shape(self.pos) != (n, 3) or np.shape(self.rot) != (n, 3, 3) or np.shape(self.valid) != (n,):
            return p + [f"{name}：形状不一致"]
        if not _is_bool(self.valid) or not _is_num(self.pos) or not _is_num(self.rot):
            return p + [f"{name}：有效位必须是布尔类型，位置和旋转必须是数值类型（不做强制转换）"]
        v = np.asarray(self.valid)
        if not np.all(np.isfinite(self.pos[v])):
            p.append(f"{name}：有效样本的位置含非有限值")
        bad = ~proper_rotation_mask(self.rot[v])
        if bad.any():
            p.append(f"{name}：{int(bad.sum())} 个有效样本不是合法旋转（含 NaN、不正交或行列式不为 +1）")
        return p


@dataclass
class SignalStream:
    axis: TimeAxis
    value: np.ndarray               # (N,) 或 (N, k)
    valid: np.ndarray               # (N,) bool
    unit: str                       # 如 "m"、"rad/s"
    names: list = field(default_factory=list)
    raw: np.ndarray | None = None   # 换算前的原始读数（如编码器计数），可选
    kind: str = "signal"

    def problems(self, name: str) -> list[str]:
        p = self.axis.problems(name)
        n = len(self.axis.t_ns)
        val = np.asarray(self.value)
        if val.ndim not in (1, 2) or val.shape[0] != n or np.shape(self.valid) != (n,):
            return p + [f"{name}：形状不一致"]
        if not _is_bool(self.valid) or not _is_num(val):
            return p + [f"{name}：有效位必须是布尔类型，数值必须是数值类型（不做强制转换）"]
        v = np.asarray(self.valid)
        if not np.all(np.isfinite(val[v])):
            p.append(f"{name}：有效样本含非有限值")
        if self.raw is not None and np.shape(self.raw)[0] != n:
            p.append(f"{name}：原始读数长度不一致")
        return p


@dataclass
class ImageStream:
    axis: TimeAxis
    frame_index: np.ndarray         # (N,) int64，源内稳定帧编号，严格递增
    valid: np.ndarray               # (N,) bool，可解码
    locator: dict                   # 取帧方式，如 {"type": "mcap_topic", "file": ..., "topic": ...}
    log_time_ns: np.ndarray | None = None   # 源文件里的定位键（如 MCAP 的 log_time），与 axis 可以不同
    width: int = 0
    height: int = 0
    codec: str = ""
    kind: str = "image"

    def problems(self, name: str) -> list[str]:
        p = self.axis.problems(name)
        n = len(self.axis.t_ns)
        fi = np.asarray(self.frame_index)
        if fi.shape != (n,) or np.shape(self.valid) != (n,):
            return p + [f"{name}：形状不一致"]
        if not _is_int(fi) or not _is_bool(self.valid):
            return p + [f"{name}：帧编号必须是整数，有效位必须是布尔类型（不做强制转换）"]
        if self.log_time_ns is not None and not _is_int(self.log_time_ns):
            p.append(f"{name}：定位键必须是整数")
        if n > 1 and np.any(np.diff(fi) <= 0):
            p.append(f"{name}：帧编号不是严格递增")
        if not self.locator.get("type"):
            p.append(f"{name}：缺少取帧定位信息")
        if self.log_time_ns is not None and np.shape(self.log_time_ns) != (n,):
            p.append(f"{name}：定位键长度不一致")
        return p


@dataclass
class NormalizedRecording:
    recording_id: str
    streams: dict                   # 名称 -> PoseStream | SignalStream | ImageStream，如 "pose.right"、"width.right"
    clocks: dict                    # 时钟标识 -> {"description": ..., "to": 目标时钟, "offset_ns": ..., "method": ...}
    invalid_intervals: list = field(default_factory=list)   # [{"stream", "t0_ns", "t1_ns", "reason"}]
    camera: dict = field(default_factory=dict)              # 内参、畸变、外参、版本
    tcp_model: dict = field(default_factory=dict)           # 参考点到 TCP 的变换，按设备版本，可随开口变化
    meta: dict = field(default_factory=dict)

    def validate(self) -> list[str]:
        p = []
        if not self.recording_id:
            p.append("缺少 recording_id")
        for name, s in self.streams.items():
            p += s.problems(name)
            if s.axis.clock not in self.clocks:
                p.append(f"{name}：时钟 {s.axis.clock!r} 没有在 clocks 里定义")
        for iv in self.invalid_intervals:
            t0, t1 = iv.get("t0_ns"), iv.get("t1_ns")
            ok = (iv.get("stream") in self.streams and isinstance(iv.get("reason"), str) and iv.get("reason")
                  and isinstance(t0, (int, np.integer)) and not isinstance(t0, bool)
                  and isinstance(t1, (int, np.integer)) and not isinstance(t1, bool) and t0 <= t1)
            if not ok:
                p.append(f"无效区间必须有已知的数据流、整数起止时刻（起点不晚于终点）和原因：{iv}")
        missing = [k for k in META_REQUIRED if k not in self.meta]
        if missing:
            p.append("meta 缺少字段：" + "、".join(missing))
        if "session_method" in self.meta and self.meta["session_method"] not in SESSION_METHODS:
            p.append(f"会话键来源 {self.meta['session_method']!r} 不在 {SESSION_METHODS} 里")
        if "session_key" in self.meta and not (isinstance(self.meta["session_key"], str) and self.meta["session_key"]):
            p.append("会话键必须是非空字符串")
        return p


# ---------------------------------------------------------------- 读写
def _axis_desc(a: TimeAxis) -> dict:
    return {"semantics": a.semantics, "clock": a.clock, "time_source": a.source}


def write_normalized(rec: NormalizedRecording, out_dir: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    errs = rec.validate()
    if errs:
        raise ValueError("规范化记录校验不通过：" + "，".join(errs))
    os.makedirs(out_dir, exist_ok=True)
    desc = {}
    for name, s in rec.streams.items():
        cols = {"t_ns": pa.array(np.asarray(s.axis.t_ns).astype(np.int64, casting="safe")), "valid": np.asarray(s.valid)}
        d = {"kind": s.kind, **_axis_desc(s.axis)}
        if isinstance(s, PoseStream):
            for k, c in enumerate("xyz"):
                cols[f"p{c}"] = s.pos[:, k]
            for k, v in enumerate(s.rot.reshape(len(s.axis.t_ns), 9).T):
                cols[f"r{k // 3}{k % 3}"] = v
            d.update(reference=s.reference, frame=s.frame, unit=s.unit)
        elif isinstance(s, SignalStream):
            val = np.asarray(s.value).reshape(len(s.axis.t_ns), -1)
            for k in range(val.shape[1]):
                cols[f"v{k}"] = val[:, k]
            if s.raw is not None:
                raw = np.asarray(s.raw)
                if raw.ndim == 1:
                    cols["raw"] = raw
                else:                                   # 多轴原始读数（如三轴陀螺）按分量各存一列
                    raw = raw.reshape(len(s.axis.t_ns), -1)
                    for k in range(raw.shape[1]):
                        cols[f"raw{k}"] = raw[:, k]
                    d["raw_width"] = int(raw.shape[1])
            d.update(unit=s.unit, names=list(s.names), width=int(val.shape[1]), squeeze=np.ndim(s.value) == 1)
        elif isinstance(s, ImageStream):
            cols["frame_index"] = pa.array(np.asarray(s.frame_index).astype(np.int64, casting="safe"))
            if s.log_time_ns is not None:
                cols["log_time_ns"] = pa.array(np.asarray(s.log_time_ns).astype(np.int64, casting="safe"))
            d.update(locator=s.locator, width=s.width, height=s.height, codec=s.codec)
        pq.write_table(pa.table(cols), os.path.join(out_dir, f"stream_{name}.parquet"))
        desc[name] = d
    meta = {"schema_version": SCHEMA_VERSION, "recording_id": rec.recording_id, "streams": desc, "clocks": rec.clocks,
            "invalid_intervals": rec.invalid_intervals, "camera": rec.camera, "tcp_model": rec.tcp_model, "meta": rec.meta}
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


def read_normalized(rec_dir: str) -> NormalizedRecording:
    import pyarrow.parquet as pq

    with open(os.path.join(rec_dir, "meta.json"), encoding="utf-8") as f:
        m = json.load(f)
    streams = {}
    for name, d in m["streams"].items():
        t = pq.read_table(os.path.join(rec_dir, f"stream_{name}.parquet")).to_pydict()
        axis = TimeAxis(np.asarray(t["t_ns"], np.int64), d["semantics"], d["clock"], d.get("time_source", {}))
        valid = np.asarray(t["valid"], bool)
        if d["kind"] == "pose":
            pos = np.stack([np.asarray(t[f"p{c}"], float) for c in "xyz"], axis=-1)
            rot = np.stack([np.asarray(t[f"r{k // 3}{k % 3}"], float) for k in range(9)], axis=-1).reshape(-1, 3, 3)
            streams[name] = PoseStream(axis, pos, rot, valid, d["reference"], d["frame"], unit=d.get("unit", "m"))
        elif d["kind"] == "signal":
            val = np.stack([np.asarray(t[f"v{k}"], float) for k in range(d["width"])], axis=-1)
            raw = (np.asarray(t["raw"]) if "raw" in t else
                   np.stack([np.asarray(t[f"raw{k}"]) for k in range(d["raw_width"])], axis=-1) if d.get("raw_width") else None)
            streams[name] = SignalStream(axis, val[:, 0] if d["squeeze"] else val, valid, d["unit"], d["names"], raw)
        else:
            streams[name] = ImageStream(axis, np.asarray(t["frame_index"], np.int64), valid, d["locator"],
                                        np.asarray(t["log_time_ns"], np.int64) if "log_time_ns" in t else None,
                                        d["width"], d["height"], d["codec"])
    return NormalizedRecording(m["recording_id"], streams, m["clocks"], m["invalid_intervals"], m["camera"],
                               m["tcp_model"], m["meta"])
