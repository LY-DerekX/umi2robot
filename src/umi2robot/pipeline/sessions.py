"""会话键（v0.3）。第 3 层按会话切分，先要知道哪些录制来自同一次采集。

RealOmni 的目录只有任务、部分有房间、chunk 编号，没有会话或采集员编号。chunk 每个约 1,000 个文件，
更像打包单位，不一定对应一次采集。规则：

- 能读到设备号、并且起始时间在统一时钟（unix）上：按设备分组、按起始时间排序，相邻两份的起始时间相差超过
  gap_s 就开新会话。这样一次会话可以跨任务，切分时整个会话一起走。
- 一个任务里只要有一份录制缺设备号或时钟不统一，这个任务整体退回按 chunk：会话键 = 任务 + chunk。
  退回的任务和按设备分组的任务之间无法排除同一次采集，报告里写明。
- 每份录制都记下会话键来源（session_method），报告按来源分开说明。设备号在 M1 inspect 时核实。

会话表 sessions.parquet 放在运行目录，适配层把对应字段填进规范化记录的 meta，发布清单逐行带上。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from ..schema.normalized import SESSION_METHODS
from .state import fingerprint


@dataclass
class RecordingInfo:
    recording_id: str
    task: str
    chunk: str
    task_family: str = ""           # 去掉房间后的任务，跨场景留出用
    scene: str = ""                 # 房间，目录里没有就留空
    device_id: str = ""             # mcap 元数据里的设备号，读不到留空
    t_start_ns: int | None = None   # 录制起始时间
    source_fp: str = ""
    clock_domain: str = "unknown"   # "unix" 表示不同录制的起始时间可以直接比较


@dataclass
class SessionAssignment:
    recording_id: str
    session_key: str
    session_method: str
    input_fingerprint: str = ""
    rule_version: str = "sessions-2"
    gap_s: float = 1800.0


def _timed(r: RecordingInfo) -> bool:
    t = r.t_start_ns
    return (bool(r.device_id) and isinstance(t, (int, np.integer)) and not isinstance(t, bool)
            and r.clock_domain == "unix")


def assign_sessions(recs: list[RecordingInfo], gap_s: float = 1800.0) -> dict[str, SessionAssignment]:
    """给每份录制分配会话键。返回 recording_id → SessionAssignment。"""
    if not np.isfinite(gap_s) or gap_s <= 0:
        raise ValueError("会话间隔必须为有限正数")
    ids = [r.recording_id for r in recs]
    if len(ids) != len(set(ids)):
        raise ValueError("recording_id 重复")
    by_task = defaultdict(list)
    for r in recs:
        by_task[r.task].append(r)
    device_tasks = {t for t, rs in by_task.items() if all(_timed(r) for r in rs)}

    out: dict[str, SessionAssignment] = {}
    by_device = defaultdict(list)
    for r in recs:
        if r.task in device_tasks:
            by_device[r.device_id].append(r)
        elif r.chunk:
            out[r.recording_id] = SessionAssignment(r.recording_id, f"chunk:{r.task}/{r.chunk}", "chunk")
        else:
            raise ValueError(f"{r.recording_id}：没有可用的设备号和统一时钟，也没有 chunk，无法确定会话")

    gap_ns = int(gap_s * 1e9)
    for dev, rs in by_device.items():
        rs.sort(key=lambda r: (int(r.t_start_ns), r.recording_id))
        first = prev = None
        for r in rs:
            t = int(r.t_start_ns)
            if prev is None or t - prev > gap_ns:
                first = t                                   # 会话键用会话里第一份录制的起始时间，后续追加录制不会改动已有编号
            prev = t
            out[r.recording_id] = SessionAssignment(r.recording_id, f"dev:{dev}@{first}", "device_time")
    stamp = fingerprint("sessions-2", gap_s, [asdict(r) for r in sorted(recs, key=lambda x: x.recording_id)])
    for a in out.values():
        a.input_fingerprint, a.gap_s = stamp, gap_s
    assert all(a.session_method in SESSION_METHODS for a in out.values())
    return out


def session_binding(a: SessionAssignment) -> dict:
    """一份录制往下游带的会话字段。全表的 input_fingerprint 不在其中：任何录制加入都会改变它，
    写进每份录制会让扩量时已完成的录制全部失效重做。它只留在 sessions.parquet 里供核对。"""
    return {"session_key": a.session_key, "session_method": a.session_method,
            "session_rule_version": a.rule_version, "session_gap_s": a.gap_s}


def method_by_task(recs: list[RecordingInfo], assigns: dict[str, SessionAssignment]) -> dict[str, str]:
    """每个任务用的会话键来源，进报告。"""
    out = {}
    for r in recs:
        out.setdefault(r.task, assigns[r.recording_id].session_method)
    return dict(sorted(out.items()))


def write_sessions(recs: list[RecordingInfo], assigns: dict[str, SessionAssignment], path: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not recs or set(assigns) != {r.recording_id for r in recs}:
        raise ValueError("会话表为空或与录制清单不一致")
    expected = assign_sessions(recs, gap_s=next(iter(assigns.values())).gap_s)
    if assigns != expected:
        raise ValueError("会话分配绑定的输入或规则已过期")
    rows = [{**asdict(r), **asdict(assigns[r.recording_id])} for r in recs]
    cols = {k: [row[k] for row in rows] for k in rows[0]} if rows else {}
    if rows:
        cols["t_start_ns"] = pa.array(cols["t_start_ns"], type=pa.int64())
    pq.write_table(pa.table(cols), path)


def read_sessions(path: str) -> dict[str, dict]:
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pylist()
    if not rows or any(not r.get("input_fingerprint") or r.get("rule_version") != "sessions-2" for r in rows):
        raise ValueError("旧会话表没有输入指纹，请重新生成")
    if any(any(k not in row for k in RecordingInfo.__dataclass_fields__) for row in rows):
        raise ValueError("旧会话表缺少源文件或录制输入字段，请重新生成")
    recs = [RecordingInfo(**{k: row[k] for k in RecordingInfo.__dataclass_fields__}) for row in rows]
    expected = assign_sessions(recs, gap_s=rows[0]["gap_s"])
    if any(any(row[k] != getattr(expected[row["recording_id"]], k) for k in SessionAssignment.__dataclass_fields__) for row in rows):
        raise ValueError("会话表内容与绑定指纹不一致")
    return {r["recording_id"]: r for r in rows}
