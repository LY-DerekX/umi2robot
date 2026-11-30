"""适配层 C：现有 SO-101 真机库（LeRobot 格式）→ 规范化记录（v0.3）。

关节角经 FK 得到基座系下的 TCP 位姿，夹爪读数按标定换成开口。这样真机数据和 UMI 数据走同一套准备、视图和写库，
第 4 层 A、B、C 三组的特征和动作处理器一致，组间差异里不会混进表示方式的不同。

- 主臂指令（LeRobot 的 action）同样经 FK 换成目标位姿，单独存成 target_pose 和 target_width 两路，
  语义是“指令目标”，不和“下一帧实测值”混用。
- 单臂数据按右手的流名存（pose.right、width.right）。双臂库（LeRobot bi_so_follower 录制）在配置的 arms 下
  给每条臂的列布局、标定和相机，流名带手名（pose.left、pose.right…）。每条臂的位姿在它自己的基座系下；
  两底座的相对位置不固定、按会话实测，导入时不假设。
- LeRobot timestamp 是库里的 episode 时间轴，默认 frame_grid；它不能证明真实接收/曝光时刻。
- 直接流式读 v2/v3 Parquet 和视频，不要求安装训练框架。
"""
from __future__ import annotations

import numpy as np
import hashlib
import json
from pathlib import Path

from ..robot.so101 import SO101, load_robot
from ..schema.normalized import ImageStream, NormalizedRecording, PoseStream, SignalStream, TimeAxis
from ..io.mcap_stream import timestamp_ns
from ..convert.resample import frame_offsets
from .base import Adapter, LocatorFrameSource, RecordingRef

# 清单里允许的会话证据列。LeRobot 库本身没有采集会话信息；只有经审核的设备号与 unix 起始时间
# 才能形成 device_time 会话，其余情况由会话表退回 chunk，不把每个 episode 当成独立会话。
SESSION_EVIDENCE = ("device_id", "t_start_ns", "clock_domain", "scene")


def joints_to_streams(t_ns: np.ndarray, q: np.ndarray, gripper_raw: np.ndarray, robot: SO101, clock: str,
                      valid: np.ndarray | None = None, target_q: np.ndarray | None = None,
                      target_gripper_raw: np.ndarray | None = None, semantics="frame_grid", hand: str = "right",
                      frame: str = "so101_base") -> dict:
    """q：(N, 5) 关节角（单位按 robot 配置），gripper_raw：(N,) 夹爪读数。返回规范化记录的数据流。"""
    t_ns = np.asarray(t_ns)
    if t_ns.ndim != 1 or t_ns.dtype.kind not in "iu" or (len(t_ns) and np.max(t_ns) > np.iinfo(np.int64).max):
        raise ValueError("SO101 timestamps must be one-dimensional lossless integer nanoseconds")
    t_ns = t_ns.astype(np.int64)
    n = len(t_ns)
    valid = np.ones(n, dtype=bool) if valid is None else np.asarray(valid)
    if valid.shape != (n,) or valid.dtype.kind != "b":
        raise ValueError("SO101 validity must be an explicit boolean mask of length N")
    axis = TimeAxis(t_ns, semantics, clock, {"field": "timestamp", "unit": "ns", "basis": "dataset episode timeline"})

    def widths(raw):
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (n,):
            raise ValueError("SO101 gripper samples must have shape (N,)")
        mask = valid & np.isfinite(raw)
        width = np.full(n, np.nan)
        if mask.any():
            width[mask] = robot.gripper.to_width(raw[mask])
        mask &= np.isfinite(width)
        return width, mask, raw

    def poses(joints, width, mask):
        joints = np.asarray(joints, dtype=float)
        if joints.ndim != 2 or joints.shape != (n, 5):
            raise ValueError("SO101 arm joint samples must have shape (N,5)")
        mask = mask & np.isfinite(joints).all(axis=1)
        pos, rot = np.full((n, 3), np.nan), np.full((n, 3, 3), np.nan)
        if mask.any():
            pos[mask], rot[mask] = robot.joints_to_tcp(joints[mask], width_m=None if width is None else width[mask])
        return pos, rot, mask

    width, width_valid, raw = widths(gripper_raw)
    pos, R, pose_valid = poses(q, width, width_valid)
    streams = {
        f"pose.{hand}": PoseStream(axis, pos, R, pose_valid, reference="tcp", frame=frame),
        f"width.{hand}": SignalStream(axis, width, width_valid, unit="m", names=["gripper.width"], raw=raw),
    }
    target_width, target_valid, target_raw = None, valid.copy(), None
    if target_gripper_raw is not None:
        target_width, target_valid, target_raw = widths(target_gripper_raw)
    if target_q is not None:
        tpos, tR, tp_valid = poses(target_q, target_width, target_valid)
        streams[f"target_pose.{hand}"] = PoseStream(axis, tpos, tR, tp_valid, reference="tcp", frame=frame)
    if target_gripper_raw is not None:
        streams[f"target_width.{hand}"] = SignalStream(axis, target_width, target_valid,
                                                       unit="m", names=["gripper.width"], raw=target_raw)
    return streams


class SO101Adapter(Adapter):
    name = "so101"

    def list_recordings(self, root, manifest=None) -> list[RecordingRef]:
        import pyarrow.parquet as pq
        root = Path(root).resolve()
        if not (root / "meta/info.json").is_file():
            raise ValueError("LeRobot import requires local meta/info.json")
        episodes = root / "meta/episodes.jsonl"
        if episodes.exists():
            with episodes.open() as f:
                rows = [json.loads(line) for line in f if line.strip()]
        else:
            rows = []
            for p in sorted((root / "meta/episodes").rglob("*.parquet")):
                for batch in pq.ParquetFile(p).iter_batches(batch_size=1024):
                    rows.extend(batch.to_pylist())
        if not rows:
            raise ValueError("No episode metadata found (v2 episodes.jsonl or v3 episodes/*.parquet)")
        selected = None
        if manifest:
            import csv
            with open(manifest, newline="", encoding="utf-8") as f:
                selected = {}
                for r in csv.DictReader(f):
                    i = int(r["episode_index"])
                    if i in selected:
                        raise ValueError(f"Duplicate manifest episode {i}")
                    selected[i] = {k: r[k].strip() for k in SESSION_EVIDENCE if (r.get(k) or "").strip()}
        out, seen = [], set()
        for row in rows:
            i = int(row["episode_index"])
            if i in seen:
                raise ValueError(f"Duplicate episode metadata {i}")
            seen.add(i)
            if selected is not None and i not in selected:
                continue
            tasks = row.get("tasks") or []
            out.append(RecordingRef(str(root), self.name, "; ".join(tasks),
                                    {"episode_index": i, "episode_metadata": row, **(selected or {}).get(i, {})}))
        return sorted(out, key=lambda r: r.extra["episode_index"])

    @staticmethod
    def _path(root, template, ep, info, meta, prefix):
        values = {"episode_index": ep, "episode_chunk": ep // int(info.get("chunks_size", 1000)),
                  "video_key": prefix.removeprefix("videos/"),
                  "chunk_index": meta.get(f"{prefix}/chunk_index"), "file_index": meta.get(f"{prefix}/file_index")}
        try:
            relative = template.format(**values)
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"Incomplete episode metadata for {prefix}: {e}") from e
        p = (root / relative).resolve()
        if not p.is_relative_to(root):
            raise ValueError("LeRobot metadata path escapes dataset root")
        return p

    def normalize(self, ref: RecordingRef):
        import pyarrow.parquet as pq
        cfg, root = self.config, Path(ref.path).resolve()
        with (root / "meta/info.json").open() as f:
            info = json.load(f)
        ep, em = int(ref.extra["episode_index"]), ref.extra["episode_metadata"]
        layouts = self._layouts()
        state_key, action_key = cfg.get("state_key", "observation.state"), cfg.get("action_key", "action")
        data = self._path(root, info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"), ep, info, em, "data")
        pf = pq.ParquetFile(data)
        cols = [k for k in ("episode_index", "timestamp", "frame_index", state_key, action_key) if k in pf.schema_arrow.names]
        if state_key not in cols:
            raise ValueError(f"Missing robot observation column {state_key}")
        rows = []
        for batch in pf.iter_batches(columns=cols, batch_size=1024):
            rows.extend(r for r in batch.to_pylist() if int(r.get("episode_index", ep)) == ep)
        if not rows:
            raise ValueError(f"Episode {ep} has no data rows")
        if "frame_index" in cols:
            rows.sort(key=lambda r: int(r["frame_index"]))
            if len({r["frame_index"] for r in rows}) != len(rows):
                raise ValueError("Duplicate frame_index in source episode")
        fps = float(info["fps"])
        frames = (np.array([int(r["frame_index"]) for r in rows], np.int64) if "frame_index" in cols
                  else np.arange(len(rows), dtype=np.int64))
        # The LeRobot timeline is a generated frame grid stored as float (usually float32) seconds.
        # Derive exact integer times from frame indices with the preparation grid's own rounding
        # rule; rounding the floats instead can move a command onto the neighbouring row.
        ts = frame_offsets(frames, fps)
        if "timestamp" in cols:
            stored = np.array([timestamp_ns(r["timestamp"], "s") for r in rows], np.int64)
            ts = ts + (stored[0] - ts[0])                     # keep the stored episode origin
            tolerance = int(round(float(cfg.get("timestamp_tolerance_s", 1e-4)) * 1e9))
            worst = int(np.max(np.abs(stored - ts)))
            if worst > tolerance:
                raise ValueError(f"Episode timestamps deviate {worst} ns from frame_index/fps (tolerance {tolerance} ns); "
                                 "they are not the declared frame grid")
        if len(ts) > 1 and np.any(np.diff(ts) <= 0):
            raise ValueError("Episode timestamps are not strictly increasing")
        states = np.asarray([r[state_key] for r in rows], float)
        width = max(max(*L["arm_indices"], L["gripper_index"]) for L in layouts.values())
        if states.ndim != 2 or width >= states.shape[1]:
            raise ValueError("SO101 source indices do not match the observation feature dimensions")
        actions, unresolved = None, []
        if action_key in cols:
            if cfg.get("action_semantics") != "joint_position_target":
                unresolved.append("SO101 action semantics unverified; command targets were not inferred")
            else:
                actions = np.asarray([r[action_key] for r in rows], float)
        else:
            unresolved.append(f"SO101 command column {action_key!r} missing; command targets are unavailable")
        rid = hashlib.sha256(f"so101:{root}:{ep}".encode()).hexdigest()[:20]
        clock = f"dataset:{rid}"
        streams = {}
        bimanual = len(layouts) > 1
        for hand, L in layouts.items():
            kwargs = {} if actions is None else {"target_q": actions[:, L["action_arm_indices"]],
                                                 "target_gripper_raw": actions[:, L["action_gripper_index"]]}
            # Each arm's poses stay in its own base frame; the base placement is measured per session, not assumed.
            streams.update(joints_to_streams(ts, states[:, L["arm_indices"]], states[:, L["gripper_index"]], L["robot"],
                                             clock, hand=hand, frame=f"so101_{hand}_base" if bimanual else "so101_base",
                                             **kwargs))
            if not L["image_key"]:
                unresolved.append(f"SO101 image_key{' for ' + hand if bimanual else ''} not configured; wrist view is not assumed")
            else:
                streams[f"image.{hand}"] = self._image_stream(root, info, ep, em, ts, fps, L["image_key"], clock)
        command_targets = all(f"target_pose.{h}" in streams and f"target_width.{h}" in streams for h in layouts)
        meta_hands = list(layouts)
        meta = {"source": "so101", "source_file": str(data), "device_version": cfg.get("device_version", "SO101"),
                "task": ref.task, "adapter_version": cfg.get("adapter_version", "so101-import-v1"),
                "session_key": ref.extra.get("session_key", f"dataset:{root}:episode:{ep}"),
                "session_method": ref.extra.get("session_method", "dataset_episode"),
                "scene": ref.extra.get("scene", ""), "chunk": str(em.get("data/chunk_index", ep // int(info.get("chunks_size", 1000)))),
                "episode_index": ep, "reference_clock": clock, "physical_timing_verified": False,
                "unresolved": unresolved, "action_semantics": cfg.get("action_semantics", "unknown"),
                "hands": meta_hands}
        for k in ("device_id", "clock_domain"):
            if ref.extra.get(k):
                meta[k] = str(ref.extra[k])
        if ref.extra.get("t_start_ns") not in (None, ""):
            try:
                meta["t_start_ns"] = int(ref.extra["t_start_ns"])
            except (TypeError, ValueError) as e:
                raise ValueError(f"Episode {ep}: manifest t_start_ns must be integer nanoseconds") from e
        if command_targets:
            meta.update(action_type="command_target", action_kind="command_target")
        invalid = [{"stream": name, "t0_ns": int(s.axis.t_ns[i]), "t1_ns": int(s.axis.t_ns[i]),
                    "reason": "invalid_source_sample"} for name, s in streams.items() for i in np.flatnonzero(~s.valid)]
        return NormalizedRecording(rid, streams, {clock: {"description": "Episode-relative dataset frame grid",
            "method": "dataset_frame_grid", "verified": True}}, invalid_intervals=invalid,
            camera=dict(cfg.get("camera") or {}), meta=meta)

    def _image_stream(self, root, info, ep, em, ts, fps, image_key, clock):
        """One wrist camera's frames that cover this episode's dataset timeline."""
        video_template = self.config.get("video_path") or info.get("video_path")
        if not video_template:
            raise ValueError("SO101 image import needs an explicit video_path or dataset video_path")
        video = self._path(root, video_template, ep, info, em, f"videos/{image_key}")
        offset = timestamp_ns(em.get(f"videos/{image_key}/from_timestamp", 0), "s")
        stop = int(ts[-1]) + max(1, round(0.5e9 / fps))
        from ..io.video import decoded_file_frames
        it, ix, width, height = [], [], 0, 0
        for index, frame in enumerate(decoded_file_frames(str(video))):
            if frame.pts is None or frame.time_base is None:
                raise ValueError("Source video lacks PTS; frame/time mapping is unknown")
            t = int(round(frame.pts * frame.time_base * 1_000_000_000)) - offset
            if t < int(ts[0]):
                continue
            if t > stop:
                break
            it.append(t)
            ix.append(index)
            width, height = frame.width, frame.height
        if not ix:
            raise ValueError("No video frames cover this episode's dataset timeline")
        return ImageStream(TimeAxis(np.asarray(it, np.int64), "frame_grid", clock,
            {"field": "video_pts", "basis": "LeRobot video from_timestamp offset; not measured exposure time"}),
            np.asarray(ix, np.int64), np.ones(len(ix), bool), {"type": "video_file", "file": str(video)},
            width=width, height=height, codec="container")

    def _layouts(self) -> dict:
        """hand -> column layout, robot model and wrist image key; `arms` for a two-arm dataset."""
        cfg = self.config

        def check(where, ai, gi):
            if (not isinstance(ai, list) or len(ai) != 5 or any(type(i) is not int or i < 0 for i in ai)
                    or len(set(ai)) != 5 or type(gi) is not int or gi < 0 or gi in ai):
                raise ValueError(f"SO101 source layout{where} needs five distinct nonnegative arm_indices and a separate "
                                 "integer gripper_index")

        if not cfg.get("arms"):
            if "arm_indices" not in cfg or "gripper_index" not in cfg:
                raise ValueError("SO101 import requires explicit arm_indices and gripper_index for the source feature layout")
            ai, gi = cfg["arm_indices"], cfg["gripper_index"]
            check("", ai, gi)
            robot = cfg.get("robot_instance") or load_robot(cfg["robot_config"])
            return {cfg.get("hand", "right"): {"arm_indices": ai, "gripper_index": gi, "robot": robot,
                    "action_arm_indices": cfg.get("action_arm_indices", ai),
                    "action_gripper_index": cfg.get("action_gripper_index", gi), "image_key": cfg.get("image_key")}}
        bimanual_robots = None
        if cfg.get("bimanual_config"):
            from ..robot.bimanual import load_bimanual
            bimanual_robots, _ = load_bimanual(cfg["bimanual_config"])
        out, used = {}, set()
        for hand, arm in dict(cfg["arms"]).items():
            ai, gi = arm.get("arm_indices"), arm.get("gripper_index")
            check(f" for {hand}", ai, gi)
            if used & set(ai + [gi]):
                raise ValueError(f"SO101 arms share state columns: {sorted(used & set(ai + [gi]))}")
            used |= set(ai + [gi])
            robot = arm.get("robot_instance") or (bimanual_robots or {}).get(hand)
            if robot is None:
                if not arm.get("robot_config"):
                    raise ValueError(f"SO101 arm {hand} needs its own calibration: robot_config or bimanual_config")
                robot = load_robot(arm["robot_config"])
            out[hand] = {"arm_indices": ai, "gripper_index": gi, "robot": robot, "image_key": arm.get("image_key"),
                         "action_arm_indices": arm.get("action_arm_indices", ai),
                         "action_gripper_index": arm.get("action_gripper_index", gi)}
        return out

    def open_frames(self, rec, stream):
        image = rec.streams.get(stream)
        if not isinstance(image, ImageStream):
            raise ValueError(f"{stream!r} is not an image stream")
        return LocatorFrameSource(image.locator)
