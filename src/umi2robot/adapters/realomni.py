"""适配层 A：简智 RealOmni-Open。配置见 configs/sources/realomni.yaml。M1 实现。

要点：
- robot0 左手，robot1 右手。话题 /robot{0,1}/sensor/camera0/compressed、camera_info、magnetic_encoder、imu，
  /robot{0,1}/vio/eef_pose（阶段 1 核实）。
- 时间戳：阶段 1 先确认单位、含义（曝光、消息头还是接收）和时钟，写进各流的 TimeAxis，不能只是“都换成纳秒”。
- 位姿保持记录时的参考点（夹爪中间相机光心）。TCP 模型按设备版本写进 tcp_model（V2 与 V3/V4 定义不同），
  由 prepare 在对齐后应用。
- 双手：默认读 use_hands 里的两只手（左 robot0、右 robot1），记进 meta["hands"]。两只手在同一时刻都有效
  才保留，由 prepare 对齐到同一网格；两手共同构成示范，单侧缺口也要共同切段。
- 跟踪丢失、定位重置、缺口写成无效区间。
- v0.3：从相对路径解析任务、任务族、房间和 chunk（parse_relpath），M1 inspect 时再看 mcap 元数据里有没有设备号。
  会话键由 pipeline.sessions 统一分配。
"""
from __future__ import annotations

import numpy as np

from ..schema.hands import source_hands
from ..schema.normalized import ImageStream, PoseStream, SignalStream
from .base import RecordingRef
from .mcap import McapAdapter, list_mcaps
from .realomni_metadata import RealOmniMetadata

# Removed with the move to both hands: configs that still carry them fail fast instead of being ignored.
REMOVED_KEYS = ("require_independent_right_hand", "require_right_hand_independent", "right_hand_filter", "use_hand")


def parse_relpath(rel_path: str, scene_dirs: list[str]) -> dict:
    """RealOmni 相对路径 → 任务、任务族、房间、chunk、文件名。

    已下载的 500 GB 里见过三种目录形态：
        [STAGE 3]/domestic_services/living_room/organization/organize_fruits/0006/<uuid>.mcap
        Organize_Clutter/drawer_to_place_items/00001/00143.mcap
        Clutter Tidy-Up [Stage2]/00009/00345.mcap
    倒数第二级是 chunk（纯数字），再往前都是任务。任务路径里属于 scene_dirs 的那一级是房间，
    去掉它得到任务族，用来做跨场景留出。不符合这个形态的路径直接报错，不猜。
    """
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
    if len(parts) < 3 or not parts[-1].lower().endswith(".mcap"):
        raise ValueError(f"不是 任务/.../chunk/文件.mcap 形态：{rel_path}")
    file, chunk, task_parts = parts[-1], parts[-2], parts[:-2]
    if not chunk.isdigit():
        raise ValueError(f"chunk 目录应为数字：{rel_path}")
    scenes = [p for p in task_parts if p in set(scene_dirs)]
    if len(scenes) > 1:
        raise ValueError(f"任务路径里有多个房间名：{rel_path}")
    scene = scenes[0] if scenes else ""
    family = "/".join(p for p in task_parts if p != scene)
    return {"task": "/".join(task_parts), "task_family": family, "scene": scene, "chunk": chunk, "file": file}


def invalidate_equal_timestamps(rec):
    """Quarantine entire groups of equal timestamps while preserving storage/display order."""
    for name, stream in rec.streams.items():
        times = stream.axis.t_ns
        if np.any(times[1:] < times[:-1]):
            raise ValueError(f"{name}: backward timestamp in source order")
        # Keep one invalid row as the boundary. Every source index outside the group
        # still points at its original display frame when the raw video is reopened.
        equal = times[1:] == times[:-1]
        if not equal.any():
            continue
        edges = np.flatnonzero(np.diff(np.r_[False, equal, False].astype(int)))
        keep = np.ones(len(times), dtype=bool)
        for first, last in edges.reshape(-1, 2):
            keep[first + 1:last + 1] = False
            stream.valid[first] = False
            cut = {"stream": name, "t0_ns": int(times[first]), "t1_ns": int(times[first]),
                   "reason": "ambiguous_duplicate_source_timestamp",
                   "source_row_first": int(first), "source_row_last": int(last)}
            if isinstance(stream, ImageStream):
                cut.update(decoded_frame_first=int(stream.frame_index[first]),
                           decoded_frame_last=int(stream.frame_index[last]))
            rec.invalid_intervals.append(cut)
        stream.axis.t_ns = times[keep]
        stream.valid = stream.valid[keep]
        if isinstance(stream, ImageStream):
            stream.frame_index = stream.frame_index[keep]
            if stream.log_time_ns is not None:
                stream.log_time_ns = stream.log_time_ns[keep]
        elif isinstance(stream, PoseStream):
            stream.pos = stream.pos[keep]
            stream.rot = stream.rot[keep]
        elif isinstance(stream, SignalStream):
            stream.value = stream.value[keep]
            if stream.raw is not None:
                stream.raw = stream.raw[keep]


class RealOmniAdapter(McapAdapter):
    name = "realomni"
    version = "realomni-stream-v2"

    def _metadata_collector(self, mappings):
        return RealOmniMetadata(self.config, self.hands(), mappings)

    def list_recordings(self, root, manifest=None):
        refs = list_mcaps(root, manifest, self.name)
        scenes = self.config.get("scene_dirs", ["bedroom", "kitchen", "living_room", "study"])
        for ref in refs:
            rel = ref.extra["relative_path"]
            if len(rel.replace("\\", "/").split("/")) >= 3:
                parsed = parse_relpath(rel, scenes)
                ref.task = parsed["task"]
                ref.extra.update(parsed)
        return refs

    def mappings(self):
        if self.config.get("streams"):
            return super().mappings()
        cfg, out = self.config, {}
        hands = cfg.get("hands", {"left": "robot0", "right": "robot1"})
        topics = cfg.get("topics") or {}
        for hand in cfg.get("hands_to_read") or self.hands():
            robot = hands[hand]
            pose, gripper = cfg.get("pose") or {}, cfg.get("gripper") or {}
            out[f"pose.{hand}"] = {"kind": "pose", "topic": topics.get("pose", "/{robot}/vio/eef_pose").format(robot=robot),
                "unit": pose.get("unit", "unknown"), "reference": pose.get("reference", "unknown"),
                "frame": pose.get("world_frame", "unknown"), **pose.get("mapping", {})}
            out[f"width.{hand}"] = {"kind": "signal", "topic": topics.get("gripper", "/{robot}/sensor/magnetic_encoder").format(robot=robot),
                "unit": gripper.get("unit", "unknown"), "value_field": "value", "names": ["gripper.width"],
                "scale": gripper.get("scale", 1), "offset": gripper.get("offset", 0)}
            out[f"image.{hand}"] = {"kind": "image", "topic": topics.get("image", "/{robot}/sensor/camera0/compressed").format(robot=robot),
                "codec": (cfg.get("camera") or {}).get("codec", "h264")}
            if (cfg.get("camera") or {}).get("decoder"):
                out[f"image.{hand}"]["decoder"] = cfg["camera"]["decoder"]
            if cfg.get("read_imu"):
                out[f"gyro.{hand}"] = {"kind": "signal", "topic": topics.get("imu", "/{robot}/sensor/imu").format(robot=robot),
                    "value_fields": ["angular_velocity." + x for x in "xyz"], "unit": cfg.get("imu_unit", "unknown"), "required": False}
        return out

    def hands(self) -> list[str]:
        """The hands this source uses, in state/action order (default: both)."""
        stale = [k for k in REMOVED_KEYS if k in self.config]
        if stale:
            raise ValueError(f"RealOmni now uses both hands (use_hands); remove {stale} from the source config")
        hands = source_hands({"hands": {"left": "robot0", "right": "robot1"}, **self.config})
        known = set(self.config.get("hands", {"left": "robot0", "right": "robot1"}))
        unknown = [h for h in hands if h not in known and not self.config.get("streams")]
        if unknown:
            raise ValueError(f"use_hands names hands without a device in `hands`: {unknown}")
        return hands

    def normalize(self, ref: RecordingRef):
        hands = self.hands()
        rec = super().normalize(ref)
        duplicate_policy = (self.config.get("timestamp") or {}).get("duplicate_policy")
        if duplicate_policy == "invalidate_group":
            invalidate_equal_timestamps(rec)
        elif duplicate_policy is not None:
            raise ValueError(f"Unknown RealOmni duplicate timestamp policy: {duplicate_policy}")
        rec.meta["hands"] = hands
        return rec
