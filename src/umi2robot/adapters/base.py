"""适配层接口（v0.3）。每个数据源一个适配层，输出第一层中间数据：规范化记录。
A 是 RealOmni，B 是自研设备，C 是现有 SO-101 真机库。

适配层只做本数据源特有的事：读原始文件、换单位、写明时间戳含义与时钟、标出无效区间和逐样本有效位、
给出按设备版本的 TCP 模型、提供按帧编号取帧的方法。不做对齐、插值、切段，这些在 convert.prepare 里统一做。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Iterator

import numpy as np

from ..schema.normalized import NormalizedRecording
from ..pipeline.state import fingerprint


@dataclass
class RecordingRef:
    path: str                       # 源文件
    source: str                     # "realomni" | "determ" | "so101"
    task: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def pipeline_id(self) -> str:
        published = self.extra.get("published_recording_id")
        if published:
            if not isinstance(published, str) or not re.fullmatch(r"[0-9a-f]{20}", published):
                raise ValueError(f"Invalid published_recording_id: {published!r}")
            return published
        # Distinguish episodes in one dataset directory while ignoring mutable session assignments.
        identity = {k: self.extra[k] for k in ("episode_index", "recording_id") if k in self.extra}
        return fingerprint(self.source, str(Path(self.path).resolve()), identity)


class FrameSource(ABC):
    """按帧编号流式取帧。转换器只通过它取图，不需要知道数据源的话题和消息结构。"""

    @abstractmethod
    def frames(self, frame_index: np.ndarray, size: tuple[int, int]) -> Iterator[np.ndarray]:
        """按给定 display 帧编号（非递减，可重复）产出缩放后的 RGB uint8 图像。"""


class LocatorFrameSource(FrameSource):
    """Serializable locator-backed video source, reopening its input for each call."""
    def __init__(self, locator: dict):
        self.locator = dict(locator)

    def frames(self, frame_index, size=(400, 324)):
        from ..io.video import decoded_mcap_frames, decoded_file_frames, select_frames
        loc = self.locator
        if loc["type"] == "mcap_topic":
            decoded = decoded_mcap_frames(loc["file"], loc["topic"], loc.get("codec", "h264"), loc.get("data_field", "data"),
                                          loc.get("decoder"))
        elif loc["type"] == "video_file":
            decoded = decoded_file_frames(loc["file"], loc.get("video_stream", 0))
        elif loc["type"] == "image_files":
            def images():
                import av
                for path in loc["files"]:
                    with av.open(path) as c:
                        yield next(c.decode(video=0))
            decoded = images()
        else:
            raise ValueError(f"Unsupported image locator {loc.get('type')!r}")
        try:
            yield from select_frames(decoded, frame_index, size)
        finally:
            close = getattr(decoded, "close", None)
            if close:
                close()


class Adapter(ABC):
    name: str = ""
    version: str = "0.2"

    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def list_recordings(self, root: str, manifest: str | None = None) -> list[RecordingRef]:
        """列出要处理的源文件。有清单时按清单顺序。"""

    @abstractmethod
    def normalize(self, ref: RecordingRef) -> NormalizedRecording:
        """流式读出各数据流，保留各自的时间轴。局部问题写成无效区间，不丢弃整份文件。"""

    @abstractmethod
    def open_frames(self, rec: NormalizedRecording, stream: str) -> FrameSource:
        """为某路图像返回取帧器。"""
