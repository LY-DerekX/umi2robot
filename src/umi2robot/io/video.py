"""Streaming video with PTS provenance, reordering, decoder flush and no pixel cache.

MCAP messages must contain complete access units. Missing/duplicated PTS mapping
is an error; a packet ordinal is never silently substituted for a display frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from .mcap_stream import field, iter_messages


@dataclass
class DecodedFrame:
    frame: Any
    source: Any


# Optional NVIDIA hardware decoders (NVDEC). Frames come back to host memory and are
# converted/resized by the same swscale call as software frames, so RGB output is
# unchanged; only the bitstream decoding moves to the GPU.
HARDWARE_DECODERS = {"h264": "h264_cuvid", "hevc": "hevc_cuvid"}


class PacketDecoder:
    def __init__(self, codec="h264", decoder=None):
        import av
        codec = {"h265": "hevc", "jpeg": "mjpeg", "jpg": "mjpeg"}.get(codec.lower(), codec.lower())
        if codec not in ("h264", "hevc", "mjpeg", "png"):
            raise ValueError(f"Unsupported explicitly declared codec: {codec}")
        if decoder is not None and decoder != HARDWARE_DECODERS.get(codec):
            raise ValueError(f"Decoder {decoder!r} does not decode {codec!r}; "
                             f"supported: {HARDWARE_DECODERS.get(codec) or 'software only'}")
        self.decoder_name = decoder or codec
        self.codec = av.CodecContext.create(self.decoder_name, "r")
        self.pending, self.next_token, self.closed = {}, 0, False
        self.codec_name, self.started, self.skipped_prefix = codec, codec not in ("h264", "hevc"), 0

    def _frames(self, frames):
        out = []
        for frame in frames:
            token = frame.pts
            if token is None or token not in self.pending:
                raise ValueError("Cannot prove one access-unit per display frame: missing or repeated PTS")
            out.append(DecodedFrame(frame, self.pending.pop(token)))
        return out

    def feed(self, data: bytes, source):
        import av
        if self.closed:
            raise ValueError("Decoder already flushed")
        token = self.next_token
        self.next_token += 1
        if not self.started:
            import re
            nals = [n for n in re.split(b"\x00\x00\x00?\x01", data) if n]
            types = {(n[0] & 31) if self.codec_name == "h264" else ((n[0] >> 1) & 63) for n in nals}
            key = (5 in types) if self.codec_name == "h264" else bool(types & {19, 20})
            if not key:
                self.skipped_prefix += 1
                return []
            self.started = True
        self.pending[token] = source
        pkt = av.Packet(data)
        pkt.pts, pkt.dts, pkt.time_base = token, None, Fraction(1, 1_000_000_000)
        try:
            out = self._frames(self.codec.decode(pkt))
        except Exception as e:
            raise ValueError(f"Video access unit {token} could not be decoded/mapped: {e}") from e
        if len(self.pending) > 256:
            raise ValueError("No bounded packet/frame mapping; check keyframes and packetization")
        return out

    def finish(self):
        if self.closed:
            return []
        self.closed = True
        if not self.started:
            raise ValueError("No independently decodable keyframe in the recording")
        frames = self._frames(self.codec.decode(None))
        if self.pending:
            raise ValueError(f"{len(self.pending)} video messages have no decoded frame after flush")
        return frames


def decoded_mcap_frames(path: str, topic: str, codec="h264", data_field="data", decoder=None):
    decoder = PacketDecoder(codec, decoder)
    for msg in iter_messages(path, [topic]):
        data = field(msg.msg, data_field)
        if not isinstance(data, bytes) or not data:
            raise ValueError(f"{topic}: missing image bytes in {data_field}")
        yield from decoder.feed(data, msg)
    yield from decoder.finish()


def select_frames(decoded, indices, size):
    """Nondecreasing display indices; repeated indices yield independent RGB arrays."""
    want = np.asarray(indices)
    if want.ndim != 1 or not np.issubdtype(want.dtype, np.integer) or np.any(want < 0):
        raise ValueError("Frame indices must be a nonnegative integer vector")
    if len(want) > 1 and np.any(want[1:] < want[:-1]):
        raise ValueError("Frame indices must be nondecreasing")
    if len(size) != 2 or any(not isinstance(v, int) or v <= 0 for v in size):
        raise ValueError("size must be (positive width, positive height)")
    if not len(want):
        return
    at = 0
    for i, value in enumerate(decoded):
        frame = value.frame if isinstance(value, DecodedFrame) else value
        if i < want[at]:
            continue
        rgb = frame.reformat(width=size[0], height=size[1], format="rgb24").to_ndarray()
        while at < len(want) and want[at] == i:
            yield rgb.copy()
            at += 1
        if at == len(want):
            return
    raise IndexError(f"Video ended before requested display frame {int(want[at])}")


def decoded_file_frames(path: str, video_stream=0):
    import av
    with av.open(path) as container:
        yield from container.decode(video=video_stream)

def decode_frames(path: str, topic: str, timestamps_ns, size=(400, 324)):
    """Legacy exact MCAP log-time selection; nearest matching belongs in prepare."""
    wanted = list(timestamps_ns)
    if any(b < a for a, b in zip(wanted, wanted[1:])):
        raise ValueError("Requested timestamps must be nondecreasing")
    k = 0
    if not wanted:
        return
    for decoded in decoded_mcap_frames(path, topic):
        t = decoded.source.log_time_ns
        if t < wanted[k]:
            continue
        if t > wanted[k]:
            raise KeyError(f"No display frame for log timestamp {wanted[k]}")
        rgb = decoded.frame.reformat(width=size[0], height=size[1], format="rgb24").to_ndarray()
        while k < len(wanted) and wanted[k] == t:
            yield rgb.copy()
            k += 1
        if k == len(wanted):
            return
    raise KeyError(f"No display frame for log timestamp {wanted[k]}")
