"""Optional NVDEC decoding must reproduce the software decoder's frames exactly."""
from fractions import Fraction

import numpy as np
import pytest

from umi2robot.io.video import PacketDecoder


def h264_access_units(n=24, size=(160, 128)):
    """Annex-B access units of a moving gradient, one per frame, keyframe first."""
    import av
    ctx = av.CodecContext.create("libx264", "w")
    ctx.width, ctx.height, ctx.pix_fmt = size[0], size[1], "yuv420p"
    ctx.time_base, ctx.framerate = Fraction(1, 30), Fraction(30, 1)
    ctx.options = {"g": "6", "bf": "0", "tune": "zerolatency"}
    yy, xx = np.mgrid[0:size[1], 0:size[0]]
    units = []
    for i in range(n):
        rgb = np.stack([(xx * 2 + i * 5) % 256, (yy * 2 + i * 3) % 256, (xx + yy + i * 7) % 256], -1).astype(np.uint8)
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p")
        frame.pts = i
        units += [bytes(p) for p in ctx.encode(frame)]
    units += [bytes(p) for p in ctx.encode(None)]
    return units


def decode_all(units, decoder=None, size=(80, 64)):
    dec = PacketDecoder("h264", decoder)
    frames = []
    for i, data in enumerate(units):
        frames += dec.feed(data, {"message": i})
    frames += dec.finish()
    return [(f.source["message"], f.frame.reformat(width=size[0], height=size[1], format="rgb24").to_ndarray())
            for f in frames]


@pytest.mark.parametrize("codec,decoder", [("h264", "hevc_cuvid"), ("hevc", "h264_cuvid"), ("mjpeg", "h264_cuvid")])
def test_hardware_decoder_must_match_the_declared_codec(codec, decoder):
    with pytest.raises(ValueError, match="does not decode"):
        PacketDecoder(codec, decoder)


def test_nvdec_frames_and_message_mapping_equal_software_decoding():
    import av
    if "h264_cuvid" not in av.codecs_available:
        pytest.skip("FFmpeg build has no h264_cuvid")
    units = h264_access_units()
    software = decode_all(units)
    try:
        hardware = decode_all(units, "h264_cuvid")
    except ValueError as e:  # no NVIDIA device or driver on this machine
        pytest.skip(f"NVDEC unavailable: {e}")
    assert [m for m, _ in hardware] == [m for m, _ in software] == list(range(len(units)))
    for (_, a), (_, b) in zip(software, hardware):
        assert np.array_equal(a, b)
