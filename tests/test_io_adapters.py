"""Small generated fixtures exercise real MCAP/protobuf/video paths, no downloads."""
from fractions import Fraction
import json

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from umi2robot.adapters.base import LocatorFrameSource, RecordingRef
from umi2robot.adapters.determ import DetermAdapter
from umi2robot.adapters.realomni import RealOmniAdapter
from umi2robot.adapters.so101 import SO101Adapter
from umi2robot.io.mcap_stream import iter_messages, summarize, timestamp_ns
from umi2robot.io.video import PacketDecoder, decoded_mcap_frames, select_frames
from umi2robot.schema.normalized import read_normalized, write_normalized


def proto():
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    fd = descriptor_pb2.FileDescriptorProto(name="audit.proto", package="audit", syntax="proto3")
    msg = fd.message_type.add(name="Record")
    fields = [("timestamp", 3), ("x", 1), ("y", 1), ("z", 1), ("qx", 1), ("qy", 1),
              ("qz", 1), ("qw", 1), ("value", 1), ("valid", 8), ("data", 12)]
    for i, (name, typ) in enumerate(fields, 1):
        msg.field.add(name=name, number=i, type=typ, label=1)
    pool = descriptor_pool.DescriptorPool(); pool.Add(fd)
    cls = message_factory.GetMessageClass(pool.FindMessageTypeByName("audit.Record"))
    return cls, descriptor_pb2.FileDescriptorSet(file=[fd]).SerializeToString()


def write_mcap(path, samples, indexed=True):
    from mcap.writer import Writer, CompressionType
    cls, schema = proto()
    with open(path, "wb") as f:
        w = Writer(f, compression=CompressionType.NONE, use_chunking=indexed, use_statistics=indexed,
                   repeat_channels=indexed, repeat_schemas=indexed)
        w.start(profile="protobuf")
        sid = w.register_schema("audit.Record", "protobuf", schema)
        channels = {}
        for i, (topic, log, data) in enumerate(samples):
            if topic not in channels:
                channels[topic] = w.register_channel(topic, "protobuf", sid)
            msg = cls(**data)
            w.add_message(channels[topic], int(log), msg.SerializeToString(), publish_time=int(log), sequence=i)
        w.finish()


def png(i):
    c = av.CodecContext.create("png", "w")
    c.width, c.height, c.pix_fmt, c.time_base = 32, 24, "rgb24", Fraction(1, 30)
    frame = av.VideoFrame.from_ndarray(np.full((24, 32, 3), i * 30, np.uint8), format="rgb24")
    return bytes((c.encode(frame) + c.encode(None))[0])


def config():
    return {"device_version": "V3",
            "timestamp": {"field": "timestamp", "unit": "ns", "semantics": "header", "clock": "fixture",
                          "verified": True, "basis": "generated fixture"},
            "tcp_model": {"version": "fixture", "translation_m": [0, 0, .1], "rotation_xyzw": [0, 0, 0, 1]},
            "streams": {
                "pose.right": {"kind": "pose", "topic": "/pose", "unit": "m", "frame": "world", "reference": "camera0_optical_center",
                               "position_fields": ["x", "y", "z"], "quaternion_fields": ["qx", "qy", "qz", "qw"], "valid_field": "valid"},
                "width.right": {"kind": "signal", "topic": "/width", "unit": "m", "value_field": "value"},
                "image.right": {"kind": "image", "topic": "/image", "codec": "png"}}}


def test_dynamic_decoder_storage_order_and_exact_timestamp(tmp_path):
    p = tmp_path / "x.mcap"
    epoch = 1_769_331_918_051_782_001
    write_mcap(p, [("/pose", 20, {"timestamp": epoch}), ("/pose", 10, {"timestamp": epoch + 1})], indexed=False)
    got = list(iter_messages(str(p)))
    assert [x.log_time_ns for x in got] == [20, 10]
    assert got[0].msg.timestamp == epoch and got[0].header_time_ns is None
    assert timestamp_ns(str(epoch), "ns") == epoch
    assert timestamp_ns(1 / 30, "s") == 33_333_333
    with pytest.raises(ValueError): timestamp_ns(epoch)
    s = summarize(str(p), sample_messages=1)
    assert s["samples"]["/pose"]["log_time_ns"] == 20
    assert s["timestamp_semantics_verified"] is False


def test_adapter_independent_streams_invalid_marker_roundtrip_and_frames(tmp_path):
    p = tmp_path / "x.mcap"
    samples = []
    for i in range(6):
        t = i * 10_000_000
        samples.append(("/width", t, {"timestamp": t, "value": .02 + i * .001}))
        if i % 2 == 0:
            samples.extend([("/pose", t, {"timestamp": t, "x": i, "qw": 1, "valid": i != 2}),
                            ("/image", t, {"timestamp": t, "data": png(i)})])
    write_mcap(p, samples)
    a = DetermAdapter(config())
    r = a.normalize(RecordingRef(str(p), "determ", "t"))
    assert r.validate() == [] and r.meta["unresolved"] == []
    assert len(r.streams["width.right"].axis.t_ns) == 6
    assert r.streams["pose.right"].valid.tolist() == [True, False, True]
    assert len(r.invalid_intervals) == 1
    write_normalized(r, str(tmp_path / "norm"))
    back = read_normalized(str(tmp_path / "norm"))
    assert back.streams["pose.right"].axis.source["verified"] is True
    frames = list(a.open_frames(back, "image.right").frames(np.array([0, 0, 2]), (16, 12)))
    assert len(frames) == 3 and frames[0].shape == (12, 16, 3)
    assert np.array_equal(frames[0], frames[1]) and not np.array_equal(frames[0], frames[2])
    with pytest.raises(ValueError): list(a.open_frames(back, "image.right").frames(np.array([2, 1]), (16, 12)))
    with pytest.raises(IndexError): list(a.open_frames(back, "image.right").frames(np.array([3]), (16, 12)))


def test_vector_signal_raw_readings_roundtrip_through_normalized_storage(tmp_path):
    # A three-axis signal (e.g. read_imu) passed validation and then failed to serialize its N x 3 raw readings.
    p = tmp_path / "x.mcap"
    samples = []
    for i in range(6):
        t = i * 10_000_000
        samples += [("/width", t, {"timestamp": t, "value": .02 + i * .001}),
                    ("/gyro", t, {"timestamp": t, "x": i, "y": -i, "z": .5 * i})]
        if i % 2 == 0:
            samples += [("/pose", t, {"timestamp": t, "x": i, "qw": 1, "valid": True}),
                        ("/image", t, {"timestamp": t, "data": png(i)})]
    write_mcap(p, samples)
    cfg = config()
    cfg["streams"]["gyro.right"] = {"kind": "signal", "topic": "/gyro", "unit": "rad/s", "value_fields": ["x", "y", "z"], "scale": 2.0}
    r = DetermAdapter(cfg).normalize(RecordingRef(str(p), "determ", "t"))
    write_normalized(r, str(tmp_path / "norm"))
    gyro = read_normalized(str(tmp_path / "norm")).streams["gyro.right"]
    assert gyro.value.shape == gyro.raw.shape == (6, 3)
    assert np.allclose(gyro.value[:, 1], -2 * np.arange(6)) and np.allclose(gyro.raw[:, 2], .5 * np.arange(6))


def test_unknown_time_and_tcp_stay_unresolved(tmp_path):
    p = tmp_path / "x.mcap"
    write_mcap(p, [("/pose", 42, {"timestamp": 42, "qw": 1, "valid": True})])
    cfg = config(); cfg.pop("timestamp"); cfg.pop("tcp_model"); cfg.pop("device_version")
    a = RealOmniAdapter(cfg)
    r = a.normalize(RecordingRef(str(p), "realomni"))
    assert r.tcp_model == {} and r.meta["device_version"] == "unknown"
    assert r.streams["pose.right"].axis.semantics == "unknown"
    assert any("timestamp" in e for e in r.meta["unresolved"])
    assert any("tcp_model" in e for e in r.meta["unresolved"])


def test_missing_middle_timestamp_cannot_be_reverified_by_last_message(monkeypatch):
    from types import SimpleNamespace
    import umi2robot.adapters.mcap as mod
    rows = [SimpleNamespace(topic="/pose", log_time_ns=i+1,
             msg={**({"timestamp": i+1} if i != 1 else {}), "qw": 1, "x": 0, "y": 0, "z": 0,
                  "qx": 0, "qy": 0, "qz": 0, "valid": True}) for i in range(3)]
    monkeypatch.setattr(mod, "iter_messages", lambda *args: iter(rows))
    cfg = config(); cfg["streams"] = {"pose.right": cfg["streams"]["pose.right"]}
    r = DetermAdapter(cfg).normalize(RecordingRef("fixture.mcap", "determ"))
    assert r.streams["pose.right"].axis.semantics == "unknown"
    assert r.streams["pose.right"].axis.source["verified"] is False
    assert any("mixed timestamp" in x for x in r.meta["unresolved"])


@pytest.mark.parametrize("key", ["require_independent_right_hand", "require_right_hand_independent",
                                 "right_hand_filter", "use_hand"])
def test_removed_right_hand_keys_fail_fast(tmp_path, key):
    # The right-hand independence gate is gone; an old config must not run with a changed meaning.
    p = tmp_path / "x.mcap"
    write_mcap(p, [("/pose", 1, {"timestamp": 1, "qw": 1, "valid": True})])
    cfg = config(); cfg[key] = "right" if key == "use_hand" else True
    with pytest.raises(ValueError, match="use_hands"):
        RealOmniAdapter(cfg).normalize(RecordingRef(str(p), "realomni"))


@pytest.mark.parametrize("streams, expected", [(["pose.right"], ["right"]), (["pose.left"], ["left"]),
                                               (["pose.right", "pose.left"], ["left", "right"])])
def test_recorded_hands_follow_the_source_and_keep_the_pipeline_id(tmp_path, streams, expected):
    p = tmp_path / "x.mcap"
    write_mcap(p, [("/pose", 1, {"timestamp": 1, "qw": 1, "valid": True})])
    cfg = config()
    cfg["streams"] = {n: dict(cfg["streams"]["pose.right"]) for n in streams}
    rec = RealOmniAdapter(cfg).normalize(RecordingRef(str(p), "realomni", extra={"_pipeline_recording_id": "published-recording-id"}))
    assert rec.recording_id == "published-recording-id"
    assert rec.meta["hands"] == expected                 # state/action blocks follow this order: left, then right


def test_h264_reordered_pts_flush_and_missing_keyframe_prefix(tmp_path):
    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height, enc.pix_fmt = 32, 24, "yuv420p"
    enc.time_base, enc.framerate, enc.gop_size, enc.max_b_frames = Fraction(1, 30), Fraction(30, 1), 6, 2
    packets = []
    for i in range(15):
        f = av.VideoFrame.from_ndarray(np.full((24, 32, 3), 10 + 10 * i, np.uint8), format="rgb24")
        f.pts = i
        packets.extend(enc.encode(f))
    packets.extend(enc.encode(None))
    p = tmp_path / "video.mcap"
    write_mcap(p, [("/v", i, {"timestamp": int(pkt.pts), "data": bytes(pkt)}) for i, pkt in enumerate(packets)])
    frames = list(decoded_mcap_frames(str(p), "/v"))
    assert len(frames) == 15
    assert [f.source.msg.timestamp for f in frames] == list(range(15))
    # A file split in the middle of a GOP waits for the next independent frame.
    p2 = tmp_path / "cut.mcap"
    write_mcap(p2, [("/v", i, {"timestamp": int(pkt.pts), "data": bytes(pkt)}) for i, pkt in enumerate(packets[1:])])
    cut = list(decoded_mcap_frames(str(p2), "/v"))
    next_key_pts = next(int(pkt.pts) for pkt in packets[1:] if pkt.is_keyframe)
    assert cut and cut[0].source.msg.timestamp == next_key_pts
    assert cut[-1].source.msg.timestamp == 14


def test_manifest_skips_non_mcap_and_prevents_path_escape(tmp_path):
    m = tmp_path / "m.csv"
    m.write_text("path,size_bytes\nREADME.md,1\nT/0001/a.mcap,1\n")
    refs = RealOmniAdapter({}).list_recordings(str(tmp_path), str(m))
    assert len(refs) == 1 and refs[0].extra["chunk"] == "0001"
    m.write_text("path,size_bytes\n../escape.mcap,1\n")
    with pytest.raises(ValueError): RealOmniAdapter({}).list_recordings(str(tmp_path), str(m))


def test_determ_manifest_preserves_explicit_task_and_template_contract(tmp_path):
    from umi2robot.configuration import config_path, read_yaml
    m = tmp_path / "m.csv"
    m.write_text("path,size_bytes,task,chunk\n001/a.mcap,1,pick,reviewed_group_1\n")
    cfg = read_yaml(config_path("sources/determ_v1.yaml"))
    a = DetermAdapter(cfg)
    refs = a.list_recordings(str(tmp_path), str(m))
    assert refs[0].task == "pick" and refs[0].extra["chunk"] == "reviewed_group_1"
    assert a.mappings()["pose.right"]["valid_field"]
    assert cfg["timestamp"]["verified"] is False
    conv, qc = (read_yaml(config_path(p)) for p in ("convert/so101.yaml", "qc/so101.yaml"))
    assert conv["view"]["action"] == "command_target"
    assert conv["view"]["command_offset_frames"] == 0
    assert conv["interpolation"]["width_max_span_ms"] == qc["thresholds"]["L1"]["interp_span"]["width_max_ms"] == 40


class FakeRobot:
    class Gripper:
        def to_width(self, raw): return np.asarray(raw, float) / 1000
    gripper = Gripper()
    def joints_to_tcp(self, q, width_m=None):
        assert width_m is not None
        return np.asarray(q)[:, :3] / 1000, np.tile(np.eye(3), (len(q), 1, 1))


def test_so101_nonfinite_raw_samples_are_invalid_before_calibration():
    from umi2robot.adapters.so101 import joints_to_streams
    q = np.zeros((3, 5)); q[1, 0] = np.nan
    raw = np.array([30., 30., np.inf])
    s = joints_to_streams(np.arange(3, dtype=np.int64), q, raw, FakeRobot(), "fixture",
                         target_q=np.zeros((3, 5)), target_gripper_raw=np.array([30., 30., 30.]))
    assert s["pose.right"].valid.tolist() == [True, False, False]
    assert s["width.right"].valid.tolist() == [True, True, False]
    assert np.isnan(s["width.right"].value[-1])
    assert s["target_pose.right"].valid.all()  # measured and commanded samples are distinct
    with pytest.raises(ValueError, match="integer nanoseconds"):
        joints_to_streams(np.arange(3, dtype=float), q, raw, FakeRobot(), "fixture")
    with pytest.raises(ValueError, match="boolean mask"):
        joints_to_streams(np.arange(3, dtype=np.int64), q, raw, FakeRobot(), "fixture", valid=np.ones(3))


@pytest.mark.parametrize("version", [2, 3])
def test_so101_v2_v3_import_preserves_command_and_derived_time(tmp_path, version):
    (tmp_path / "meta").mkdir()
    ep = 1
    em = {"episode_index": ep, "length": 3, "tasks": ["pick"]}
    if version == 2:
        info = {"fps": 30, "data_path": "data/{episode_index}.parquet", "video_path": "videos/{video_key}/{episode_index}.mp4"}
        (tmp_path / "meta/episodes.jsonl").write_text(json.dumps(em) + "\n")
        dp, vp, offset = tmp_path / "data/1.parquet", tmp_path / "videos/wrist/1.mp4", 0
    else:
        info = {"fps": 30, "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}
        em.update({"data/chunk_index": 0, "data/file_index": 0, "videos/wrist/chunk_index": 0,
                   "videos/wrist/file_index": 0, "videos/wrist/from_timestamp": .1})
        (tmp_path / "meta/episodes").mkdir()
        pq.write_table(pa.Table.from_pylist([em]), tmp_path / "meta/episodes/a.parquet")
        dp, vp, offset = tmp_path / "data/chunk-000/file-000.parquet", tmp_path / "videos/wrist/chunk-000/file-000.mp4", 3
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    dp.parent.mkdir(parents=True); vp.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{"episode_index": ep, "timestamp": i/30, "frame_index": i,
        "observation.state": [1., 2., 3., 4., 5., 30.], "action": [2., 3., 4., 5., 6., 40.]} for i in range(3)]), dp)
    with av.open(str(vp), "w") as c:
        s = c.add_stream("libx264", rate=30); s.width, s.height, s.pix_fmt = 32, 24, "yuv420p"
        for i in range(3 + offset):
            for pkt in s.encode(av.VideoFrame.from_ndarray(np.full((24, 32, 3), i * 20, np.uint8), format="rgb24")): c.mux(pkt)
        for pkt in s.encode(): c.mux(pkt)
    a = SO101Adapter({"robot_instance": FakeRobot(), "arm_indices": [0, 1, 2, 3, 4], "gripper_index": 5,
                      "camera": {"model": "pinhole", "K": [[10., 0., 16.], [0., 10., 12.], [0., 0., 1.]]},
                      "image_key": "wrist", "action_semantics": "joint_position_target"})
    ref = a.list_recordings(str(tmp_path))[0]
    r = a.normalize(ref)
    assert r.validate() == [] and r.meta["physical_timing_verified"] is False
    assert r.streams["pose.right"].axis.semantics == "frame_grid"
    assert np.allclose(r.streams["width.right"].value, .03)
    assert np.allclose(r.streams["target_width.right"].value, .04)
    assert r.meta["action_type"] == "command_target"
    assert r.camera["K"][0] == [10., 0., 16.]
    image = r.streams["image.right"]
    assert len(image.frame_index) == 3 and image.frame_index[0] == offset
    assert len(list(a.open_frames(r, "image.right").frames(image.frame_index, (16, 12)))) == 3


def test_realomni_equal_timestamps_quarantine_all_colliding_samples(tmp_path):
    from umi2robot.convert.prepare import prepare

    path = tmp_path / "collision.mcap"
    cfg = config()
    cfg["use_hands"] = ["right"]
    cfg["timestamp"]["duplicate_policy"] = "invalidate_group"
    # The middle three frames have distinct payloads, and share a Header time.
    seconds = [0, 1, 2, 3, 3, 3, 4, 5, 6, 7, 8]
    samples = []
    for i, sec in enumerate(seconds):
        stamp = sec * 1_000_000_000
        pixel = png(i % 8)
        samples.extend([("/pose", stamp, {"timestamp": stamp, "x": i * 0.001, "qw": 1, "valid": True}),
                        ("/width", stamp, {"timestamp": stamp, "value": 0.01 + i * 0.0001}),
                        ("/image", stamp, {"timestamp": stamp, "data": pixel})])
    write_mcap(path, samples)
    adapter = RealOmniAdapter(cfg)
    rec = adapter.normalize(RecordingRef(str(path), "realomni", "moving"))
    assert rec.validate() == []
    for cut in rec.invalid_intervals:
        assert (cut["source_row_first"], cut["source_row_last"]) == (3, 5)
        assert cut["reason"] == "ambiguous_duplicate_source_timestamp"
    assert {v["stream"] for v in rec.invalid_intervals} == {"pose.right", "width.right", "image.right"}
    write_normalized(rec, str(tmp_path / "normalized"))
    rec = read_normalized(str(tmp_path / "normalized"))
    img = rec.streams["image.right"]
    assert img.frame_index.tolist() == [0, 1, 2, 3, 6, 7, 8, 9, 10]
    assert not img.valid[3]
    assert np.array_equal(rec.streams["width.right"].value, rec.streams["width.right"].raw)
    actual = next(adapter.open_frames(rec, "image.right").frames(img.frame_index[4:5], (16, 12)))
    raw = [frame.frame.reformat(width=16, height=12, format="rgb24").to_ndarray()
           for frame in decoded_mcap_frames(str(path), "/image", "png")]
    assert np.array_equal(actual, raw[6])
    assert not np.array_equal(actual, raw[4])
    segments, _ = prepare(rec, {"fps": 1, "image": {"max_offset_ms": 1},
        "interpolation": {"pose_max_span_ms": 1100, "width_max_span_ms": 1100},
        "segmentation": {"gap_ms": 1100, "min_segment_s": 0}})
    assert len(segments) == 2
    assert segments[0].target_t_ns[-1] < 3_000_000_000 < segments[1].t_ns[0]
    used = np.concatenate([s.image_ref.reshape(-1) for s in segments])
    assert not np.isin(used, [3, 4, 5]).any()
    for seg in segments:
        np.testing.assert_array_equal(seg.action[:-1], seg.state[1:])
    # Explicitly verify the source-mapped pose on either side of the cut, including
    # the last future target, which has no observation row of its own.
    for seg in segments:
        expected_rows = np.interp(seg.target_t_ns, img.axis.t_ns, img.frame_index)
        np.testing.assert_allclose(seg.action[:, 0], expected_rows * 0.001, atol=1e-7)


def test_realomni_equal_timestamp_policy_rejects_backwards_time(tmp_path):
    path = tmp_path / "backwards.mcap"
    cfg = config()
    cfg["use_hands"] = ["right"]
    cfg["timestamp"]["duplicate_policy"] = "invalidate_group"
    write_mcap(path, [("/width", i, {"timestamp": t, "value": 0.01}) for i, t in enumerate([8, 8, 7])])
    with pytest.raises(ValueError, match="backward timestamp in source order"):
        RealOmniAdapter(cfg).normalize(RecordingRef(str(path), "realomni", "moving"))
