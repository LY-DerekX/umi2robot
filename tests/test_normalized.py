import numpy as np
import pytest

from umi2robot.schema.normalized import (META_REQUIRED, ImageStream, NormalizedRecording, PoseStream, SignalStream,
                                           TimeAxis, read_normalized, write_normalized)


def make_rec():
    n_pose, n_enc, n_img = 60, 160, 60
    pose_t = np.arange(n_pose, dtype=np.int64) * 33_333_333
    enc_t = np.arange(n_enc, dtype=np.int64) * 12_500_000          # 80 Hz，保留自己的时间轴
    img_t = np.arange(n_img, dtype=np.int64) * 33_366_700
    clock = "realomni:robot1"
    return NormalizedRecording(
        recording_id="rec1",
        streams={
            "pose.right": PoseStream(TimeAxis(pose_t, "header", clock), np.zeros((n_pose, 3)),
                                     np.tile(np.eye(3), (n_pose, 1, 1)), np.ones(n_pose, bool),
                                     reference="camera0_optical_center", frame="realomni_world"),
            "width.right": SignalStream(TimeAxis(enc_t, "header", clock), np.full(n_enc, 0.05), np.ones(n_enc, bool),
                                        unit="m", names=["gripper.width"], raw=np.arange(n_enc)),
            "image.right": ImageStream(TimeAxis(img_t, "exposure", clock), np.arange(n_img, dtype=np.int64),
                                       np.ones(n_img, bool), {"type": "mcap_topic", "file": "a.mcap",
                                                              "topic": "/robot1/sensor/camera0/compressed"},
                                       log_time_ns=img_t + 5_000_000, width=1600, height=1296, codec="h264"),
        },
        clocks={clock: {"description": "夹爪设备时钟"}},
        invalid_intervals=[{"stream": "pose.right", "t0_ns": 0, "t1_ns": 1, "reason": "test"}],
        tcp_model={"V3": {"translation_m": [0, 0, 0.1]}},
        meta={**{k: "x" for k in META_REQUIRED}, "session_method": "chunk"},
    )


def test_roundtrip_keeps_separate_time_axes(tmp_path):
    rec = make_rec()
    write_normalized(rec, str(tmp_path / "r"))
    back = read_normalized(str(tmp_path / "r"))
    assert len(back.streams["width.right"].axis.t_ns) == 160 and len(back.streams["pose.right"].axis.t_ns) == 60
    assert back.streams["image.right"].axis.semantics == "exposure"
    assert np.array_equal(back.streams["image.right"].log_time_ns, rec.streams["image.right"].log_time_ns)
    assert np.array_equal(back.streams["width.right"].raw, rec.streams["width.right"].raw)
    assert back.validate() == []


def test_invalid_samples_may_hold_nan_but_valid_ones_may_not():
    rec = make_rec()
    pose = rec.streams["pose.right"]
    pose.rot[3] = np.nan
    pose.valid[3] = False
    assert rec.validate() == []                                    # 无效样本里的 NaN 允许
    pose.valid[3] = True
    assert any("合法旋转" in e for e in rec.validate())


def test_reflection_undefined_clock_and_unknown_semantics_are_caught(tmp_path):
    rec = make_rec()
    rec.streams["pose.right"].rot[0] = np.diag([1.0, 1.0, -1.0])
    rec.streams["width.right"].axis.clock = "other"
    rec.streams["image.right"].axis.semantics = "whenever"
    errs = rec.validate()
    assert any("合法旋转" in e for e in errs) and any("时钟" in e for e in errs) and any("含义" in e for e in errs)
    with pytest.raises(ValueError):
        write_normalized(rec, str(tmp_path / "bad"))


# 第二轮评审反例：无效区间缺起止时刻、有效位是带 NaN 的浮点数，过去都能通过
def test_interval_needs_integer_endpoints():
    rec = make_rec()
    rec.invalid_intervals = [{"stream": "pose.right", "reason": "gap"}]
    assert any("无效区间" in e for e in rec.validate())
    rec.invalid_intervals = [{"stream": "pose.right", "t0_ns": 5.0, "t1_ns": 9, "reason": "gap"}]
    assert any("无效区间" in e for e in rec.validate())


def test_valid_flags_and_frame_index_are_not_coerced():
    rec = make_rec()
    v = rec.streams["pose.right"].valid.astype(float)
    v[2] = np.nan                                                  # 强转成布尔会变成 True
    rec.streams["pose.right"].valid = v
    rec.streams["image.right"].frame_index = rec.streams["image.right"].frame_index.astype(float)
    errs = rec.validate()
    assert any("布尔" in e for e in errs) and any("帧编号" in e for e in errs)


# v0.3：会话键是切分的依据，来源和取值都要合法
def test_session_fields_are_required_and_checked():
    rec = make_rec()
    rec.meta["session_method"] = "guess"
    rec.meta["session_key"] = ""
    errs = rec.validate()
    assert any("会话键来源" in e for e in errs) and any("会话键必须" in e for e in errs)
    del rec.meta["chunk"]
    assert any("chunk" in e for e in rec.validate())
