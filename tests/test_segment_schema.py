import numpy as np
import pytest

from umi2robot.geometry.rotations import quat_xyzw_to_rotmat
from umi2robot.schema.segment import AlignedSegment, read_segment, write_segment
from umi2robot.training.views import make_state_action

LIMITS = dict(max_image_offset_ns=16_700_000, max_pose_span_ns=50_000_000, max_width_span_ns=30_000_000)


def make_seg(n=91):
    R = quat_xyzw_to_rotmat(np.tile([0, 0, 0, 1.0], (n, 1)))
    state, action, keep = make_state_action(np.zeros((n, 3)), R, np.full(n, 0.05))
    m = len(keep)
    t = (np.arange(m, dtype=np.int64) * 1_000_000_000) // 30
    return AlignedSegment(segment_id="abc", t_ns=t, fps=30, state=state, action=action,
                          image_ref=np.arange(m, dtype=np.int64), image_offset_ns=np.zeros(m, np.int64),
                          pose_span_ns=np.full(m, 33_333_333), width_span_ns=np.full(m, 12_500_000), task="t",
                          source={"recording_id": "r", "source_file": "f", "hand": "right", "t_start_ns": 0, "t_end_ns": 1},
                          versions={"adapter": "a", "prepare": "p", "view": "v", "tcp_model": "V3", "correction": "none"})


def test_good_segment_roundtrip(tmp_path):
    seg = make_seg()
    assert seg.validate(**LIMITS) == []
    write_segment(seg, str(tmp_path / "s"), **LIMITS)
    back = read_segment(str(tmp_path / "s"))
    assert back.validate(**LIMITS) == [] and np.allclose(back.state, seg.state)


def check(mutate, tag):
    seg = make_seg()
    mutate(seg)
    errs = seg.validate(**LIMITS)
    assert any(e.startswith(tag) for e in errs), errs


def test_each_l1_rule():
    check(lambda s: s.state.__setitem__((5, 0), np.nan), "l1_values")
    check(lambda s: s.action.__setitem__((5, slice(3, 6)), [2.0, 0, 0]), "l1_values")
    check(lambda s: s.image_ref.__setitem__(7, -1), "l1_image_refs")
    check(lambda s: s.image_offset_ns.__setitem__(7, 20_000_000), "l1_image_refs")
    check(lambda s: s.pose_span_ns.__setitem__(9, 200_000_000), "l1_interp_span")
    check(lambda s: s.t_ns.__setitem__(10, s.t_ns[10] + 5_000_000), "l1_grid")
    check(lambda s: s.source.pop("hand"), "l1_provenance")


def test_short_segment_rejected():
    seg = make_seg(n=31)                                   # 30 帧，约 1 秒
    assert any(e.startswith("l1_min_length") for e in seg.validate(**LIMITS))


# 第二轮评审反例：整数字段里的 NaN 过去能通过校验，写盘时还会被强转成整数


@pytest.mark.parametrize("field", ["image_ref", "image_offset_ns", "pose_span_ns", "width_span_ns", "t_ns"])
def test_nan_in_integer_fields_is_rejected_before_writing(tmp_path, field):
    seg = make_seg()
    arr = getattr(seg, field).astype(float)
    arr[3] = np.nan
    setattr(seg, field, arr)
    errs = seg.validate(**LIMITS)
    assert errs and "整数" in errs[0]
    with pytest.raises(ValueError):
        write_segment(seg, str(tmp_path / "s"), **LIMITS)
    assert not (tmp_path / "s").exists()


def test_source_time_range_must_be_integer_and_ordered():
    seg = make_seg()
    seg.source["t_start_ns"], seg.source["t_end_ns"] = 10, 5
    assert any(e.startswith("l1_provenance") for e in seg.validate(**LIMITS))


def command_seg():
    seg = make_seg()
    n = len(seg.t_ns)
    seg.source.update(action_kind="command_target", command_time_tolerance_ns=1_000)
    seg.target_ref, seg.target_width_ref = np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64)
    seg.target_age_ns = np.zeros(n, np.int64)
    return seg


def test_command_rows_and_hold_age_are_persisted_and_checked(tmp_path):
    limits = {**LIMITS, "max_command_age_ns": 1_000_000}
    seg = command_seg()
    assert seg.validate(**limits) == []
    write_segment(seg, str(tmp_path / "s"), **limits)
    back = read_segment(str(tmp_path / "s"))
    assert back.validate(**limits) == [] and np.array_equal(back.target_ref, seg.target_ref)
    seg.target_age_ns[5] = 33_333_333                      # the previous row's command was held
    assert any(e.startswith("l1_interp_span") for e in seg.validate(**limits))
    seg = command_seg()
    seg.target_ref = None
    assert any(e.startswith("l1_provenance") for e in seg.validate(**limits))
