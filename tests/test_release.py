import pytest

from umi2robot.pipeline.release import (ReleaseRow, effective_hours_by_task, evidence_level, make_segment_id,
                                          read_manifest, training_episodes, write_manifest)
from umi2robot.qc.core import load_thresholds

RULES = {"L0": "qc-0.2+a", "L1": "qc-0.2+a", "L2": "qc-0.2+a"}
PURPOSE = "realomni_round1"


def row(sid, ep, version="m1", included=True, task="t", **kw):
    base = dict(segment_id=sid, recording_id="r", source="realomni", source_file="f", device_version="V3", hand="right",
                task=task, t_start_ns=0, t_end_ns=1, duration_s=1800, purpose=PURPOSE, source_fp="src1", segment_fp="seg1",
                l0_verdict="pass", l0_rule_version=RULES["L0"], l0_input_fp="src1",
                l1_verdict="pass", l1_rule_version=RULES["L1"], l1_input_fp="seg1",
                l2_verdict="pass", l2_rule_version=RULES["L2"], l2_input_version=version,
                shard_id="s0", shard_episode=ep, merged_version=version, merged_episode=ep,
                evidence_items=["transform_math"], included=included)
    base.update(kw)
    return ReleaseRow(**base)


def test_segment_id_is_stable_and_specific():
    a = make_segment_id("realomni", "recording-a", "right", 0, 10)
    assert a == make_segment_id("realomni", "recording-a", "right", 0, 10)
    assert a != make_segment_id("realomni", "recording-a", "right", 0, 11)
    assert a != make_segment_id("realomni", "recording-b", "right", 0, 10)   # same file, other episode


def test_roundtrip_and_happy_path(tmp_path):
    rows = [row("a", 0, session_key="chunk:t/0001", session_method="chunk", scene="kitchen", task_family="t", chunk="0001"),
            row("b", 1), row("c", 2, included=False)]
    write_manifest(rows, str(tmp_path / "m.parquet"))
    back = read_manifest(str(tmp_path / "m.parquet"))
    assert back[0].evidence_items == ["transform_math"]
    assert (back[0].session_key, back[0].scene, back[0].chunk) == ("chunk:t/0001", "kitchen", "0001")   # v0.3 会话字段
    assert training_episodes(back, "m1", PURPOSE, RULES) == [0, 1]


@pytest.mark.parametrize("change", [
    dict(l0_verdict="fail"),                         # 第二轮评审反例：L0 不通过
    dict(l1_rule_version="qc-0.1+old"),              # 第二轮评审反例：旧规则版本
    dict(l2_verdict="incomplete"),
    dict(purpose="other_purpose"),
    dict(l1_input_fp="seg0"),                        # L1 查的是旧片段
    dict(l0_input_fp="src0"),                        # L0 查的是旧源文件
    dict(l2_input_version="m0"),                     # L2 查的是旧合并库
    dict(merged_version="m0", l2_input_version="m0"),
    dict(merged_episode=-1),
])
def test_release_rejects_unreleased_or_stale_rows(change):
    with pytest.raises(ValueError):
        training_episodes([row("a", 0, **change)], "m1", PURPOSE, RULES)


def test_duplicates_rejected(tmp_path):
    with pytest.raises(ValueError):
        write_manifest([row("a", 0), row("a", 1)], str(tmp_path / "dup.parquet"))
    with pytest.raises(ValueError):
        training_episodes([row("a", 0), row("b", 0)], "m1", PURPOSE, RULES)


def test_evidence_level_only_upgrades_what_is_covered():
    req = load_thresholds()["evidence"]
    sem = ["transform_math", "tcp_params:V3", "reference_point:realomni", "clock_relation:realomni",
           "image_width_sync:realomni", "opening_range:realomni", "hand_frames:realomni"]
    assert evidence_level(["transform_math"], "V3", "realomni", req) == "format"
    assert evidence_level(sem[:-1], "V3", "realomni", req) == "format"            # 开口范围的依据也是语义的一部分
    assert evidence_level(sem, "V3", "realomni", req) == "semantics"
    assert evidence_level(sem, "V4", "realomni", req) == "format"                  # V3 的参数不能让 V4 升级
    assert evidence_level(sem + ["scale_error:V3", "pose_sync_error:V3"], "V3", "realomni", req) == "accuracy"


def test_effective_hours_by_task():
    rows = [row("a", 0, task="x"), row("b", 1, task="x"), row("c", 2, task="y", included=False)]
    assert effective_hours_by_task(rows) == {"x": 1.0}



def test_combined_release_preserves_parent_policies():
    policies = {"purpose": "combined", "L2": "mixed-l2", "by_device": {
        "V3": {"purpose": "recovered", "L0": "v3-l0", "L1": "v3-l1"},
        "V4": {"purpose": PURPOSE, "L0": RULES["L0"], "L1": RULES["L1"]},
    }}
    v3 = row("v3", 0, purpose="recovered", l0_rule_version="v3-l0",
             l1_rule_version="v3-l1", l2_rule_version="mixed-l2")
    v4 = row("v4", 1, device_version="V4", l2_rule_version="mixed-l2")
    assert training_episodes([v3, v4], "m1", "combined", policies) == [0, 1]
    with pytest.raises(ValueError):
        training_episodes([v3, v4], "m1", PURPOSE, policies)
    v3.device_version = "V4"
    with pytest.raises(ValueError):
        training_episodes([v3, v4], "m1", "combined", policies)
