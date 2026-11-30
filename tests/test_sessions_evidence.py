import os

import pytest
import yaml

from umi2robot.adapters.realomni import parse_relpath
from umi2robot.pipeline.evidence import (EvidenceRecord, covered_items, expected_versions, item_status,
                                           level_from_registry, load_registry)
from umi2robot.pipeline.sessions import RecordingInfo, assign_sessions, read_sessions, write_sessions
from umi2robot.qc.core import load_thresholds

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCENES = ["bedroom", "kitchen", "living_room", "study"]
S = 1_000_000_000


# ---------------------------------------------------------------- RealOmni 路径
def test_three_directory_forms_seen_in_the_500gb():
    a = parse_relpath("[STAGE 3]/domestic_services/living_room/organization/organize_fruits/0006/52.mcap", SCENES)
    assert a["scene"] == "living_room" and a["chunk"] == "0006"
    assert a["task_family"] == "[STAGE 3]/domestic_services/organization/organize_fruits"
    b = parse_relpath("Organize_Clutter/drawer_to_place_items/00001/00143.mcap", SCENES)
    assert b == {"task": "Organize_Clutter/drawer_to_place_items", "task_family": "Organize_Clutter/drawer_to_place_items",
                 "scene": "", "chunk": "00001", "file": "00143.mcap"}
    c = parse_relpath("Clutter Tidy-Up [Stage2]/00009/00345.mcap", SCENES)
    assert c["task"] == "Clutter Tidy-Up [Stage2]" and c["chunk"] == "00009"


@pytest.mark.parametrize("bad", ["a/b.mcap", "task/notnum/x.mcap", "task/0001/x.bag", "x/kitchen/bedroom/t/0001/a.mcap"])
def test_unexpected_layouts_are_rejected(bad):
    with pytest.raises(ValueError):
        parse_relpath(bad, SCENES)


# ---------------------------------------------------------------- 会话键
def rec(i, task, chunk="0001", dev="", t=None, clock="unknown"):
    return RecordingInfo(recording_id=i, task=task, chunk=chunk, device_id=dev, t_start_ns=t, clock_domain=clock)


def test_without_device_id_falls_back_to_chunk():
    a = assign_sessions([rec("r1", "T", "0001"), rec("r2", "T", "0001"), rec("r3", "T", "0002")])
    assert a["r1"].session_key == a["r2"].session_key != a["r3"].session_key
    assert {x.session_method for x in a.values()} == {"chunk"}


def test_device_and_time_gap_define_sessions_across_tasks():
    recs = [rec("a", "T1", dev="D1", t=0, clock="unix"), rec("b", "T2", dev="D1", t=600 * S, clock="unix"),
            rec("c", "T1", dev="D1", t=5000 * S, clock="unix"), rec("d", "T1", dev="D2", t=100 * S, clock="unix")]
    a = assign_sessions(recs, gap_s=1800)
    assert a["a"].session_key == a["b"].session_key            # 同一设备 10 分钟内，跨任务也是同一会话
    assert a["c"].session_key != a["a"].session_key            # 间隔超过 30 分钟
    assert a["d"].session_key != a["a"].session_key            # 另一台设备
    assert {x.session_method for x in a.values()} == {"device_time"}


def test_one_untimed_recording_sends_the_whole_task_to_chunk():
    recs = [rec("a", "T", dev="D1", t=0, clock="unix"), rec("b", "T", dev="", t=10 * S, clock="unix"),
            rec("c", "T", dev="D1", t=20 * S, clock="device")]
    assert {x.session_method for x in assign_sessions(recs).values()} == {"chunk"}


def test_duplicates_and_missing_chunk_are_errors():
    with pytest.raises(ValueError):
        assign_sessions([rec("a", "T"), rec("a", "T")])
    with pytest.raises(ValueError):
        assign_sessions([rec("a", "T", chunk="")])


def test_session_table_roundtrip(tmp_path):
    recs = [rec("a", "T", t=None), rec("b", "T", dev="D", t=5, clock="unix")]
    a = assign_sessions(recs)
    write_sessions(recs, a, str(tmp_path / "s.parquet"))
    back = read_sessions(str(tmp_path / "s.parquet"))
    assert back["a"]["session_key"] == a["a"].session_key and back["b"]["t_start_ns"] == 5


# ---------------------------------------------------------------- 证据登记
def write_rec(d, name, **kw):
    base = dict(item="transform_math", claim="c", scope="全部", basis="b", samples="s", method="m", result="r",
                uncertainty="u", conclusion="通过", version="geom-1")
    base.update(kw)
    with open(os.path.join(d, name), "w", encoding="utf-8") as f:
        yaml.safe_dump(base, f, allow_unicode=True)


def test_repo_registry_loads_and_template_is_skipped():
    reg = load_registry(os.path.join(ROOT, "evidence"))
    assert sorted(reg) == ["gripper_unit:realomni", "opening_range:realomni", "transform_math"]
    exp = expected_versions("realomni", {"adapter_version": "realomni-a0", "tcp_transform": {}}, ["V3"])
    assert covered_items(reg, exp) == ["transform_math"]       # 开口范围登记为证据不足，不算覆盖


@pytest.mark.parametrize("kw", [dict(method=""), dict(conclusion="OK"), dict(item="tcp_params:V3", scope="V4"),
                                dict(item="Bad Item")])
def test_invalid_records_are_rejected(tmp_path, kw):
    write_rec(str(tmp_path), "x.yaml", **kw)
    with pytest.raises(ValueError):
        load_registry(str(tmp_path))


def test_duplicate_item_is_rejected(tmp_path):
    write_rec(str(tmp_path), "a.yaml")
    write_rec(str(tmp_path), "b.yaml")
    with pytest.raises(ValueError):
        load_registry(str(tmp_path))


def test_only_passing_records_with_matching_version_count():
    cfg = {"adapter_version": "a1", "use_hands": ["left", "right"], "pose": {"reference": "camera_center", "world_frame": "shared_vio_world"}, "timestamp": {"unit": "ns", "semantics": "header", "clock": "unix"}, "tcp_transform": {"V3": {"translation_m": [0, 0, 0.1], "rotation_quat_xyzw": [0, 0, 0, 1]},
                                                     "V4": {"translation_m": None, "rotation_quat_xyzw": None}}}
    from umi2robot.qc.limits import opening_limits
    opening = opening_limits(load_thresholds()["thresholds"])
    exp = expected_versions("realomni", cfg, ["V3", "V4"], opening=opening)
    assert exp["tcp_params:V4"] is None                                         # 参数没填，不可能成立
    unknown_frame = {**cfg, "pose": {"reference": "camera_center"}}
    assert expected_versions("realomni", unknown_frame, ["V3"], opening=opening)["hand_frames:realomni"] is None   # 世界系没写明
    mk = lambda item, version, concl="通过": EvidenceRecord(item, "c", item.split(":")[-1] if ":" in item else "全部",
                                                         "b", "s", "m", "r", "u", concl, version)
    reg = {r.item: r for r in [mk("transform_math", "geom-1"), mk("tcp_params:V3", exp["tcp_params:V3"]),
                               mk("reference_point:realomni", exp["reference_point:realomni"]), mk("clock_relation:realomni", exp["clock_relation:realomni"]),
                               mk("image_width_sync:realomni", "a0"),                   # 旧适配层版本
                               mk("opening_range:realomni", exp["opening_range:realomni"]),
                               mk("hand_frames:realomni", exp["hand_frames:realomni"]),
                               mk("tcp_params:V4", "tcp:whatever")]}
    assert item_status(reg, exp, "image_width_sync:realomni")[0] == "证据不足"
    req = load_thresholds()["evidence"]
    assert level_from_registry(reg, exp, "V3", "realomni", req) == "format"
    reg["image_width_sync:realomni"] = mk("image_width_sync:realomni", exp["image_width_sync:realomni"])
    assert level_from_registry(reg, exp, "V3", "realomni", req) == "semantics"
    assert level_from_registry(reg, exp, "V4", "realomni", req) == "format"   # V3 的证据不让 V4 升级
    cfg["tcp_transform"]["V3"]["translation_m"] = [0, 0, 0.11]                  # 改了 TCP 参数，旧证据失效
    exp2 = expected_versions("realomni", cfg, ["V3"], opening=opening)
    assert level_from_registry(reg, exp2, "V3", "realomni", req) == "format"
    reg["clock_relation:realomni"] = mk("clock_relation:realomni", "a1", concl="证据不足")
    assert "clock_relation:realomni" not in covered_items(reg, exp)
