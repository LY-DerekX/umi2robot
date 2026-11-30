import copy

import numpy as np
import pytest

from umi2robot.acceptance.split import build_split, check_split, dhash64, near_duplicates
from umi2robot.acceptance.subsets import nested_fractions, split_episodes, train_only_stats
from umi2robot.pipeline.release import ReleaseRow

S = 1_000_000_000
CFG = {"fractions": {"train": 0.8, "val": 0.1, "test": 0.1}, "seed": 7, "min_sessions_per_task": 3,
       "time_block": {"enabled": True, "gap_s": 5, "min_segments": 6},
       "scene_holdout": {"enabled": True, "min_scenes": 2, "pick": "least_duration", "overrides": {}},
       "near_duplicate": {"enabled": False, "max_hamming": 6}}
RULES = {"L0": "r", "L1": "r", "L2": "r"}


def row(sid, task, session, t0_s, dur_s, family="", scene="", rec="", ep=0):
    return ReleaseRow(segment_id=sid, recording_id=rec or f"rec-{session}", source="realomni", source_file="f",
                      device_version="V3", hand="right", task=task, t_start_ns=int(t0_s * S), t_end_ns=int((t0_s + dur_s) * S),
                      duration_s=dur_s, purpose="p", source_fp="a", segment_fp="b", l0_verdict="pass", l0_rule_version="r",
                      l0_input_fp="a", l1_verdict="pass", l1_rule_version="r", l1_input_fp="b", l2_verdict="pass",
                      l2_rule_version="r", l2_input_version="m1", shard_id="s", shard_episode=ep, merged_version="m1",
                      merged_episode=ep, included=True, session_key=session, session_method="chunk", scene=scene,
                      task_family=family or task, chunk="0001")


def dataset():
    rows = []
    for k in range(6):                                             # 6 个会话的任务：整会话分配
        for j in range(4):
            rows.append(row(f"t6-{k}-{j}", "T6", f"chunk:T6/{k}", 1000 * k + 70 * j, 60))
    for j in range(12):                                            # 1 个会话、统一时钟：按时间切块
        rows.append(row(f"tb-{j}", "TB", "chunk:TB/0", 40 * j, 30, rec="rec-unix"))
    for j in range(8):                                             # 1 个会话、时钟不统一：只进训练
        rows.append(row(f"tn-{j}", "TN", "chunk:TN/0", 40 * j, 30))
    for k in range(3):                                             # 同一任务族在两个房间
        for j in range(2):
            rows.append(row(f"fk-{k}-{j}", "S/kitchen/F", f"chunk:Fk/{k}", 1000 * k + 70 * j, 60, "S/F", "kitchen"))
    for k in range(2):
        rows.append(row(f"fb-{k}", "S/bedroom/F", f"chunk:Fb/{k}", 1000 * k, 60, "S/F", "bedroom"))
    for i, r in enumerate(rows):
        r.merged_episode = r.shard_episode = i
    return rows


def split(rows=None, cfg=CFG, **kw):
    return build_split(rows or dataset(), cfg, "acc-test+00000000", unix_clock_recordings={"rec-unix"}, **kw)


def test_every_row_once_and_methods_as_designed():
    out, summary = split()
    by = {x.segment_id: x for x in out}
    assert len(out) == len(dataset())
    assert summary["held_out_scenes"] == {"S/F": "bedroom"}                     # 时长最短的房间留出
    assert all(by[f"fb-{k}"].split == "test_scene" for k in range(2))
    assert summary["train_only_tasks"] == ["TN"] and all(by[f"tn-{j}"].split == "train" for j in range(8))
    assert summary["time_block_tasks"] == ["TB"]
    assert {by[f"tb-{j}"].split for j in range(12)} == {"train", "val", "test"}
    cov = summary["coverage"]
    for t in ("T6", "S/kitchen/F"):                                            # 每个整会话任务都有测试和验证会话
        assert cov[t]["sessions"].get("test", 0) >= 1 and cov[t]["sessions"].get("val", 0) >= 1
        assert cov[t]["sessions"].get("train", 0) >= 1


def test_sessions_never_straddle_splits():
    out, _ = split()
    seen = {}
    for x in out:
        if x.method == "session":
            assert seen.setdefault(x.session_key, x.split) == x.split


def test_time_blocks_respect_the_gap():
    cfg = copy.deepcopy(CFG)
    cfg["time_block"]["gap_s"] = 15                                             # 相邻片段只隔 10 s
    out, _ = split(cfg=cfg)
    by = {x.segment_id: x for x in out}
    assert by["tb-10"].method == "gap" and by["tb-10"].split == "unused"
    assert by["tb-11"].split == "test"


def test_same_seed_same_split_and_seed_matters():
    a, _ = split()
    b, _ = split()
    assert [(x.segment_id, x.split) for x in a] == [(x.segment_id, x.split) for x in b]
    cfg = copy.deepcopy(CFG)
    cfg["seed"] = 8
    c, _ = split(cfg=cfg)
    assert [(x.segment_id, x.split) for x in a] != [(x.segment_id, x.split) for x in c]


def test_check_split_catches_an_injected_leak():
    rows = dataset()
    out, _ = split(rows)
    train = next(x for x in out if x.method == "session" and x.split == "train")
    train.split = "test"                                                        # 同一会话的其他行还在训练集
    assert any("同时出现在" in p for p in check_split(out, rows, 5 * S))


def test_missing_session_key_is_an_error():
    rows = dataset()
    rows[0].session_key = ""
    with pytest.raises(ValueError):
        split(rows)


def test_near_duplicates_are_dropped_from_evaluation():
    rows = dataset()
    out, _ = split(rows)
    tr = next(x.segment_id for x in out if x.split == "train" and x.task == "T6")
    te = next(x.segment_id for x in out if x.split == "test" and x.task == "T6")
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (64, 72)).astype(float)
    sig = {x.segment_id: [int(rng.integers(0, 2 ** 63))] for x in out}
    sig[tr] = [dhash64(img)]
    sig[te] = [dhash64(img + rng.normal(0, 1, img.shape))]                      # 几乎一样的画面
    cfg = copy.deepcopy(CFG)
    cfg["near_duplicate"]["enabled"] = True
    out2, summary = split(rows, cfg=cfg, signatures=sig)
    by = {x.segment_id: x for x in out2}
    assert by[te].method == "near_duplicate" and summary["near_duplicates"] >= 1


def test_dhash_distinguishes_different_images():
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 255, (64, 72)), rng.integers(0, 255, (64, 72))
    assert near_duplicates({"a": [dhash64(a)], "b": [dhash64(b)]}, ["a"], ["b"], 6) == set()


def test_subsets_bind_episodes_and_stats_use_train_only():
    rows = dataset()
    out, _ = split(rows)
    eps = split_episodes(out, rows, "m1", "p", RULES)
    assert set(eps["train"]).isdisjoint(eps["test"]) and eps["test_scene"]
    arrays = {e: np.full((5, 2), 1.0 if e in eps["train"] else 100.0) for e in range(len(rows))}
    st = train_only_stats(arrays, eps["train"])
    assert st["max"] == [1.0, 1.0] and st["count"] == 5 * len(eps["train"])     # 测试集的大数值没进统计
    bad = copy.deepcopy(out)
    bad[0].acceptance_version = "other"
    with pytest.raises(ValueError):
        split_episodes(bad, rows, "m1", "p", RULES)


def test_data_fraction_subsets_are_nested():
    out, _ = split()
    sub = nested_fractions(out, [0.1, 0.3, 1.0], seed=3)
    assert sub[0.1] <= sub[0.3] <= sub[1.0]
    assert sub[1.0] == {x.segment_id for x in out if x.split == "train"}
