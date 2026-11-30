import os
import sqlite3

import pytest

from umi2robot.pipeline.state import StepStore, fingerprint, publish, recover, staging, write_provenance

FP = dict(input_fp="in", config_fp="cfg", code_version="v1")


def make_output(root, name="shard_000", item="f1", step="write", fp=FP, register=None):
    """按规定流程产出：临时目录 → 写数据和出处 → 原子发布 →（可选）登记。register=None 模拟登记前退出。"""
    final = os.path.join(root, name)
    with staging(final) as tmp:
        with open(os.path.join(tmp, "data.bin"), "wb") as f:
            f.write(b"episode-data")
        write_provenance(tmp, item, step, **fp)
        publish(tmp, final)
    if register is not None:
        register.record(item, step, fp["input_fp"], fp["config_fp"], fp["code_version"], final)
    return final


def test_interrupt_before_publish_leaves_nothing(tmp_path):
    final = str(tmp_path / "shard_000")
    with pytest.raises(RuntimeError):
        with staging(final) as tmp:
            with open(os.path.join(tmp, "partial.bin"), "wb") as f:
                f.write(b"half")
            raise RuntimeError("中途退出")
    assert not os.path.exists(final) and os.listdir(tmp_path) == []
    store = StepStore(str(tmp_path / "state.sqlite"))
    assert recover(store, "f1", "write", **FP, final_path=final) == "absent"


def test_publish_requires_provenance(tmp_path):
    final = str(tmp_path / "x")
    with staging(final) as tmp:
        with pytest.raises(ValueError):
            publish(tmp, final)


def test_done_requires_same_input_config_code_and_intact_output(tmp_path):
    store = StepStore(str(tmp_path / "state.sqlite"))
    out = make_output(str(tmp_path), register=store)
    assert store.is_done("f1", "write", **FP)
    assert not store.is_done("f1", "write", "in", fingerprint({"tcp_offset": [0, 0, 0.12]}), "v1")   # 改了标定
    assert not store.is_done("f1", "write", "in", "cfg", "v2")                                          # 改了代码
    with open(os.path.join(out, "data.bin"), "ab") as f:                                                # 产物被改
        f.write(b"x")
    assert not store.is_done("f1", "write", **FP)


# 第二轮评审反例：原子发布之后、登记之前退出
def test_crash_between_publish_and_register_is_recovered(tmp_path):
    store = StepStore(str(tmp_path / "state.sqlite"))
    out = make_output(str(tmp_path))                                   # 发布了，没登记
    assert not store.is_done("f1", "write", **FP)
    assert recover(store, "f1", "write", **FP, final_path=out, validate=lambda p: True) == "registered"
    assert store.is_done("f1", "write", **FP)
    assert recover(store, "f1", "write", **FP, final_path=out) == "done"


def test_failed_validation_quarantines_instead_of_registering(tmp_path):
    store = StepStore(str(tmp_path / "state.sqlite"))
    out = make_output(str(tmp_path))
    assert recover(store, "f1", "write", **FP, final_path=out, validate=lambda p: False) == "quarantined"
    assert not os.path.exists(out) and any(n.startswith("shard_000.stale-") for n in os.listdir(tmp_path))


def test_config_change_quarantines_old_artifact_and_frees_the_path(tmp_path):
    store = StepStore(str(tmp_path / "state.sqlite"))
    out = make_output(str(tmp_path), register=store)
    new = dict(input_fp="in", config_fp="cfg-new", code_version="v1")
    assert recover(store, "f1", "write", **new, final_path=out) == "quarantined"
    assert not os.path.exists(out)
    rebuilt = make_output(str(tmp_path), fp=new, register=store)       # 重建后用新配置登记
    assert store.is_done("f1", "write", **new) and not store.is_done("f1", "write", **FP)
    assert rebuilt == out


def test_tampered_artifact_with_matching_record_is_quarantined(tmp_path):
    store = StepStore(str(tmp_path / "state.sqlite"))
    out = make_output(str(tmp_path), register=store)
    with open(os.path.join(out, "data.bin"), "ab") as f:
        f.write(b"x")
    assert recover(store, "f1", "write", **FP, final_path=out, validate=lambda p: True) == "quarantined"


def test_rerun_does_not_duplicate_records(tmp_path):
    store = StepStore(str(tmp_path / "state.sqlite"))
    out = make_output(str(tmp_path), register=store)
    store.record("f1", "write", "in", "cfg", "v1", out)
    n = sqlite3.connect(str(tmp_path / "state.sqlite")).execute("SELECT COUNT(*) FROM steps").fetchone()[0]
    assert n == 1
    with pytest.raises(FileExistsError):
        make_output(str(tmp_path))
