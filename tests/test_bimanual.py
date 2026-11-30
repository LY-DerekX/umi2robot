"""Both hands: RealOmni records two grippers and the real robot is two SO-101 arms.

Before this change only the right hand was ever aligned and written; the left gripper's poses,
openings and wrist images were read (if at all) and then dropped, and a right-hand independence
label gated every recording. In the 14 stage-1 recordings both hands move and both grippers open
and close, so a right-hand-only slice is an incomplete demonstration.

Contract: `hands` gives the order; state/action concatenate one 10-d block per hand; per-frame
provenance has one column per hand; a gap in either hand cuts the segment for both.
"""
import copy

import numpy as np
import pytest
import yaml

from umi2robot.configuration import config_path, read_json, read_yaml
from umi2robot.convert.prepare import prepare
from umi2robot.pipeline import jobs
from umi2robot.qc.runner import evaluate_object
from umi2robot.schema.segment import read_segment, write_segment

from test_prepare_pipeline import config, recording

HANDS = ["left", "right"]
OFFSET = np.array([-0.3, 0.0, 0.0])          # the left hand sits 0.3 m to the left of the right hand


def two_hands(rec):
    """Add a left hand that mirrors the right one 0.3 m to its left, opening 5 mm wider."""
    for kind in ("pose", "width", "image"):
        s = copy.deepcopy(rec.streams[f"{kind}.right"])
        if kind == "pose":
            s.pos = s.pos + OFFSET
        elif kind == "width":
            s.value = np.asarray(s.value, float) + 0.005
        rec.streams[f"{kind}.left"] = s
    rec.camera = {"left": rec.camera, "right": rec.camera}
    rec.meta["hands"] = list(HANDS)
    return rec


def both():
    return {**config(), "hands": list(HANDS)}


def checks(result):
    return {r["id"]: r for r in result["results"]}


def test_prepare_aligns_both_hands_on_one_grid():
    rec = two_hands(recording())
    segs, _ = prepare(rec, both())
    assert len(segs) == 1
    s = segs[0]
    assert s.state.shape == (len(s.t_ns), 20)                # the original implementation kept only the right hand
    assert s.hands == HANDS and s.source["image_streams"] == {"left": "image.left", "right": "image.right"}
    left, right = s.state[:, :10], s.state[:, 10:]          # blocks follow `hands`: left first
    # The pose offset plus the fixture's width-dependent TCP shift (0.5 x the 5 mm wider opening along x).
    assert np.allclose(left[:, :3] - right[:, :3], OFFSET + [0.5 * 0.005, 0, 0], atol=1e-6)
    assert np.allclose(left[:, 9] - right[:, 9], 0.005, atol=1e-6)
    assert s.frames("image_ref").shape == (len(s.t_ns), 2)
    # One hand keeps the schema-0.3 layout and segment identity.
    [single] = prepare(recording(), config())[0]
    assert single.state.shape[1] == 10 and single.image_ref.ndim == 1 and single.hands == ["right"]


def test_a_gap_in_either_hand_cuts_both():
    rec = two_hands(recording(6))
    w = rec.streams["width.left"]
    w.valid = np.asarray(w.valid).copy()
    w.valid[250:270] = False                                 # 0.2 s of invalid left openings
    right_only, _ = prepare(copy.deepcopy(rec), {**config(), "hands": ["right"]})
    assert len(right_only) == 1                              # the right hand alone is unaffected
    segs, report = prepare(rec, both())
    assert len(segs) == 2                                    # the original implementation ignored the left gap
    t_gap = rec.streams["width.left"].axis.t_ns[250:270] - 100_000_000      # encoder clock -> pose clock
    for s in segs:
        assert not np.any((s.t_ns >= t_gap.min()) & (s.t_ns <= t_gap.max()))
    assert any(c["stream"] == "width.left" for c in report["cuts"])


def test_two_hand_segment_roundtrip(tmp_path):
    [s] = prepare(two_hands(recording()), both())[0]
    from umi2robot.qc.checks.l1_segment import limits_from_config
    from umi2robot.qc.core import load_thresholds
    write_segment(s, str(tmp_path / s.segment_id), **limits_from_config(load_thresholds()))
    r = read_segment(str(tmp_path / s.segment_id))
    assert r.hands == HANDS and r.state.shape == s.state.shape
    assert np.allclose(r.state, s.state, atol=1e-6) and np.allclose(r.action, s.action, atol=1e-6)
    for name in ("image_ref", "image_offset_ns", "pose_span_ns", "width_span_ns"):
        assert np.array_equal(r.frames(name), s.frames(name))
    import pyarrow.parquet as pq
    cols = pq.read_table(str(tmp_path / s.segment_id / "data.parquet")).column_names
    assert "image_ref_left" in cols and "image_ref_right" in cols and "state_19" in cols


def test_l0_requires_every_hand():
    rec = two_hands(recording())
    del rec.streams["image.left"]
    c = checks(evaluate_object(rec, "L0"))
    assert c["l0_topics"]["status"] == "fail" and "image.left" in c["l0_topics"]["summary"]


@pytest.mark.parametrize("review, status", [
    (None, "insufficient"),
    ({"left": "unused_gripper"}, "pass"),                    # the left gripper sat still; the right one worked
    ({"right": "unused_gripper"}, "insufficient"),           # a label for the other hand does not count
    ({"left": "sensor_fault"}, "fail"),
    ("unused_gripper", "pass"),                              # one label still covers every hand
])
def test_opening_constancy_is_reviewed_per_hand(review, status):
    rec = two_hands(recording())
    w = rec.streams["width.left"]
    w.value = np.full(len(w.value), 0.103)                   # like desktop_object_sorting, on one hand only
    c = checks(evaluate_object(rec, "L0", opening_review=review))["l0_width_constant"]
    assert c["status"] == status
    assert list(c["facts"]["streams"]) == ["width.left", "width.right"]


def experiment(tmp_path):
    from umi2robot.testing.synthetic import create_fixture
    raw = create_fixture(tmp_path / "raw", episodes=1, frames=240, hands=HANDS)
    cfg = {"id": "bimanual", "source": {"name": "synthetic"}, "data": {"root": raw},
           "convert": read_yaml(config_path("convert/default.yaml")), "qc": read_yaml(config_path("qc/thresholds.yaml")),
           "workers": 1}
    cfg["convert"]["clock"]["reference"] = "synthetic_clock"
    cfg["convert"]["image"]["size"] = [64, 64]
    cfg["convert"]["interpolation"]["width_max_span_ms"] = 40
    cfg["qc"]["thresholds"]["L1"]["interp_span"]["width_max_ms"] = 40
    p = tmp_path / "experiment.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_pipeline_writes_and_releases_a_two_hand_dataset(tmp_path):
    pytest.importorskip("lerobot")
    run = tmp_path / "run"
    out = jobs.run_experiment(str(experiment(tmp_path)), run_dir=str(run))
    [rec] = read_json(run / "recordings.json")
    assert rec["status"] == "written", rec.get("error") or rec.get("reason")
    shard = read_json(run / "lerobot" / "shards" / rec["recording_id"] / "_umi2robot.json")
    f = shard["features"]
    assert f["observation.state"]["shape"] == [20] and f["action"]["shape"] == [20]
    assert f["observation.state"]["names"][:2] == ["left.tcp.x", "left.tcp.y"]
    assert {"observation.images.left_wrist", "observation.images.right_wrist"} <= set(f)
    assert f["source.frame_index"]["shape"] == [2]
    assert shard["validation"]["ok"], shard["validation"]["errors"]
    from umi2robot.pipeline.release import read_manifest
    rows = read_manifest(str(run / "release" / "manifest.parquet"))
    assert rows and {r.hand for r in rows} == {"left+right"}
    assert out["status"] == "released", out


# ---------------------------------------------------------------- training on both hands
def test_relative_pose_uses_each_hands_own_tcp_frame():
    from umi2robot.training.data import relative_pose
    one = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, .02])
    moved = np.array([.1, 0, 0, 1, 0, 0, 0, 1, 0, .03])
    rot = np.array([0, 0, 0, 0, 1, 0, -1, 0, 0, .05])           # rotated 90 degrees about z
    rot_moved = np.array([0, .1, 0, 0, 1, 0, -1, 0, 0, .05])
    rel = relative_pose(np.r_[one, rot], np.stack([np.r_[moved, rot_moved]]))
    assert rel.shape == (1, 20)
    assert np.allclose(rel[0, :3], [.1, 0, 0]) and np.isclose(rel[0, 9], .03)
    assert np.allclose(rel[0, 10:13], [.1, 0, 0], atol=1e-12)   # +y in the world is +x in the rotated hand's frame


def test_metrics_and_baselines_are_per_hand():
    from umi2robot.acceptance.baselines import constant_velocity
    from umi2robot.acceptance.metrics import errors
    ident = [1, 0, 0, 0, 1, 0]
    truth = np.array([[0, 0, 0, *ident, .02, 0, 0, 0, *ident, .02]])
    pred = truth.copy(); pred[0, 0] = .1; pred[0, 10] = .3      # left off by 0.1 m, right off by 0.3 m
    e = errors(pred, truth, HANDS)
    assert np.isclose(e["pos_err_m"][0], .2) and np.isclose(e["pos_err_m.left"][0], .1) and np.isclose(e["pos_err_m.right"][0], .3)
    s = np.array([[0, 0, 0, *ident, .02, 1, 0, 0, *ident, .02], [.01, 0, 0, *ident, .02, 1, .02, 0, *ident, .02]])
    cv = constant_velocity(s, 2)
    assert np.allclose(cv[1, [0, 10, 11]], [.03, 1, .06])        # each hand keeps its own velocity


def test_policy_takes_one_wrist_image_per_hand():
    torch = pytest.importorskip("torch")
    from umi2robot.training.model import TrajectoryPolicy
    m = TrajectoryPolicy(history=2, horizons=3, mode="vision", hidden=16, state_dim=40, hands=2)
    out = m(torch.zeros(4, 40), torch.zeros(4, 2, 2, 3, 32, 32))
    assert out.shape == (4, 3, 20)
    with pytest.raises(ValueError, match="2 wrist image"):
        m(torch.zeros(4, 40), torch.zeros(4, 2, 1, 3, 32, 32))


def test_released_two_hand_dataset_feeds_the_trainer(tmp_path):
    pytest.importorskip("lerobot")
    torch = pytest.importorskip("torch")
    from umi2robot.training.data import TrajectoryDataset, prepare_cache
    from umi2robot.training.model import TrajectoryPolicy
    run = tmp_path / "run"
    jobs.run_experiment(str(experiment(tmp_path)), run_dir=str(run))
    merged = read_json(run / "merged.json")
    cache = prepare_cache(merged["merged_root"], merged["repo_id"], tmp_path / "cache", image_size=(32, 32))
    [record] = cache["episodes"]
    assert record["hands"] == HANDS and record["image_keys"] == ["observation.images.left_wrist", "observation.images.right_wrist"]
    ds = TrajectoryDataset(cache["episodes"], horizons=[1, 5], history=2)
    history, images, target = ds.raw(0)
    assert history.shape == (2 * 2 * 10,) and images.shape == (2, 2, 3, 32, 32) and target.shape == (2, 20)
    assert not np.allclose(images[:, 0], images[:, 1])         # two different wrist views
    model = TrajectoryPolicy(history=2, horizons=2, mode="vision", hidden=16, state_dim=ds.state_dim, hands=len(ds.hands))
    out = model(torch.as_tensor(history)[None], torch.as_tensor(images)[None])
    assert out.shape == (1, 2, 20)
