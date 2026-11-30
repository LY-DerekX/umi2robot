import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from umi2robot.pipeline.jobs import run_experiment
from umi2robot.robot.quality_input import load_released_trajectories
from test_bimanual import experiment


def test_post_l2_reader_uses_published_actions_and_episode_release(tmp_path):
    pytest.importorskip("lerobot")
    run = tmp_path / "run"
    summary = run_experiment(str(experiment(tmp_path)), run_dir=run)
    assert summary["status"] == "released"
    identity, tracks = load_released_trajectories(run)
    track, = tracks
    root = Path(identity["dataset_root"])
    table = pq.read_table(next((root / "data").rglob("*.parquet")), columns=["action", "source.timestamp_ns"])
    assert track.hands == ("left", "right")
    assert identity["state_dim"] == identity["action_dim"] == 20
    assert identity["image_keys"] == ["observation.images.left_wrist", "observation.images.right_wrist"]
    assert "robot_type" in identity
    assert track.values.shape == (len(table) + 1, 2, 10)
    np.testing.assert_array_equal(track.t_ns[:-1], table["source.timestamp_ns"].to_numpy())
    np.testing.assert_array_equal(track.values[1:].reshape(len(table), 20), np.asarray(table["action"].to_pylist()))
    assert track.t_ns[-1] > track.t_ns[-2]

    ticket = next((run / "release").glob("train_episodes_*.json"))
    assert identity["rule_versions"] == json.loads(ticket.read_text())["rule_versions"]
    report = run / "qc" / "L2" / identity["merged_version"] / "qc.json"
    previous = identity["release_file_sha256"]
    with report.open("a") as handle:
        handle.write("\n")
    renewed, _ = load_released_trajectories(run)
    assert len(previous) == 3
    assert [key for key in previous if renewed["release_file_sha256"][key] != previous[key]] == [
        str(report.relative_to(run))]

    original = ticket.read_text()
    changed = json.loads(original)
    changed["episodes"] = []
    ticket.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Released episode list"):
        load_released_trajectories(run)
    ticket.write_text(original)

    # Even a still-readable parquet is no longer the dataset that passed L2 if its bytes change.
    parquet = next((root / "data").rglob("*.parquet"))
    with parquet.open("ab") as handle:
        handle.write(b"unexpected")
    with pytest.raises(ValueError, match="content digest changed"):
        load_released_trajectories(run)


def test_command_targets_cannot_be_read_as_future_observations():
    from types import SimpleNamespace
    from umi2robot.robot.quality_input import _episode_metadata
    row = SimpleNamespace(merged_episode=0, segment_id="s", recording_id="r", source="so101",
                          task="pick", hand="left", l1_rule_version="v", l1_verdict="pass")
    spec = dict(segment_id="s", l1_rule_version="v", l1_verdict="pass",
                source=dict(recording_id="r", task="pick", source="so101", hands=["left"],
                            action_kind="command_target", action_offset_frames=1, latency_ms=0))
    with pytest.raises(ValueError, match="future_state"):
        _episode_metadata(row, spec, ("left",))



@pytest.mark.parametrize("damage,reason", [("right_wrist", "right"), ("frame_columns", "source.frame_index")])
def test_dual_arm_features_need_two_identifiable_wrist_views_and_ordered_refs(damage, reason):
    from copy import deepcopy
    from umi2robot.convert.writer import features_for
    from umi2robot.robot.quality_input import _features
    hands = ("left", "right")
    features = json.loads(json.dumps(features_for(hands=hands)[0]))
    altered = deepcopy(features)
    if damage == "right_wrist":
        del altered["observation.images.right_wrist"]
    else:
        altered["source.frame_index"]["names"].reverse()
    with pytest.raises(ValueError, match=reason):
        _features({"features": altered}, {"features": features}, hands)
