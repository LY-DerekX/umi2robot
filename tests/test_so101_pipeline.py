"""SO-101 import through preparation, sessions and release rows: real kinematics, video and timing.

LeRobot stores per-episode float32 seconds while preparation uses an integer nanosecond grid,
episodes of one dataset share their data/video files and usually start at t=0, and a recorded
dataset carries no capture-session evidence. These fixtures keep exactly those properties.
"""
import csv
import json

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from umi2robot.acceptance.split import build_split
from umi2robot.adapters.so101 import SO101Adapter
from umi2robot.configuration import config_path, read_json, read_yaml
from umi2robot.convert.prepare import prepare
from umi2robot.pipeline import jobs
from umi2robot.pipeline.release import write_manifest
from umi2robot.pipeline.sessions import read_sessions
from umi2robot.qc.runner import evaluate_object
from umi2robot.training import groups

FPS = 30
URDF = """<robot name="fixture">
  <link name="base_link"/><link name="l1"/><link name="l2"/><link name="l3"/><link name="l4"/><link name="gripper_frame_link"/>
  <joint name="shoulder_pan" type="revolute"><parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 0.05"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
  <joint name="shoulder_lift" type="revolute"><parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 0.05"/><axis xyz="0 1 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="elbow_flex" type="revolute"><parent link="l2"/><child link="l3"/>
    <origin xyz="0.1 0 0"/><axis xyz="0 1 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="wrist_flex" type="revolute"><parent link="l3"/><child link="l4"/>
    <origin xyz="0.1 0 0"/><axis xyz="0 1 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="wrist_roll" type="revolute"><parent link="l4"/><child link="gripper_frame_link"/>
    <origin xyz="0.05 0 0"/><axis xyz="1 0 0"/><limit lower="-3" upper="3"/></joint>
</robot>"""


def so101_dataset(root, episodes=1, frames=121, off_grid_row=None):
    """v3 layout; commanded opening raw value = row index, so a target width of k*0.1 mm is row k."""
    for d in ("meta/episodes/chunk-000", "data/chunk-000", "videos/wrist/chunk-000"):
        (root / d).mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({
        "fps": FPS, "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}))
    meta, columns = [], {"episode_index": [], "frame_index": [], "timestamp": [], "observation.state": [], "action": []}
    for ep in range(episodes):
        meta.append({"episode_index": ep, "length": frames, "tasks": ["pick"], "data/chunk_index": 0,
                     "data/file_index": 0, "videos/wrist/chunk_index": 0, "videos/wrist/file_index": 0,
                     "videos/wrist/from_timestamp": ep * frames / FPS})
        k = np.arange(frames)
        q = np.stack([10 * np.sin(k / FPS + ep), 20 + 5 * k / FPS, np.full(frames, 30.), np.full(frames, 10.),
                      np.full(frames, 5.)], 1)
        seconds = (k / FPS).astype(np.float32)                   # LeRobot's on-disk timestamp type
        if off_grid_row is not None:
            seconds[off_grid_row] += np.float32(.003)
        columns["episode_index"] += [ep] * frames
        columns["frame_index"] += k.tolist()
        columns["timestamp"] += seconds.tolist()
        columns["observation.state"] += np.column_stack([q, np.full(frames, 30.)]).astype(np.float32).tolist()
        columns["action"] += np.column_stack([q + 1, k]).astype(np.float32).tolist()
    pq.write_table(pa.Table.from_pylist(meta), root / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(pa.table({"episode_index": pa.array(columns["episode_index"], pa.int64()),
                             "frame_index": pa.array(columns["frame_index"], pa.int64()),
                             "timestamp": pa.array(columns["timestamp"], pa.float32()),
                             "observation.state": pa.array(columns["observation.state"], pa.list_(pa.float32())),
                             "action": pa.array(columns["action"], pa.list_(pa.float32()))}),
                   root / "data/chunk-000/file-000.parquet")
    with av.open(str(root / "videos/wrist/chunk-000/file-000.mp4"), "w") as c:
        stream = c.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(episodes * frames):
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), i % 255, np.uint8), format="rgb24")):
                c.mux(packet)
        for packet in stream.encode():
            c.mux(packet)
    return root


def source_config(root):
    (root / "arm.urdf").write_text(URDF)
    (root / "robot.yaml").write_text(yaml.safe_dump({
        "robot": "so101", "urdf": "arm.urdf", "base_link": "base_link", "tip_link": "gripper_frame_link",
        "arm_joints": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
        "tcp_offset_m": [0, 0, 0], "joint_units": "degrees",
        "gripper": {"joint": "gripper", "raw_closed": 0.0, "raw_open": 1000.0, "width_closed_m": 0.0, "width_open_m": 0.1}}))
    return {"name": "so101", "adapter_version": "so101-import-v1", "device_version": "SO101-fixture",
            "robot_config": str(root / "robot.yaml"), "arm_indices": [0, 1, 2, 3, 4], "gripper_index": 5,
            "image_key": "wrist", "action_semantics": "joint_position_target",
            "camera": {"model": "pinhole", "K": [[50, 0, 32], [0, 50, 24], [0, 0, 1]]}}


def experiment(root, dataset, manifest=None):
    root.mkdir(parents=True, exist_ok=True)
    (root / "source.yaml").write_text(yaml.safe_dump(source_config(root)))
    data = {"root": str(dataset), **({"manifest": str(manifest)} if manifest else {})}
    path = root / "experiment.yaml"
    path.write_text(yaml.safe_dump({"id": "so101", "source": "source.yaml", "data": data, "workers": 1,
                                    "convert": str(config_path("convert/so101.yaml")),
                                    "qc": str(config_path("qc/so101.yaml"))}))
    return path


def released(run, path):
    """Release rows as the release phase would see them once every segment is merged."""
    rows = jobs._release_rows(read_json(run / "recordings.json"), jobs.load_experiment(str(path)))
    for i, row in enumerate(rows):
        row.included, row.merged_episode = True, i
    return rows


def test_command_target_selects_its_own_row_with_float32_timestamps(tmp_path):
    # Rounded float seconds against a floored integer grid used to make zero-order hold pick the
    # previous command on about half of the rows; L1 and readback could not notice.
    dataset = so101_dataset(tmp_path / "dataset")
    adapter = SO101Adapter(source_config(tmp_path))
    rec = adapter.normalize(adapter.list_recordings(str(dataset))[0])
    segs, _ = prepare(rec, read_yaml(config_path("convert/so101.yaml")))
    assert len(segs) == 1
    seg = segs[0]
    rows = np.rint(seg.t_ns * FPS / 1e9).astype(int)
    assert np.array_equal(np.rint(seg.action[:, 9] * 1e4).astype(int), rows)
    assert np.array_equal(seg.target_ref, rows) and np.array_equal(seg.target_width_ref, rows)
    assert np.all(np.abs(seg.target_age_ns) <= seg.source["command_time_tolerance_ns"])
    l1 = evaluate_object(seg, "L1", read_yaml(config_path("qc/so101.yaml")), recording=rec)
    assert l1["decision"] == "release", l1


def test_stored_timestamps_off_the_frame_grid_are_rejected(tmp_path):
    dataset = so101_dataset(tmp_path / "dataset", off_grid_row=40)          # one row 3 ms late
    adapter = SO101Adapter(source_config(tmp_path))
    with pytest.raises(ValueError, match="frame grid"):
        adapter.normalize(adapter.list_recordings(str(dataset))[0])


def test_equal_length_episodes_get_distinct_segment_ids_and_release_rows(tmp_path):
    # Episodes share the dataset path and start at t=0; segment IDs used to collide.
    dataset = so101_dataset(tmp_path / "dataset", episodes=2, frames=90)
    path = experiment(tmp_path / "exp", dataset)
    run = tmp_path / "exp" / "run"
    assert jobs.run_experiment(str(path), run_dir=str(run), until="prepare")["counts"] == {"prepared": 2}
    ids = [s["segment_id"] for r in read_json(run / "recordings.json") for s in r["segments"]]
    assert len(ids) == 2 and len(set(ids)) == 2
    write_manifest(released(run, path), str(tmp_path / "manifest.parquet"))


def test_session_evidence_comes_from_the_manifest_and_absent_evidence_stays_train_only(tmp_path):
    dataset = so101_dataset(tmp_path / "dataset", episodes=4, frames=90)
    split_cfg = read_yaml(config_path("acceptance/acc-0.1.yaml"))["split"]
    # No session evidence: one chunk session, restricted to training, never per-episode "sessions".
    path = experiment(tmp_path / "plain", dataset)
    run = tmp_path / "plain" / "run"
    jobs.run_experiment(str(path), run_dir=str(run), until="prepare")
    sessions = read_sessions(str(run / "sessions.parquet"))
    assert {r["session_method"] for r in sessions.values()} == {"chunk"}
    assert len({r["session_key"] for r in sessions.values()}) == 1
    rows = released(run, path)
    split, _ = build_split(rows, split_cfg, "acc-test")
    assert {x.split for x in split} == {"train"}
    train, val = groups.split_training_episodes(split, rows, False)
    assert len(train) == 4 and val == []
    with pytest.raises(ValueError, match="session"):
        groups.split_training_episodes(split, rows, True)
    # A reviewed manifest with device id and unix start times defines real capture sessions.
    manifest = tmp_path / "sessions.csv"
    t0 = 1_700_000_000_000_000_000
    with manifest.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode_index", "device_id", "t_start_ns", "clock_domain"])
        for ep, start in enumerate((0, 60, 3 * 3600, 3 * 3600 + 60)):
            w.writerow([ep, "so101-arm-1", t0 + start * 1_000_000_000, "unix"])
    path = experiment(tmp_path / "declared", dataset, manifest=manifest)
    run = tmp_path / "declared" / "run"
    jobs.run_experiment(str(path), run_dir=str(run), until="prepare")
    sessions = read_sessions(str(run / "sessions.parquet"))
    assert {r["session_method"] for r in sessions.values()} == {"device_time"}
    assert len({r["session_key"] for r in sessions.values()}) == 2
    assert {r.session_method for r in released(run, path)} == {"device_time"}
