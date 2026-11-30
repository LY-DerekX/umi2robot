"""Two-arm SO-101 datasets recorded with LeRobot's bi_so_follower: per-arm layout, calibration and camera.

Each arm's poses stay in its own base frame: the base placement is measured per session, not assumed
at import. Before this change the importer read one arm only and named it the right hand.
"""
import json

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from umi2robot.adapters.base import RecordingRef
from umi2robot.adapters.so101 import SO101Adapter
from umi2robot.configuration import config_path, read_yaml
from umi2robot.convert.prepare import prepare
from umi2robot.qc.runner import evaluate_object

from test_so101_pipeline import FPS, source_config

ARMS = {"left": {"arm_indices": [0, 1, 2, 3, 4], "gripper_index": 5, "image_key": "left_wrist"},
        "right": {"arm_indices": [6, 7, 8, 9, 10], "gripper_index": 11, "image_key": "right_wrist"}}


def bi_dataset(root, frames=91):
    for d in ("meta/episodes/chunk-000", "data/chunk-000", "videos/left_wrist/chunk-000", "videos/right_wrist/chunk-000"):
        (root / d).mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({
        "fps": FPS, "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}))
    meta = {"episode_index": 0, "length": frames, "tasks": ["handover"], "data/chunk_index": 0, "data/file_index": 0}
    for key in ("left_wrist", "right_wrist"):
        meta.update({f"videos/{key}/chunk_index": 0, f"videos/{key}/file_index": 0, f"videos/{key}/from_timestamp": 0.0})
    k = np.arange(frames)
    left = np.stack([10 * np.sin(k / FPS), 20 + 5 * k / FPS, np.full(frames, 30.), np.full(frames, 10.), np.full(frames, 5.)], 1)
    right = np.stack([-10 * np.sin(k / FPS), 25 - 5 * k / FPS, np.full(frames, 35.), np.full(frames, 8.), np.full(frames, -5.)], 1)
    state = np.column_stack([left, np.full(frames, 30.), right, np.full(frames, 60.)]).astype(np.float32)
    action = np.column_stack([left + 1, k, right + 1, k + 1]).astype(np.float32)
    pq.write_table(pa.Table.from_pylist([meta]), root / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(pa.table({"episode_index": pa.array([0] * frames, pa.int64()), "frame_index": pa.array(k, pa.int64()),
                             "timestamp": pa.array((k / FPS).astype(np.float32), pa.float32()),
                             "observation.state": pa.array(state.tolist(), pa.list_(pa.float32())),
                             "action": pa.array(action.tolist(), pa.list_(pa.float32()))}),
                   root / "data/chunk-000/file-000.parquet")
    for key, shade in (("left_wrist", 40), ("right_wrist", 200)):
        with av.open(str(root / f"videos/{key}/chunk-000/file-000.mp4"), "w") as c:
            stream = c.add_stream("libx264", rate=FPS)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            for i in range(frames):
                for packet in stream.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), shade, np.uint8), format="rgb24")):
                    c.mux(packet)
            for packet in stream.encode():
                c.mux(packet)
    return root


def bi_config(root):
    single = source_config(root)                       # writes the fixture URDF and one arm's calibration
    arms = {h: {**a, "robot_config": single["robot_config"]} for h, a in ARMS.items()}
    return {k: v for k, v in single.items() if k not in ("arm_indices", "gripper_index", "image_key", "robot_config")} | {"arms": arms}


def ref(dataset):
    return RecordingRef(str(dataset), "so101", "handover", {"episode_index": 0, "episode_metadata": pq.read_table(
        dataset / "meta/episodes/chunk-000/file-000.parquet").to_pylist()[0]})


def test_two_arm_dataset_imports_both_arms_with_their_own_frames_and_cameras(tmp_path):
    dataset = bi_dataset(tmp_path / "ds")
    rec = SO101Adapter(bi_config(tmp_path)).normalize(ref(dataset))
    assert rec.meta["hands"] == ["left", "right"]           # the original importer read one arm as the right hand
    for h in ("left", "right"):
        for kind in ("pose", "width", "image", "target_pose", "target_width"):
            assert f"{kind}.{h}" in rec.streams
        assert rec.streams[f"pose.{h}"].frame == f"so101_{h}_base"
    assert not np.allclose(rec.streams["pose.left"].pos, rec.streams["pose.right"].pos)
    assert np.isclose(rec.streams["width.left"].value[0], 0.003) and np.isclose(rec.streams["width.right"].value[0], 0.006)
    c = {r["id"]: r for r in evaluate_object(rec, "L0", read_yaml(config_path("qc/so101.yaml")))["results"]}
    assert c["l0_topics"]["status"] == "pass"
    segs, _ = prepare(rec, read_yaml(config_path("convert/so101.yaml")))
    assert segs and all(s.hands == ["left", "right"] and s.state.shape[1] == 20 for s in segs)


@pytest.mark.parametrize("change, message", [
    ({"right": {"arm_indices": [5, 6, 7, 8, 9], "gripper_index": 11}}, "share state columns"),
    ({"right": {"robot_config": None}}, "needs its own calibration"),
])
def test_two_arm_layout_is_checked(tmp_path, change, message):
    dataset = bi_dataset(tmp_path / "ds")
    cfg = bi_config(tmp_path)
    for h, upd in change.items():
        cfg["arms"][h].update(upd)
        if upd.get("robot_config", 1) is None:
            cfg["arms"][h].pop("robot_config")
    with pytest.raises(ValueError, match=message):
        SO101Adapter(cfg).normalize(ref(dataset))
