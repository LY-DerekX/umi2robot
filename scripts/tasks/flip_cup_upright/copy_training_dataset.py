"""Install a standalone copy after checking the release digest and the local LeRobot reader."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from umi2robot.configuration import atomic_json, read_json
from umi2robot.pipeline.state import digest_path

run, destination = (Path(s).resolve() for s in sys.argv[1:])
summary = read_json(run / "summary.json")
source = Path(summary["merged_root"])
assert summary["status"] == "released" and summary["l2"] == "pass"
expected = summary["merged_digest"]
assert digest_path(str(source)) == expected
if destination.exists():
    assert digest_path(str(destination)) == expected, destination
else:
    with tempfile.TemporaryDirectory(prefix=".copy-", dir=destination.parent) as tmp:
        copied = Path(tmp) / "dataset"
        shutil.copytree(source, copied)
        assert digest_path(str(copied)) == expected
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(copied, destination)
dataset = LeRobotDataset(repo_id=summary["repo_id"], root=destination, video_backend="pyav", download_videos=False)
info = read_json(destination / "meta/info.json")
assert len(dataset) == info["total_frames"] and dataset.num_episodes == info["total_episodes"]
sample_indices = sorted({0, len(dataset)//2, len(dataset)-1})
for i in sample_indices:
    row = dataset[i]
    assert row["observation.state"].shape == row["action"].shape == (20,)
    for hand in ("left", "right"):
        image = row[f"observation.images.{hand}_wrist"]
        assert image.shape == (3, 324, 400) and torch.isfinite(image).all()
    assert row["task"].endswith("/flip_cup_upright")
assert digest_path(str(destination)) == expected
atomic_json(run / "delivery_readback.json", dict(dataset_root=str(destination), dataset_digest=expected,
    codebase_version=info["codebase_version"], frames=len(dataset), episodes=dataset.num_episodes,
    verified_local_sdk_rows=sample_indices, independent_directory=(not destination.is_symlink())))
print(destination, expected)
