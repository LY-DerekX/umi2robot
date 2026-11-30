"""Training reads only released data, keeps one cache per dataset version, and matches the frozen interface."""
from pathlib import Path

import pytest
import yaml

from umi2robot.acceptance.artifacts import training_interface_problems
from umi2robot.acceptance.metrics import horizons_to_frames
from umi2robot.configuration import atomic_json, read_json, read_yaml
from umi2robot.convert.writer import features_for
from umi2robot.pipeline.state import digest_path
from umi2robot.training.data import cache_dir
from test_acceptance_service import make_run
from test_layers import artifacts, cfg
from test_training import FakeLeRobotDataset, config


class LongEpisodes(FakeLeRobotDataset):
    frames = 40                         # enough windows for the acceptance horizons (up to 30 frames at 30 fps)


def fake_run(tmp_path, cfg, artifacts, monkeypatch, dataset=FakeLeRobotDataset):
    pytest.importorskip("torch")
    sdk = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    root = tmp_path / "run"
    root.mkdir()
    make_run(root, cfg, artifacts)
    published = root / "published"
    atomic_json(published / "meta/info.json",
                {"fps": 30, "features": {"observation.images.wrist": {"dtype": "video", "shape": [24, 32, 3]}}})
    atomic_json(published / "_umi2robot.json",
                {"episodes": [{"episode_index": i, "segment_id": f"s{i}", "source": {}} for i in range(40)]})
    merged = read_json(root / "merged.json")
    merged["merged_digest"] = digest_path(str(published))
    atomic_json(root / "merged.json", merged)
    monkeypatch.setattr(sdk, "LeRobotDataset", dataset)
    return root


def test_cache_directories_are_per_merged_version(tmp_path):
    assert cache_dir(tmp_path, (64, 64), "v1") != cache_dir(tmp_path, (64, 64), "v2")
    assert cache_dir(tmp_path, (64, 64), "v1").parent == cache_dir(tmp_path, (32, 16), "v1").parent


def test_a_new_merged_version_gets_its_own_cache(tmp_path, cfg, artifacts, monkeypatch):
    from umi2robot.pipeline.jobs import create_split
    root = fake_run(tmp_path, cfg, artifacts, monkeypatch)
    create_split(root, cfg.path)
    # A wider --stages releases new content under a new merged version.
    atomic_json(root / "published" / "added.json", {"more": True})
    merged = read_json(root / "merged.json")
    merged.update(merged_version="m2", merged_digest=digest_path(str(root / "published")))
    atomic_json(root / "merged.json", merged)
    create_split(root, cfg.path)        # raised "Cache belongs to a different dataset/configuration" before
    assert (root / "training_cache" / "m1" / "64x64").is_dir() and (root / "training_cache" / "m2" / "64x64").is_dir()


def test_smoke_trains_only_on_released_episodes(tmp_path, cfg, artifacts, monkeypatch):
    from umi2robot.training.run import smoke_train
    root = fake_run(tmp_path, cfg, artifacts, monkeypatch)
    training = tmp_path / "smoke.yaml"
    training.write_text(yaml.safe_dump({**config(2), "horizons_frames": [1, 2], "checkpoint_interval": 2}))
    record = read_json(root / "release/train_episodes_m1.json")
    (root / "release/train_episodes_m1.json").unlink()      # merged.json exists before L2 has released anything
    with pytest.raises(ValueError, match="not released"):
        smoke_train(root, str(training))
    atomic_json(root / "release/train_episodes_m1.json", {**record, "episodes": list(range(10))})
    result = smoke_train(root, str(training))
    assert result["train_episodes"] == list(range(10))     # every merged episode used to be trained on


def test_acceptance_smoke_uses_the_frozen_training_interface(tmp_path, cfg, artifacts, monkeypatch):
    from umi2robot.acceptance.config import _reference_path, _root
    from umi2robot.training.run import acceptance_smoke
    root = fake_run(tmp_path, cfg, artifacts, monkeypatch, dataset=LongEpisodes)
    acceptance_smoke(root, cfg.path, steps=2)
    smoke = read_json(root / "acceptance" / cfg.version / "smoke.json")
    origin = Path(cfg.path).resolve()
    registered = read_yaml(_reference_path(cfg.get("interfaces.training_config"), origin, _root(origin)))
    overrides = {"history_frames": cfg.get("interfaces.history_frames"), "state_input": cfg.get("interfaces.state_input"),
                 "horizons_frames": horizons_to_frames(cfg.get("layer3.horizons_s"), 30)}
    # A smoke run with smoke.yaml next to a copy of baseline.yaml differed in batch_size and hidden_dim.
    assert training_interface_problems(smoke, registered, overrides) == []
    assert smoke["provenance"]["acceptance_version"] == cfg.version


def test_two_hand_image_keys_must_name_their_hand():
    hands = ["left", "right"]
    with pytest.raises(ValueError, match="_wrist"):
        features_for({"lerobot": {"image_keys": {"left": "observation.images.cam_left"}}}, hands)
    with pytest.raises(ValueError, match="_wrist"):           # swapped: each hand would train on the other camera
        features_for({"lerobot": {"image_keys": {"left": "observation.images.right_wrist",
                                                 "right": "observation.images.left_wrist"}}}, hands)
    _, keys, _ = features_for({"lerobot": {"image_keys": {"left": "observation.images.cam.left_wrist"}}}, hands)
    assert keys == {"left": "observation.images.cam.left_wrist", "right": "observation.images.right_wrist"}


def test_acceptance_smoke_applies_null_overrides_like_offline(tmp_path, cfg, artifacts, monkeypatch):
    from umi2robot.training.run import acceptance_smoke
    root = fake_run(tmp_path, cfg, artifacts, monkeypatch, dataset=LongEpisodes)
    training = tmp_path / "train_relative_only.yaml"
    training.write_text(yaml.safe_dump({"steps": 2000, "state_input": ["relative_tcp"]}))
    # acc-0.1 ships state_input: null, which offline and the layer-1 check read as the default inputs.
    other = __import__("test_acceptance_binding").variant(cfg, **{"interfaces.state_input": None,
                                                                  "interfaces.training_config": str(training)})
    acceptance_smoke(root, other.path, steps=2)
    smoke = read_json(root / "acceptance" / other.version / "smoke.json")
    overrides = {"history_frames": other.get("interfaces.history_frames"), "state_input": None,
                 "horizons_frames": horizons_to_frames(other.get("layer3.horizons_s"), 30)}
    assert training_interface_problems(smoke, read_yaml(training), overrides) == []
    missing = __import__("test_acceptance_binding").variant(cfg, **{"interfaces.history_frames": None})
    with pytest.raises(ValueError, match="history_frames"):
        acceptance_smoke(root, missing.path, steps=2)
