"""A recording that fails to process blocks the release until it succeeds or is excluded with a reason."""
import json
from pathlib import Path

import pytest
import yaml

from umi2robot.configuration import read_json, sha256_file
from umi2robot.pipeline import jobs
from umi2robot.testing.synthetic import SyntheticAdapter
from synthetic_experiment import experiment


def failing(monkeypatch, seeds):
    original = SyntheticAdapter.normalize

    def normalize(self, ref):
        if json.loads(Path(ref.path).read_text())["seed"] in seeds:
            raise OSError("injected read failure")
        return original(self, ref)
    monkeypatch.setattr(SyntheticAdapter, "normalize", normalize)


def test_a_processing_error_blocks_the_release_and_is_listed(tmp_path, monkeypatch):
    p = experiment(tmp_path, episodes=3)
    failing(monkeypatch, {1})
    run = tmp_path / "run"
    out = jobs.run_experiment(str(p), run_dir=str(run))
    # The other two used to be released with status "released"; the failed one had no manifest row at all.
    assert out["status"] == "blocked" and "processing errors" in out["reason"]
    assert out["counts"]["error"] == 1 and "OSError" in out["errors"][0]["error"]
    assert not list((run / "release").glob("train_episodes_*.json")) and not (run / "merged.json").exists()
    outcomes = read_json(run / "release" / "outcomes.json")["recordings"]
    assert sorted(x["status"] for x in outcomes) == ["error", "written", "written"]
    # A transient failure: resuming without it releases every recording.
    monkeypatch.undo()
    resumed = jobs.run_experiment(run_dir=str(run))
    assert resumed["status"] == "released" and resumed["episodes"] == 3


def test_an_exclusion_on_review_is_recorded_and_the_rest_released(tmp_path, monkeypatch):
    p = experiment(tmp_path, episodes=3)
    failing(monkeypatch, {1})
    run = tmp_path / "run"
    rid = jobs.run_experiment(str(p), run_dir=str(run))["errors"][0]["recording_id"]
    reviews = tmp_path / "exclusions.yaml"
    reviews.write_text(yaml.safe_dump({rid: "truncated file; re-download pending"}))
    cfg = yaml.safe_load(p.read_text())
    cfg["reviews"] = {"recording_exclusions": str(reviews)}
    p.write_text(yaml.safe_dump(cfg))
    out = jobs.run_experiment(str(p), run_dir=str(run))
    assert out["status"] == "released" and out["episodes"] == 2 and out["excluded_on_review"] == 1
    record = read_json(run / "release" / "outcomes.json")
    [excluded] = [x for x in record["recordings"] if x["status"] == "excluded_on_review"]
    assert excluded["recording_id"] == rid and excluded["reason"].startswith("truncated")
    assert record["exclusions"]["sha256"] == sha256_file(reviews)


def test_an_exclusion_needs_a_reason(tmp_path):
    p = experiment(tmp_path, episodes=1)
    reviews = tmp_path / "exclusions.yaml"
    reviews.write_text(yaml.safe_dump({"some-recording": "  "}))
    cfg = yaml.safe_load(p.read_text())
    cfg["reviews"] = {"recording_exclusions": str(reviews)}
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="non-empty reason"):
        jobs.run_experiment(str(p), run_dir=str(tmp_path / "run"))


def test_blocked_reason_names_the_qc_outcomes():
    # "No QC-released shards" was also printed when every write had failed with an error.
    reason = jobs._blocked_reason([{"status": "hold"}, {"status": "hold"}, {"status": "rejected"}])
    assert reason.startswith("No QC-released shards (2 hold, 1 rejected)")


def test_a_later_blocked_attempt_retires_the_release_record(tmp_path):
    pytest.importorskip("lerobot")
    from umi2robot.training.run import released_episodes
    p = experiment(tmp_path, episodes=2)
    run = tmp_path / "run"
    first = jobs.run_experiment(str(p), run_dir=str(run))
    assert first["status"] == "released" and released_episodes(run, read_json(run / "merged.json"))
    # The QC policy is not part of the merged version: the same version is re-evaluated and now blocked at L2.
    cfg = yaml.safe_load(p.read_text())
    l2 = cfg["qc"]["stages"]["L2"]
    l2["required"] = list(l2["required"]) + ["l2_visual"]          # a visual review nobody has done yet
    l2["diagnostic"] = [c for c in l2.get("diagnostic", []) if c != "l2_visual"]
    p.write_text(yaml.safe_dump(cfg))
    second = jobs.run_experiment(str(p), run_dir=str(run))
    assert second["status"] == "blocked" and second["merged_version"] == first["merged_version"]
    # The old train_episodes file stayed, so train-smoke still trained on the blocked data.
    with pytest.raises(ValueError, match="not released"):
        released_episodes(run, read_json(run / "merged.json"))


def test_an_extract_only_call_leaves_the_release_outcomes_alone(tmp_path):
    pytest.importorskip("lerobot")
    p = experiment(tmp_path, episodes=2)
    run = tmp_path / "run"
    out = jobs.run_experiment(str(p), run_dir=str(run))
    before = (run / "release" / "outcomes.json").read_bytes()
    assert read_json(run / "release" / "outcomes.json")["merged_version"] == out["merged_version"]
    jobs.run_experiment(run_dir=str(run), until="extract")
    assert (run / "release" / "outcomes.json").read_bytes() == before
