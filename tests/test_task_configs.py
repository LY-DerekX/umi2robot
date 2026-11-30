"""Per-task delivery recipes resolve inside the repository, not in an untracked run directory."""
import csv
import json
from pathlib import Path

import pytest

from umi2robot.configuration import resolve_path
from umi2robot.pipeline import jobs

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "configs/tasks/flip_cup_upright"
BRANCHES = ("v4", "v3_recovered", "v3_explicit", "unverified")


def _file_values(value, skip=("root",)):
    # `root` is where the raw data sits, a local choice. The pipeline takes the recordings from
    # the experiment's data.manifest, so a source file's own `manifest` is skipped and checked there.
    if isinstance(value, dict):
        for key, child in value.items():
            if key not in skip:
                yield from _file_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from _file_values(child)
    elif isinstance(value, str) and Path(value).suffix in {".yaml", ".csv", ".json"}:
        yield value


@pytest.mark.parametrize("branch", BRANCHES)
def test_flip_cup_branch_configs_resolve_inside_the_repository(branch):
    path = TASK / f"{branch}.yaml"
    assert "/home/" not in path.read_text() and "inputs/" not in path.read_text()
    cfg = jobs.load_experiment(path)
    manifest = resolve_path(cfg["data"]["manifest"], path.parent).resolve()
    assert manifest.parent == TASK and manifest.is_file()
    for section in ("source", "convert", "qc", "robot_qc", "reviews", "acceptance"):
        for value in _file_values(cfg.get(section), skip=("root", "manifest") if section == "source" else ("root",)):
            target = resolve_path(value, path.parent).resolve()
            assert target.is_file(), (section, value)
            assert target.is_relative_to(ROOT) and target.relative_to(ROOT).parts[0] != "runs", (section, value)


def test_flip_cup_manifests_partition_the_reviewed_candidates():
    candidates = {c["source_path"]: c for c in map(json.loads, (TASK / "candidates.jsonl").read_text().splitlines())}
    assert len(candidates) == 501 and {c["visual_label"] for c in candidates.values()} == {"confirmed_multi_only"}
    branch_of = {}
    for branch in BRANCHES:
        with (TASK / f"{branch}.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                assert row["path"] in candidates and row["path"] not in branch_of
                assert row["sha256"] == candidates[row["path"]]["source_sha256"]
                branch_of[row["path"]] = branch
    held = set(candidates) - set(branch_of)
    # Explicit V3 recordings that failed the per-recording review stay out of every branch.
    assert len(branch_of) == 492 and len(held) == 9
    assert {candidates[p]["assessment"] for p in held} <= {
        "explicit_stable_v3_existing_recovered_pair", "explicit_stable_v3_other_pair"}
