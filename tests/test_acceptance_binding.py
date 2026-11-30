"""Layer 1 states only what the released dataset supports; evidence lookups do not depend on the working directory."""
import copy
from pathlib import Path
import uuid

import pytest
import yaml

from umi2robot.acceptance.artifacts import file_sha256
from umi2robot.acceptance.config import freeze, load_acceptance
from umi2robot.acceptance.service import evaluate_run
from umi2robot.configuration import atomic_json, read_json
from umi2robot.pipeline import jobs
from umi2robot.pipeline.evidence import covered_items, load_registry
from umi2robot.qc.limits import opening_limits
from test_acceptance_service import make_run
from test_layers import artifacts, cfg

ROOT = Path(__file__).resolve().parents[1]


def variant(cfg, **changes):
    """A newly frozen acceptance version that differs from cfg only in the dotted fields given."""
    raw = copy.deepcopy(cfg.raw)
    raw["version"] = f"{raw['version']}-{uuid.uuid4().hex[:6]}"
    for dotted, value in changes.items():
        *parents, leaf = dotted.split(".")
        node = raw
        for key in parents:
            node = node[key]
        node[leaf] = value
    path = Path(cfg.path).with_name(f"{raw['version']}.yaml")
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    freeze(str(path))
    return load_acceptance(str(path))


@pytest.mark.parametrize("key,value,needle", [("interfaces.lerobot_commit", "deadbeef00", "LeRobot"),
                                              ("interfaces.dataset_view", "bogus-view-v9", "dataset_view"),
                                              ("scope.hands", ["right"], "hands")])
def test_layer1_fails_when_a_declaration_contradicts_the_dataset(tmp_path, cfg, artifacts, key, value, needle):
    root = tmp_path / "run"
    root.mkdir()
    make_run(root, cfg, artifacts)
    assert evaluate_run(root, cfg.path)[0].label == "通过"
    # Each of these passed layer 1; the claim even named a LeRobot commit the dataset was never written with.
    c = evaluate_run(root, variant(cfg, **{key: value}).path)[0]
    assert c.label == "未通过" and any(needle in r for r in c.reasons), c.reasons


def test_recovery_evidence_must_match_the_code_that_built_the_dataset(tmp_path, cfg, artifacts):
    root = tmp_path / "run"
    root.mkdir()
    make_run(root, cfg, artifacts)
    merged = read_json(root / "merged.json")
    merged["code_fingerprint"] = "other-code"
    atomic_json(root / "merged.json", merged)
    c = evaluate_run(root, cfg.path)[0]
    assert c.label == "证据不足" and any("另一版本代码" in r for r in c.reasons), c.reasons


def test_recovery_evidence_must_match_the_hands_of_the_dataset(tmp_path, cfg, artifacts):
    root = tmp_path / "run"
    root.mkdir()
    make_run(root, cfg, artifacts)
    resume = read_json(root / "resume_checks.json")
    for record in resume.values():                         # evidence from the one-hand recovery fixture
        data = read_json(record["evidence_path"])
        data["hands"] = ["right"]
        atomic_json(record["evidence_path"], data)
        record["sha256"] = file_sha256(record["evidence_path"])
    atomic_json(root / "resume_checks.json", resume)
    c = evaluate_run(root, cfg.path)[0]
    assert c.label == "证据不足" and any("手配置" in r for r in c.reasons), c.reasons


def test_evidence_coverage_does_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    experiment = jobs.load_experiment(str(ROOT / "configs/experiments/exp001_realomni_500g.yaml"))
    opening = opening_limits(experiment["qc"].get("thresholds"))
    monkeypatch.chdir(ROOT)
    at_root = jobs.evidence_expected(experiment, "realomni", "unknown", opening)
    monkeypatch.chdir(tmp_path)
    elsewhere = jobs.evidence_expected(experiment, "realomni", "unknown", opening)
    assert elsewhere == at_root
    # From any directory but the project root the gripper unit version resolved to nothing and lost its evidence.
    assert "gripper_unit:realomni" in covered_items(load_registry(str(ROOT / "evidence")), elsewhere)


def test_a_stale_smoke_does_not_soften_a_contradiction(tmp_path, cfg, artifacts):
    root = tmp_path / "run"
    root.mkdir()
    make_run(root, cfg, artifacts)
    smoke = read_json(root / "smoke.json")
    smoke["provenance"]["merged_version"] = "an-earlier-version"     # the usual state right after a re-release
    atomic_json(root / "smoke.json", smoke)
    c = evaluate_run(root, variant(cfg, **{"interfaces.lerobot_commit": "deadbeef00"}).path)[0]
    # replace(label=INSUFF_L) used to turn the observed contradiction into "insufficient".
    assert c.label == "未通过" and any("LeRobot" in r for r in c.reasons), c.reasons
