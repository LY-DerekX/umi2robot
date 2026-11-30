import copy
from pathlib import Path

import pytest

from umi2robot.configuration import config_path, read_yaml
from umi2robot.pipeline.evidence import expected_versions, item_status, load_registry


ROOT = Path(__file__).resolve().parents[1]


def version(cfg, base=ROOT):
    return expected_versions("realomni", cfg, ["unknown"], base_dir=base)["gripper_unit:realomni"]


def test_documented_opening_unit_has_current_evidence_without_certifying_other_facts():
    cfg = read_yaml(config_path("sources/realomni.yaml"))
    registry = load_registry(str(ROOT / "evidence"))
    expected = expected_versions("realomni", cfg, ["unknown"], base_dir=ROOT)
    assert item_status(registry, expected, "gripper_unit:realomni")[0] == "通过"
    assert cfg["gripper"]["unit"] == "m"
    assert cfg["pose"]["unit"] == "unknown"
    assert cfg["timestamp"]["verified"] is False
    assert expected["tcp_params:unknown"] is None
    assert item_status(registry, expected, "clock_relation:realomni")[0] == "证据不足"


@pytest.mark.parametrize("mutation", [
    lambda c: c["gripper"].update(scale=1000),
    lambda c: c["gripper"].update(offset=.01),
    lambda c: c["gripper"].update(unit="unknown"),
    lambda c: c["topics"].update(gripper="/{robot}/other_encoder"),
    lambda c: c.update(streams={"width.left": {"kind": "signal", "topic": "/other", "value_field": "counts", "unit": "m"}}),
])
def test_unit_evidence_expires_when_field_or_conversion_changes(mutation):
    cfg = read_yaml(config_path("sources/realomni.yaml"))
    before = version(cfg)
    mutation(cfg)
    assert version(cfg) != before


def test_unit_evidence_binds_basis_bytes_and_survives_checkout_relocation(tmp_path):
    cfg = read_yaml(config_path("sources/realomni.yaml"))
    cfg["gripper"]["basis"] = "basis.json"
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    for folder in (a, b):
        (folder / "basis.json").write_text('{"claim":"metres"}')
    before = version(cfg, a)
    assert before == version(cfg, b)
    (a / "basis.json").write_text('{"claim":"changed"}')
    assert version(cfg, a) != before
    (a / "basis.json").unlink()
    assert version(cfg, a) is None


def test_unrelated_clock_or_tcp_changes_do_not_revoke_unit_documentation():
    cfg = read_yaml(config_path("sources/realomni.yaml"))
    changed = copy.deepcopy(cfg)
    changed["timestamp"]["basis"] = "a later clock investigation"
    changed["tcp_model"] = {"version": "a future model"}
    assert version(changed) == version(cfg)


def test_unit_basis_must_be_a_readable_local_evidence_file():
    cfg = read_yaml(config_path("sources/realomni.yaml"))
    cfg["gripper"]["basis"] = "an unsupported assertion"
    cfg["streams"] = {"width.right": {"calibration": "evidence/sources/realomni_gripper_unit.json"}}
    assert version(cfg) is None


def test_freeze_fingerprint_tracks_basis_of_a_source_outside_acceptance_directory(tmp_path):
    from umi2robot.acceptance.config import configuration_fingerprint
    project = tmp_path / "project"
    source = project / "configs" / "sources" / "source.yaml"
    basis = project / "evidence" / "sources" / "unit.json"
    source.parent.mkdir(parents=True)
    basis.parent.mkdir(parents=True)
    source.write_text("gripper:\n  basis: evidence/sources/unit.json\n")
    basis.write_text('{"claim":"metres"}')
    acceptance = tmp_path / "experiment" / "acceptance.yaml"
    acceptance.parent.mkdir()
    acceptance.write_text(f"source: {source}\n")
    before, files = configuration_fingerprint(str(acceptance))
    assert str(basis) in files
    basis.write_text('{"claim":"changed"}')
    assert configuration_fingerprint(str(acceptance))[0] != before
