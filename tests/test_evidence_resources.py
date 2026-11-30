"""Installed source declarations must retain their local evidence references."""
import json

import pytest

from umi2robot import configuration
from umi2robot.pipeline.evidence import expected_versions, referenced_content


@pytest.fixture
def installed_resources(tmp_path, monkeypatch):
    package = tmp_path / "site-packages" / "umi2robot"
    resources = package / "resources"
    unit = resources / "evidence" / "sources" / "unit.json"
    unit.parent.mkdir(parents=True)
    unit.write_text(json.dumps({"claim": "fixture width field is in metres"}))
    review = resources / "evidence" / "reviews" / "opening.json"
    review.parent.mkdir(parents=True)
    review.write_text(json.dumps({"label": "sensor_fault", "source": "../sources/unit.json"}))
    labels = resources / "configs" / "reviews" / "opening.yaml"
    labels.parent.mkdir(parents=True)
    labels.write_text('"task/00001/recording.mcap":\n  right: sensor_fault\n')
    work = tmp_path / "unrelated" / "work"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    monkeypatch.setattr(configuration, "__file__", str(package / "configuration.py"))
    return resources, work


def test_installed_evidence_and_review_paths_resolve_outside_checkout(installed_resources):
    resources, _ = installed_resources
    basis = "evidence/sources/unit.json"
    assert configuration.resolve_path(basis) == resources / basis
    assert configuration.resolve_path("evidence") == resources / "evidence"
    review = configuration.resolve_path("evidence/reviews/opening.json")
    dependencies = referenced_content({"review": str(review)})
    assert set(dependencies) == {str(review), str(resources / basis)}
    assert all(value != "MISSING" for value in dependencies.values())
    labels = configuration.read_yaml(configuration.resolve_path("configs/reviews/opening.yaml"))
    assert labels == {"task/00001/recording.mcap": {"right": "sensor_fault"}}
    source = {"adapter_version": "fixture-v1", "use_hands": ["left", "right"],
              "gripper": {"unit": "m", "basis": basis}}
    version = expected_versions("fixture", source, ["unknown"])["gripper_unit:fixture"]
    assert version is not None and version.startswith("gripper-unit:")


def test_project_evidence_precedes_packaged_evidence(installed_resources):
    _, work = installed_resources
    project = work.parent / "evidence" / "sources" / "unit.json"
    project.parent.mkdir(parents=True)
    project.write_text('{"claim": "project override"}')
    assert configuration.resolve_path("evidence/sources/unit.json") == project


def test_missing_packaged_evidence_remains_missing(installed_resources):
    _, work = installed_resources
    assert configuration.resolve_path("evidence/missing.json") == work / "evidence/missing.json"
