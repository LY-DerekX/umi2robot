"""A stuck encoder or an unused gripper: an opening that never changes is held for review.

RealOmni stage 1 desktop_object_sorting reports 0.10300199687 m for all 1,960 encoder
samples. With a registered range tolerance it passes l0_width_range, so constancy is judged
on its own: one value for the whole recording holds it until a reviewer labels it
unused_gripper (release) or sensor_fault (drop). The saturation share and the longest constant
run are reported for calibration and do not gate.
"""
import json

import numpy as np
import pytest
import yaml

from umi2robot.configuration import config_path, read_json, read_yaml
from umi2robot.pipeline import jobs
from umi2robot.qc.runner import evaluate_object
from umi2robot.testing.synthetic import SyntheticAdapter

from test_opening_range import CEILING, TOL, checks, experiment, qc
from test_prepare_pipeline import recording


def constant(rec, value=CEILING):
    s = rec.streams["width.right"]
    s.value = np.full(len(s.value), value)
    return rec


def test_an_opening_constant_for_the_whole_recording_is_held_for_review():
    r = evaluate_object(constant(recording()), "L0", qc(TOL))
    assert r["decision"] == "hold"                       # the original rules released it
    c = checks(r)["l0_width_constant"]
    assert c["status"] == "insufficient" and r["insufficient"] == ["l0_width_constant"]
    f = c["facts"]["streams"]["width.right"]
    assert f["constant"] is True and f["value_m"] == CEILING and f["at_max_fraction"] == 1.0
    assert f["longest_constant_run"]["samples"] == f["valid_samples"]
    # Not only a ceiling artefact: any single value held for the whole recording is suspect.
    r = evaluate_object(constant(recording(), 0.05), "L0", qc())
    assert r["decision"] == "hold" and checks(r)["l0_width_constant"]["status"] == "insufficient"


def test_long_saturated_stretches_are_reported_not_gated():
    rec = recording()
    rec.streams["width.right"].value[100:160] = CEILING
    r = evaluate_object(rec, "L0", qc(TOL))
    c = checks(r)["l0_width_constant"]
    assert r["decision"] == "release" and c["status"] == "pass"
    f = c["facts"]["streams"]["width.right"]
    assert f["constant"] is False and f["longest_constant_run"]["samples"] == 60
    assert f["longest_constant_run"]["seconds"] == pytest.approx(0.59)
    assert f["at_max_fraction"] == pytest.approx(60 / f["valid_samples"])


@pytest.mark.parametrize("label, decision, status", [("unused_gripper", "release", "pass"),
                                                     ("sensor_fault", "drop", "fail"),
                                                     ("unconfirmed", "hold", "insufficient")])
def test_a_review_label_resolves_the_hold(label, decision, status):
    review = {"label": label, "source": "reviews.json", "sha256": "0" * 64}
    r = evaluate_object(constant(recording()), "L0", qc(TOL), opening_review=review)
    c = checks(r)["l0_width_constant"]
    assert r["decision"] == decision and c["status"] == status and c["facts"]["review"] == review


def test_too_few_valid_samples_cannot_be_judged():
    rec = recording()
    rec.streams["width.right"].valid[1:] = False
    assert checks(evaluate_object(rec, "L0", qc(TOL)))["l0_width_constant"]["status"] == "insufficient"


@pytest.mark.parametrize("name, role", [("thresholds.yaml", "critical"), ("so101.yaml", "diagnostic")])
def test_shipped_policies_place_the_constancy_check(name, role):
    l0 = read_yaml(config_path(f"qc/{name}"))["stages"]["L0"]
    if role == "critical":
        assert "l0_width_constant" in l0["required"] and "l0_width_constant" in l0["critical"]
    else:
        assert "l0_width_constant" in l0["diagnostic"] and "l0_width_constant" not in l0["required"]


@pytest.fixture
def stuck(monkeypatch):
    original = SyntheticAdapter.normalize

    def normalize(self, ref):
        rec = original(self, ref)
        s = rec.streams["width.right"]
        s.value = np.full(len(s.value), CEILING)
        s.raw = s.value.copy()
        return rec
    monkeypatch.setattr(SyntheticAdapter, "normalize", normalize)


def with_reviews(path, reviews):
    cfg = read_yaml(path)
    cfg["reviews"] = {"opening_constant": str(reviews)}
    path.write_text(yaml.safe_dump(cfg))


def test_pipeline_holds_a_stuck_opening_until_it_is_reviewed(tmp_path, stuck):
    run, p = tmp_path / "run", experiment(tmp_path, TOL)
    jobs.run_experiment(str(p), run_dir=str(run), until="prepare")
    [held] = read_json(run / "recordings.json")
    assert held["status"] == "hold" and held["stop"] == "L0"
    reviews = tmp_path / "reviews.json"
    reviews.write_text(json.dumps({held["recording_id"]: "unused_gripper"}))
    with_reviews(p, reviews)
    jobs.run_experiment(str(p), run_dir=str(run), until="prepare")
    [kept] = read_json(run / "recordings.json")
    assert kept["status"] == "prepared"
    review = checks(kept["l0"])["l0_width_constant"]["facts"]["review"]
    assert review["label"] == "unused_gripper" and len(review["sha256"]) == 64


def test_unknown_review_labels_fail_fast(tmp_path):
    p = experiment(tmp_path, TOL)
    reviews = tmp_path / "reviews.json"
    reviews.write_text(json.dumps({"any": "looks_fine"}))
    with_reviews(p, reviews)
    with pytest.raises(ValueError, match="unused_gripper"):
        jobs.run_experiment(str(p), run_dir=str(tmp_path / "run"), until="prepare")
