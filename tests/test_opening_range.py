"""Opening (gripper width) range: one definition, an evidenced tolerance, local cuts.

RealOmni stage 1: the encoder reports a fixed ceiling of 0.10300199687 m, 2 µm above the
nominal 0.103 m. While the range test was folded into ``l0_units``, a single such sample
rejected the whole recording (6/14 recordings, 46.7% of the duration; one had one sample).
"""
import copy
import sqlite3

import numpy as np
import pytest
import yaml

from umi2robot.configuration import config_path, read_json, read_yaml
from umi2robot.convert.prepare import prepare
from umi2robot.pipeline import jobs
from umi2robot.qc.core import load_thresholds
from umi2robot.qc.runner import evaluate_object
from umi2robot.schema.segment import read_segment
from umi2robot.testing.synthetic import SyntheticAdapter, create_fixture

from test_prepare_pipeline import config, recording

CEILING = 0.10300199687480927      # the stored RealOmni value
TOL = 5e-6                         # test placeholder only; a real tolerance needs a documented basis


def qc(tolerance=None, basis="test placeholder, not evidence"):
    cfg = copy.deepcopy(load_thresholds())
    units = cfg["thresholds"]["L0"]["units"]
    units["gripper_range_tolerance_m"] = tolerance
    units["gripper_range_tolerance_basis"] = basis if tolerance is not None else None
    return cfg


def checks(result):
    return {r["id"]: r for r in result["results"]}


def test_without_a_registered_tolerance_one_sample_outside_rejects_the_recording():
    rec = recording()
    rec.streams["width.right"].value[200] = CEILING
    r = evaluate_object(rec, "L0", qc())
    c = checks(r)
    assert r["decision"] == "drop" and r["blocking"] == ["l0_width_range"]
    assert c["l0_units"]["status"] == "pass"            # the unit is right; the range is the problem
    f = c["l0_width_range"]["facts"]["streams"]["width.right"]
    assert f["outside_nominal"] == 1 and f["beyond_tolerance"] == 1 and f["max_m"] == CEILING


def test_unit_errors_still_reject_the_whole_recording_with_a_tolerance():
    rec = recording()
    rec.streams["width.right"].unit = "mm"
    r = evaluate_object(rec, "L0", qc(TOL))
    c = checks(r)
    assert r["decision"] == "drop" and c["l0_units"]["status"] == "fail"
    assert c["l0_width_range"]["status"] == "insufficient"
    rec = recording()
    rec.streams["width.right"].value[10] = np.nan       # a non-finite valid sample is malformed, not out of range
    r = evaluate_object(rec, "L0", qc(TOL))
    assert r["decision"] == "drop" and checks(r)["l0_readable"]["status"] == "fail"


def test_registered_tolerance_keeps_raw_ceiling_samples_and_counts_them():
    rec = recording()
    rec.streams["width.right"].value[100:160] = CEILING   # a fully open stretch
    cfg = qc(TOL)
    r = evaluate_object(rec, "L0", cfg)
    assert r["decision"] == "release"                    # the original implementation dropped it
    from umi2robot.qc.limits import opening_limits, out_of_range_intervals
    c = checks(r)["l0_width_range"]
    assert c["status"] == "pass"
    f = c["facts"]["streams"]["width.right"]
    assert (f["outside_nominal"], f["within_tolerance"], f["beyond_tolerance"]) == (60, 60, 0)
    assert c["facts"]["limits"] == {"range_m": [0.0, 0.103], "tolerance_m": TOL,
                                    "tolerance_basis": "test placeholder, not evidence"}
    assert out_of_range_intervals(rec, opening_limits(cfg["thresholds"])) == []
    segs, _ = prepare(rec, config())
    # The raw ceiling survives (up to interpolation rounding); it is never clipped to 0.103.
    assert abs(max(s.state[:, -1].max() for s in segs) - CEILING) < 1e-12
    l1 = {cid: checks(evaluate_object(segs[0], "L1", q, recording=rec, convert_config=config()))["l1_gripper"]
          for cid, q in (("tolerance", cfg), ("legacy", qc()))}
    assert l1["tolerance"]["status"] == "pass" and l1["legacy"]["status"] == "warn"
    assert l1["tolerance"]["facts"]["outside_nominal"] > 0


def test_samples_beyond_the_tolerance_are_cut_locally_not_clipped():
    rec = recording(10)
    k = 500
    rec.streams["width.right"].value[k] = 0.2            # a genuine local anomaly
    cfg = qc(TOL)
    r = evaluate_object(rec, "L0", cfg)
    assert r["decision"] == "release"                    # the original implementation dropped it
    from umi2robot.qc.limits import opening_limits, out_of_range_intervals
    c = checks(r)["l0_width_range"]
    assert c["status"] == "warn"
    assert c["facts"]["streams"]["width.right"]["beyond_tolerance"] == 1
    spiked, _ = prepare(rec, config())                   # without the cut the spike is interpolated in
    assert max(s.state[:, -1].max() for s in spiked) > 0.103
    cuts = out_of_range_intervals(rec, opening_limits(cfg["thresholds"]))
    t = int(rec.streams["width.right"].axis.t_ns[k])
    assert cuts == [{"stream": "width.right", "t0_ns": t, "t1_ns": t, "reason": "opening_out_of_range"}]
    rec.invalid_intervals = rec.invalid_intervals + cuts
    segs, report = prepare(rec, config())
    assert len(segs) == 2 and max(s.state[:, -1].max() for s in segs) < 0.103
    assert [x["reason"] for x in report["cuts"]].count("opening_out_of_range") == 1


@pytest.mark.parametrize("units, message", [
    ({"gripper_range_tolerance_m": 5e-6}, "basis"),
    ({"gripper_range_tolerance_m": 5e-6, "gripper_range_tolerance_basis": "  "}, "basis"),
    ({"gripper_range_tolerance_m": -1e-6, "gripper_range_tolerance_basis": "x"}, "negative"),
    ({"gripper_range_tolerance_m": True, "gripper_range_tolerance_basis": "x"}, "finite"),
    ({"gripper_range_tolerance_m": float("nan"), "gripper_range_tolerance_basis": "x"}, "finite"),
    ({"gripper_range_m": [0.103, 0.0]}, "low < high"),
])
def test_malformed_opening_definition_is_rejected(units, message):
    from umi2robot.qc.limits import opening_limits
    with pytest.raises(ValueError, match=message):
        opening_limits({"L0": {"units": {"gripper_range_m": [0.0, 0.103], **units}}})


def test_the_opening_range_is_defined_once():
    from umi2robot.qc.limits import opening_limits
    th = {"L0": {"units": {"gripper_range_m": [0.0, 0.103]}}, "L1": {"gripper": {"range_m": [0.0, 0.11]}}}
    with pytest.raises(ValueError, match="defined once"):
        opening_limits(th)
    th["L1"]["gripper"]["range_m"] = [0.0, 0.103]        # an older config repeating the same range still loads
    assert opening_limits(th).bounds == (0.0, 0.103)


@pytest.mark.parametrize("name", ["thresholds.yaml", "so101.yaml"])
def test_shipped_configs_keep_the_range_check_blocking_and_its_evidence_required(name):
    cfg = read_yaml(config_path(f"qc/{name}"))
    l0 = cfg["stages"]["L0"]
    assert "l0_width_range" in l0["required"] and "l0_width_range" in l0["critical"]
    assert "range_m" not in cfg["thresholds"]["L1"].get("gripper", {})
    assert cfg["thresholds"]["L0"]["units"]["gripper_range_reject_fraction"] == 0.5
    assert "opening_range:{source}" in cfg["evidence"]["semantics"]     # layer 2 reports the range basis


def test_only_realomni_registers_a_tolerance_and_its_evidence_binds_that_definition():
    from pathlib import Path
    from umi2robot.pipeline.evidence import expected_versions, item_status, load_registry
    from umi2robot.qc.limits import opening_limits
    assert opening_limits(read_yaml(config_path("qc/so101.yaml"))["thresholds"]).tolerance is None
    shipped = opening_limits(load_thresholds()["thresholds"])
    assert shipped.tolerance == 3.0e-4 and "opening_range:realomni" in shipped.basis
    reg = load_registry(str(Path(__file__).resolve().parents[1] / "evidence"))
    exp = expected_versions("realomni", read_yaml(config_path("sources/realomni.yaml")), ["unknown"], opening=shipped)
    rec = reg["opening_range:realomni"]
    # The version matches the shipped definition (otherwise the reason would be a version mismatch),
    # and the conclusion stays insufficient while the 1:1 shaft assumption is unverified.
    assert item_status(reg, exp, "opening_range:realomni") == ("证据不足", rec.result)


def test_opening_evidence_is_versioned_by_the_opening_definition():
    from umi2robot.pipeline.evidence import expected_versions
    from umi2robot.qc.limits import opening_limits
    src = {"adapter_version": "a1"}
    defined = lambda tol, basis="x": opening_limits({"L0": {"units": {
        "gripper_range_m": [0.0, 0.103], "gripper_range_tolerance_m": tol, "gripper_range_tolerance_basis": basis}}})
    version = lambda o: expected_versions("realomni", src, ["V3"], opening=o)["opening_range:realomni"]
    assert version(defined(3e-4)).startswith("opening:")
    assert len({version(defined(3e-4)), version(defined(2e-4)), version(defined(3e-4, "y")), version(defined(None))}) == 4
    assert expected_versions("realomni", src, ["V3"])["opening_range:realomni"] is None   # no definition, no version


def experiment(tmp_path, tolerance, basis="test placeholder, not evidence"):
    raw_dir = tmp_path / "raw"                         # rewriting the fixture would change its fast digest
    raw = str(raw_dir) if raw_dir.exists() else create_fixture(raw_dir, episodes=1, frames=240)
    cfg = {"id": "opening", "source": {"name": "synthetic"},
           "data": {"root": raw}, "convert": read_yaml(config_path("convert/default.yaml")),
           "qc": qc(tolerance, basis), "workers": 1}
    cfg["convert"]["clock"]["reference"] = "synthetic_clock"
    cfg["convert"]["interpolation"]["width_max_span_ms"] = 40
    cfg["convert"]["segmentation"]["min_segment_s"] = 0.5
    cfg["qc"]["thresholds"]["L1"]["interp_span"]["width_max_ms"] = 40
    p = tmp_path / f"experiment_{tolerance}.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


@pytest.fixture
def openings(monkeypatch):
    original = SyntheticAdapter.normalize

    def normalize(self, ref):
        rec = original(self, ref)
        s = rec.streams["width.right"]
        s.value = np.asarray(s.value, float).copy()
        s.value[60:120] = CEILING                        # fully open for two seconds
        s.value[200] = 0.2                               # one genuine anomaly
        s.raw = s.value.copy()
        return rec
    monkeypatch.setattr(SyntheticAdapter, "normalize", normalize)


def prepare_config_fp(run):
    with sqlite3.connect(run / "state.sqlite") as db:
        return db.execute("select config_fp from steps where step='prepare'").fetchone()[0]


def test_pipeline_applies_the_tolerance_and_re_prepares_when_it_changes(tmp_path, openings):
    run = tmp_path / "run"
    jobs.run_experiment(str(experiment(tmp_path, None)), run_dir=str(run), until="prepare")
    [legacy] = read_json(run / "recordings.json")
    assert legacy["status"] == "rejected" and legacy["stop"] == "L0"

    jobs.run_experiment(str(experiment(tmp_path, TOL)), run_dir=str(run), until="prepare")
    [kept] = read_json(run / "recordings.json")
    assert kept["status"] == "prepared"                  # the original implementation rejected it at L0
    assert legacy["l0"]["blocking"] == ["l0_width_range"]
    seg_root = run / "segments" / kept["recording_id"]
    cuts = read_json(seg_root / "preparation.json")["cuts"]
    assert [c["reason"] for c in cuts].count("opening_out_of_range") == 1
    widths = np.concatenate([read_segment(str(seg_root / sid)).state[:, -1]
                             for sid in read_json(seg_root / "segments.json")])
    assert abs(widths.max() - CEILING) < 1e-12
    first = prepare_config_fp(run)

    jobs.run_experiment(str(experiment(tmp_path, 2 * TOL)), run_dir=str(run), until="prepare")
    assert prepare_config_fp(run) != first               # a new tolerance must not reuse old segments


def test_run_fails_fast_on_a_tolerance_without_basis(tmp_path):
    with pytest.raises(ValueError, match="basis"):
        jobs.run_experiment(str(experiment(tmp_path, TOL, basis=None)), run_dir=str(tmp_path / "run"),
                            until="prepare")
