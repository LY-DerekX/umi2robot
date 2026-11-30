"""Openings beyond the tolerance in bulk are a systematic error: the whole recording is rejected.

With a registered tolerance, samples beyond it are cut locally. An encoder that reports cm or mm
while the source declares metres then looked like many local anomalies: L0 only warned, and the
near-closed stretches that stay inside the range survived preparation, carrying values 100-1000x
the true opening. Simulated on RealOmni stage 1, such errors were still rejected, but only because
no surviving stretch reached min_segment_s (the longest was 1.98 s; the threshold is 2.0 s).

Rule: in any required opening stream, if at least ``gripper_range_reject_fraction`` (0.5) of its
valid, finite samples are beyond the tolerance, the whole recording fails. Each stream is judged
on its own, so a normal stream cannot dilute an abnormal one. This is a conservative engineering
backstop, not unit verification: unit errors that shrink values, recordings that stay near-closed
for most of their duration, and wrong values inside the range all pass it, so the declared unit
still needs its documented source.
"""
import copy

import numpy as np
import pytest

from umi2robot.configuration import read_json
from umi2robot.convert.prepare import prepare
from umi2robot.pipeline import jobs
from umi2robot.qc.core import load_thresholds
from umi2robot.qc.limits import opening_limits, out_of_range_intervals
from umi2robot.qc.runner import evaluate_object
from umi2robot.testing.synthetic import SyntheticAdapter

from test_opening_range import TOL, checks, experiment, qc
from test_prepare_pipeline import config, recording

NEAR_CLOSED_M = 5e-5                    # 0.05 mm: inside the range even after a 1000x scale error


def true_opening(t_s):
    """Metres: open and moving for 7 s, then near-closed but never exactly zero for 3 s.

    Exact zeros are the same in every unit, so they would not show the harm; small non-zero
    openings become wrong mid-range values after a scale error.
    """
    moving = 0.055 + 0.035 * np.sin(2 * np.pi * t_s / 3)
    near = NEAR_CLOSED_M * (1 + 0.2 * np.sin(2 * np.pi * t_s))
    return np.where(t_s < 7.0, moving, near)


@pytest.mark.parametrize("scale", [100, 1000])
def test_scale_error_with_a_long_near_closed_stretch_is_rejected_at_l0(scale):
    cfg = load_thresholds()                             # the shipped rules: registered tolerance + bulk rule
    opening = opening_limits(cfg["thresholds"])
    assert opening.local
    rec = recording(10)
    s = rec.streams["width.right"]
    t = (np.asarray(s.axis.t_ns) - s.axis.t_ns[0]) / 1e9
    truth = true_opening(t)
    s.value = truth * scale                             # the encoder reports cm/mm, the source says metres
    near = truth < 1e-3
    assert np.ptp(t[near]) > 2.5 and near.mean() < 0.5  # over 2 s near-closed, yet a minority of samples
    assert np.all(s.value[near] <= opening.high)        # inside the range, yet 100-1000x too large

    r = evaluate_object(rec, "L0", cfg)
    c = checks(r)["l0_width_range"]
    assert r["decision"] == "drop"                      # the original implementation warned and released it
    assert c["status"] == "fail" and r["blocking"] == ["l0_width_range"]
    f = c["facts"]["streams"]["width.right"]
    assert f["beyond_fraction"] >= opening.reject_fraction and c["facts"]["reject_fraction"] == 0.5

    # Control: the rejection must not rest on the minimum segment length. With only the local cuts,
    # the near-closed stretch survives preparation at the shipped 2.0 s minimum, passes L1, and
    # carries openings far from the true ones.
    rec.invalid_intervals = list(rec.invalid_intervals) + out_of_range_intervals(rec, opening)
    cc = config()
    cc["segmentation"]["min_segment_s"] = 2.0
    segs, _ = prepare(rec, cc)
    assert segs and max((x.t_ns[-1] - x.t_ns[0]) / 1e9 for x in segs) >= 2.0
    assert evaluate_object(segs[0], "L1", cfg, recording=rec, convert_config=cc)["decision"] == "release"
    widths = np.concatenate([x.state[:, -1] for x in segs])
    assert widths.min() > 10 * truth[near].max()


def test_pipeline_stops_a_scale_error_at_l0_whatever_the_minimum_length(tmp_path, monkeypatch):
    original = SyntheticAdapter.normalize

    def normalize(self, ref):
        rec = original(self, ref)
        s = rec.streams["width.right"]
        t = (np.asarray(s.axis.t_ns) - s.axis.t_ns[0]) / 1e9
        v = np.asarray(s.value, float).copy()
        v[t >= t[-1] - 3.0] = NEAR_CLOSED_M             # near-closed for the last 3 s
        s.value = v * 1000                              # encoder in mm, declared metres
        s.raw = s.value.copy()
        return rec
    monkeypatch.setattr(SyntheticAdapter, "normalize", normalize)
    run = tmp_path / "run"
    p = experiment(tmp_path, TOL)                       # min_segment_s is only 0.5 s here
    jobs.run_experiment(str(p), run_dir=str(run), until="prepare")
    [r] = read_json(run / "recordings.json")
    assert (r["status"], r.get("stop")) == ("rejected", "L0")   # the original implementation prepared it
    assert r["l0"]["blocking"] == ["l0_width_range"]


def with_target_opening(rec):
    """A command-target record: the target opening is a second required opening stream."""
    rec.meta["action_type"] = "command_target"
    rec.streams["target_pose.right"] = copy.deepcopy(rec.streams["pose.right"])
    rec.streams["target_width.right"] = copy.deepcopy(rec.streams["width.right"])
    return rec


def test_each_required_opening_stream_is_judged_on_its_own():
    rec = with_target_opening(recording(4))
    target = rec.streams["target_width.right"]
    k = int(np.ceil(0.6 * len(target.value)))
    target.value[:k] = 0.2                              # 60% of the target opening beyond the tolerance
    c = checks(evaluate_object(rec, "L0", qc(TOL)))["l0_width_range"]
    assert c["status"] == "fail" and "target_width.right" in c["summary"]
    streams = c["facts"]["streams"]
    pooled = sum(f["beyond_tolerance"] for f in streams.values()) / sum(f["valid_samples"] for f in streams.values())
    assert pooled < 0.5                                 # pooled with the normal stream it would look local
    assert streams["width.right"]["beyond_fraction"] == 0 and streams["target_width.right"]["beyond_fraction"] >= 0.5


@pytest.mark.parametrize("missing, status", [(0, "fail"), (1, "warn")])
def test_the_reject_fraction_is_inclusive(missing, status):
    rec = recording(4)
    s = rec.streams["width.right"]
    if len(s.value) % 2:
        s.valid[-1] = False                             # an even number of valid samples, so exactly half exists
    n = int(s.valid.sum())
    k = n // 2 - missing
    s.value[:k] = 0.2
    c = checks(evaluate_object(rec, "L0", qc(TOL)))["l0_width_range"]
    assert c["status"] == status                        # exactly half fails; one sample fewer is still local
    f = c["facts"]["streams"]["width.right"]
    assert (f["valid_samples"], f["beyond_tolerance"]) == (n, k)


def test_without_a_tolerance_any_sample_outside_still_rejects():
    rec = recording(4)
    rec.streams["width.right"].value[5] = 0.2           # one sample: no tolerance, so no local handling
    c = checks(evaluate_object(rec, "L0", qc()))["l0_width_range"]
    assert c["status"] == "fail" and "no tolerance is registered" in c["summary"]


def units(**extra):
    return {"L0": {"units": {"gripper_range_m": [0.0, 0.103], "gripper_range_tolerance_m": 1e-4,
                             "gripper_range_tolerance_basis": "x", **extra}}}


def test_reject_fraction_defaults_to_half():
    assert opening_limits(units()).reject_fraction == 0.5
    assert opening_limits(units(gripper_range_reject_fraction=1)).reject_fraction == 1.0


@pytest.mark.parametrize("value", [0, -0.1, 1.5, True, float("nan"), "0.5", None])
def test_malformed_reject_fraction_is_rejected(value):
    with pytest.raises(ValueError, match="reject_fraction"):
        opening_limits(units(gripper_range_reject_fraction=value))
