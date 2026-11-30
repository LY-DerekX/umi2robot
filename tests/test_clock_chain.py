"""Every clock on the way to the reference is checked, not only a stream's own clock."""
import pytest
import yaml

from umi2robot.convert.prepare import prepare
from umi2robot.pipeline import jobs
from umi2robot.qc.runner import evaluate_object
from umi2robot.schema.normalized import TimeAxis
from umi2robot.testing.synthetic import SyntheticAdapter
from synthetic_experiment import experiment
from test_prepare_pipeline import config, recording


def relayed(**relay):
    """The test recording with the encoder mapped to the reference through an intermediate clock."""
    rec = recording()
    rec.clocks = {"pose": {"description": "reference"},
                  "encoder": {"to": "relay", "offset_ns": -100_000_000, "method": "measured"},
                  "relay": {"to": "pose", "offset_ns": 0, "method": "measured", **relay}}
    return rec


def time_check(rec, **ctx):
    report = evaluate_object(rec, "L0", **ctx)
    return report["decision"], next(r for r in report["results"] if r["id"] == "l0_time_semantics")


def test_a_relay_with_a_named_method_releases():
    decision, check = time_check(relayed())
    assert decision == "release" and check["status"] == "pass"
    segments, _ = prepare(relayed(), config())
    assert len(segments) == 1


def assert_held(rec):
    decision, check = time_check(rec)
    assert decision == "hold" and check["status"] == "insufficient" and "explicitly unverified" in check["summary"]
    with pytest.raises(ValueError, match="Unverified timestamp/clock specification"):
        prepare(rec, config())


@pytest.mark.parametrize("relay", [{"verified": False}, {"method": "unverified"}])
def test_an_unverified_hop_holds(relay):
    # Only the stream's own clock was checked: these chains released and were prepared.
    assert_held(relayed(**relay))


def test_an_unverified_reference_holds_when_no_stream_uses_it():
    rec = relayed()
    for name in ("pose.right", "image.right"):             # move every stream off the reference clock
        rec.streams[name].axis = TimeAxis(rec.streams[name].axis.t_ns, rec.streams[name].axis.semantics, "relay")
    rec.clocks["pose"]["verified"] = False
    assert_held(rec)


def test_unverified_clocks_lists_each_problem_on_the_path():
    from umi2robot.convert.prepare import unverified_clocks
    clocks = {"a": {"to": "b", "method": "measured"}, "b": {"to": "c", "method": "unknown", "verified": False},
              "c": {"verified": False}}
    assert unverified_clocks("a", "c", clocks) == ["clock 'b' is explicitly unverified",
                                                   "clock mapping 'b' -> 'c' names no evidenced method",
                                                   "clock 'c' is explicitly unverified"]
    with pytest.raises(ValueError, match="No evidenced"):
        unverified_clocks("a", "z", clocks)


def test_pipeline_l0_walks_the_convert_reference(tmp_path, monkeypatch):
    # The streams share one clock, so L0 used that clock as its reference and never walked the chain that
    # prepare used (convert.clock.reference first): an unverified hop was released.
    original = SyntheticAdapter.normalize

    def normalize(self, ref):
        rec = original(self, ref)
        rec.clocks = {"synthetic_clock": {"to": "relay", "method": "measured", "offset_ns": 0, "verified": True},
                      "relay": {"to": "world", "method": "measured", "offset_ns": 0, "verified": False},
                      "world": {"description": "experiment reference", "verified": True}}
        return rec
    monkeypatch.setattr(SyntheticAdapter, "normalize", normalize)
    p = experiment(tmp_path, episodes=1)
    cfg = yaml.safe_load(p.read_text())
    cfg["convert"]["clock"]["reference"] = "world"
    p.write_text(yaml.safe_dump(cfg))
    out = jobs.run_experiment(str(p), run_dir=str(tmp_path / "run"), until="prepare")
    assert out["counts"] == {"hold": 1}
