"""Cross-module regressions from adapter/pipeline review; small local fixtures."""
from dataclasses import asdict, replace
import json

import pytest
import yaml

from umi2robot.adapters.base import RecordingRef
from umi2robot.configuration import config_path, read_json, read_yaml
from umi2robot.pipeline import jobs
from umi2robot.pipeline.sessions import read_sessions
from umi2robot.pipeline.state import StepStore, digest_path
from umi2robot.testing.synthetic import SyntheticAdapter, create_fixture


def experiment(tmp_path, episodes=2):
    raw = create_fixture(tmp_path / "raw", episodes=episodes, frames=100)
    cfg = {"id": "review", "source": {"name": "synthetic"},
           "data": {"root": raw}, "convert": read_yaml(config_path("convert/default.yaml")),
           "qc": read_yaml(config_path("qc/thresholds.yaml")), "workers": 1}
    cfg["convert"]["clock"]["reference"] = "synthetic_clock"
    # 30 Hz synthetic openings need the same 40 ms span as `umi2robot demo`.
    cfg["convert"]["interpolation"]["width_max_span_ms"] = 40
    cfg["qc"]["thresholds"]["L1"]["interp_span"]["width_max_ms"] = 40
    p = tmp_path / "experiment.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p, cfg


def segment_sessions(run):
    """recording_id -> session keys carried by its published aligned segments."""
    out = {}
    for d in (run / "segments").iterdir():
        if d.is_dir() and ".stale-" not in d.name and ".tmp-" not in d.name:
            out[d.name] = {read_json(d / sid / "meta.json")["source"]["session_key"]
                           for sid in read_json(d / "segments.json")}
    return out


def test_dataset_episodes_have_distinct_stable_worker_identity(tmp_path):
    a = RecordingRef(str(tmp_path), "so101", extra={"episode_index": 0})
    b = replace(a, extra={"episode_index": 1})
    assert jobs._recording_id(a) != jobs._recording_id(b)
    assert jobs._recording_id(a) == jobs._recording_id(replace(a, extra={**a.extra, "session_assignment": {"session_key": "new"}}))


def test_manifest_failure_has_nonzero_cli_exit(tmp_path, capsys):
    from umi2robot.cli import main
    (tmp_path / "realomni_manifest.csv").write_text("path,size_bytes\nmissing.mcap,12\n")
    assert main(["audit-manifest", str(tmp_path)]) != 0
    assert json.loads(capsys.readouterr().out)["failures"][0]["error"] == "missing"


def test_worker_fingerprint_error_is_recorded_not_raised(tmp_path, monkeypatch):
    (tmp_path / "logs").mkdir()
    ref = RecordingRef(str(tmp_path / "unreadable.json"), "synthetic")
    (tmp_path / "unreadable.json").write_text("{}")
    def denied(*args, **kwargs):
        raise PermissionError("fixture source inaccessible")
    monkeypatch.setattr(jobs, "digest_path", denied)
    result = jobs._worker(({"source": {"name": "synthetic"}}, str(tmp_path), asdict(ref), "extract", "test"))
    assert result["status"] == "error"
    assert "fixture source inaccessible" in result["error"]
    assert read_json(tmp_path / "logs" / f"recording_{result['recording_id']}.json")["status"] == "error"


def test_resume_invalidates_when_a_referenced_file_changes_in_place(tmp_path, monkeypatch):
    # A calibration or model file edited in place must invalidate extraction even though its
    # filename and the source recording did not change.
    p, cfg = experiment(tmp_path, episodes=1)
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"version": "a"}))
    cfg["source"]["calibration_file"] = str(calibration)
    p.write_text(yaml.safe_dump(cfg))
    calls = []
    class Calibrated(SyntheticAdapter):
        def normalize(self, ref):
            calls.append(ref.path)
            rec = super().normalize(ref)
            rec.meta["calibration_version"] = read_json(self.config["calibration_file"])["version"]
            return rec
    monkeypatch.setattr(jobs, "adapter_for", lambda c: Calibrated(c))
    monkeypatch.setattr(jobs, "code_fingerprint", lambda: "fixed-review-code")
    run = tmp_path / "run"
    first = jobs.run_experiment(str(p), run_dir=str(run), until="extract")
    assert first["counts"] == {"extracted": 1}
    jobs.run_experiment(run_dir=str(run), until="extract")
    assert len(calls) == 1
    calibration.write_text(json.dumps({"version": "b"}))
    jobs.run_experiment(run_dir=str(run), until="extract")
    assert len(calls) == 2
    [rid] = [r["recording_id"] for r in read_json(run / "recordings.json")]
    from umi2robot.schema.normalized import read_normalized
    assert read_normalized(str(run / "normalized" / rid)).meta["calibration_version"] == "b"


def test_old_right_hand_keys_fail_fast_when_loading_an_experiment(tmp_path):
    p, cfg = experiment(tmp_path, episodes=1)
    cfg["source"]["right_hand_filter"] = {"labels": None}
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="use_hands"):
        jobs.run_experiment(str(p), run_dir=str(tmp_path / "run"), until="extract")


def test_sessions_bind_across_tasks_and_rebind_after_rule_change(tmp_path, monkeypatch):
    p, cfg = experiment(tmp_path)
    cfg["source"]["session"] = {"gap_s": 7200}
    p.write_text(yaml.safe_dump(cfg))
    class AcrossTasks(SyntheticAdapter):
        def normalize(self, ref):
            rec = super().normalize(ref)
            rec.meta["task"] = rec.meta["task_family"] = "task_" + str(read_json(ref.path)["seed"])
            return rec
    monkeypatch.setattr(jobs, "adapter_for", lambda c: AcrossTasks(c))
    monkeypatch.setattr(jobs, "code_fingerprint", lambda: "fixed-review-code")
    run = tmp_path / "run"
    jobs.run_experiment(str(p), run_dir=str(run), until="prepare")
    before = read_sessions(str(run / "sessions.parquet"))
    assert len({r["task"] for r in before.values()}) == 2
    assert len({r["session_key"] for r in before.values()}) == 1
    assert segment_sessions(run) == {rid: {row["session_key"]} for rid, row in before.items()}
    extracted = {rid: digest_path(str(run / "normalized" / rid)) for rid in before}
    cfg["source"]["session"]["gap_s"] = 1800
    p.write_text(yaml.safe_dump(cfg))
    jobs.run_experiment(str(p), run_dir=str(run), until="prepare")
    after = read_sessions(str(run / "sessions.parquet"))
    assert len({r["session_key"] for r in after.values()}) == 2
    # The rule change re-binds prepared segments; it never re-extracts or rewrites source records.
    assert segment_sessions(run) == {rid: {row["session_key"]} for rid, row in after.items()}
    assert {rid: digest_path(str(run / "normalized" / rid)) for rid in after} == extracted
    assert not list((run / "normalized").glob("*.stale-*"))


def test_staged_expansion_reuses_finished_recordings(tmp_path, monkeypatch):
    # The table-wide session fingerprint used to be copied into every recording, so adding one
    # recording re-prepared (and past `write`, re-encoded) all earlier recordings.
    p, _ = experiment(tmp_path, episodes=3)
    monkeypatch.setattr(jobs, "code_fingerprint", lambda: "fixed-review-code")
    run = tmp_path / "run"
    assert jobs.run_experiment(str(p), run_dir=str(run), until="prepare", limit=2)["counts"] == {"prepared": 2}
    store = StepStore(str(run / "state.sqlite"))
    finished = {rid: (store.lookup(rid, "extract"), store.lookup(rid, "prepare")) for rid in segment_sessions(run)}
    assert len(finished) == 2
    assert jobs.run_experiment(str(p), run_dir=str(run), until="prepare", limit=3)["counts"] == {"prepared": 3}
    assert {rid: (store.lookup(rid, "extract"), store.lookup(rid, "prepare")) for rid in finished} == finished
    assert not list((run / "normalized").glob("*.stale-*")) and not list((run / "segments").glob("*.stale-*"))
    sessions = read_sessions(str(run / "sessions.parquet"))
    assert len(sessions) == 3
    assert segment_sessions(run) == {rid: {row["session_key"]} for rid, row in sessions.items()}
