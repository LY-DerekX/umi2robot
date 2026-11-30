"""A run directory keeps its recording selection; nothing widens to the whole source by accident."""
import json

import pytest

from umi2robot.adapters.base import RecordingRef
from umi2robot.cli import main
from umi2robot.configuration import read_json
from umi2robot.pipeline import jobs
from umi2robot.testing.synthetic import SyntheticAdapter
from synthetic_experiment import count_dirs, experiment


def test_resume_and_reconfigure_keep_the_saved_selection(tmp_path):
    p = experiment(tmp_path, episodes=3)
    run = tmp_path / "run"
    assert jobs.run_experiment(str(p), run_dir=str(run), until="extract", limit=1)["selected"] == 1
    # The documented restart (`run --run <dir>`) and re-passing --config used to select all 3 recordings.
    resumed = jobs.run_experiment(run_dir=str(run), until="extract")
    assert resumed["selected"] == 1
    assert resumed["selection"] == {"stages": None, "limit": 1, "all": False, "inherited": True}
    assert jobs.run_experiment(str(p), run_dir=str(run), until="extract")["selected"] == 1
    assert count_dirs(run / "normalized") == 1
    # Widening is explicit, and the wider selection is what later calls inherit.
    assert jobs.run_experiment(run_dir=str(run), until="extract", select_all=True)["selected"] == 3
    assert jobs.run_experiment(run_dir=str(run), until="extract")["selected"] == 3
    assert read_json(run / "selection.json")["all"] is True


def test_sessions_command_is_scoped(tmp_path, capsys):
    p = experiment(tmp_path, episodes=3)
    run = tmp_path / "run"
    assert main(["extract", "--config", str(p), "--run", str(run), "--limit", "1"]) == 0
    capsys.readouterr()
    # `sessions` had no selection flags and extracted every recording of the source.
    assert main(["sessions", "--run", str(run)]) == 0
    assert json.loads(capsys.readouterr().out)["selected"] == 1
    assert main(["sessions", "--run", str(run), "--limit", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["selected"] == 2


def test_run_directory_without_saved_selection_needs_an_explicit_one(tmp_path):
    p = experiment(tmp_path, episodes=2)
    run = tmp_path / "run"
    jobs.run_experiment(str(p), run_dir=str(run), until="extract", limit=1)
    (run / "selection.json").unlink()                     # as left by versions before selection.json existed
    with pytest.raises(ValueError, match="no saved selection"):
        jobs.run_experiment(run_dir=str(run), until="extract")
    assert jobs.run_experiment(run_dir=str(run), until="extract", limit=1)["selected"] == 1


def staged(monkeypatch):
    """Tag the synthetic recordings with alternating stages 1 and 2, like the RealOmni manifest's stage column."""
    original = SyntheticAdapter.list_recordings

    def listing(self, root, manifest=None):
        return [RecordingRef(r.path, r.source, r.task, {**r.extra, "stage": 1 + i % 2})
                for i, r in enumerate(original(self, root, manifest))]
    monkeypatch.setattr(SyntheticAdapter, "list_recordings", listing)


def test_a_new_run_of_a_multi_stage_manifest_needs_a_selection(tmp_path, monkeypatch):
    staged(monkeypatch)
    p = experiment(tmp_path, episodes=4)
    with pytest.raises(ValueError, match="--stages"):
        jobs.run_experiment(str(p), run_dir=str(tmp_path / "a"), until="extract")
    assert jobs.run_experiment(str(p), run_dir=str(tmp_path / "b"), until="extract", stages=[1])["selected"] == 2
    assert jobs.run_experiment(str(p), run_dir=str(tmp_path / "c"), until="extract", select_all=True)["selected"] == 4
    with pytest.raises(ValueError, match="cannot be combined"):
        jobs.run_experiment(str(p), run_dir=str(tmp_path / "d"), until="extract", stages=[1], select_all=True)


def test_a_defaulted_selection_is_not_kept_once_the_source_has_several_stages(tmp_path, monkeypatch):
    p = experiment(tmp_path, episodes=4)
    run = tmp_path / "run"
    assert jobs.run_experiment(str(p), run_dir=str(run), until="extract")["selected"] == 4    # one stage: all
    staged(monkeypatch)                                    # the manifest now spans stages 1 and 2
    with pytest.raises(ValueError, match="--stages"):
        jobs.run_experiment(run_dir=str(run), until="extract")
    assert jobs.run_experiment(run_dir=str(run), until="extract", stages=[1])["selected"] == 2


def test_an_inherited_selection_that_resolves_to_other_recordings_is_refused(tmp_path):
    import shutil
    p = experiment(tmp_path, episodes=3)
    run = tmp_path / "run"
    jobs.run_experiment(str(p), run_dir=str(run), until="extract", limit=2)
    raw = tmp_path / "raw"
    # A new file that sorts into the first two: the saved --limit 2 would silently drop recording_001.
    shutil.copy(raw / "recording_002.json", raw / "recording_000_late.json")
    with pytest.raises(ValueError, match="resolves to other recordings"):
        jobs.run_experiment(run_dir=str(run), until="extract")
    assert jobs.run_experiment(run_dir=str(run), until="extract", limit=2)["selected"] == 2
