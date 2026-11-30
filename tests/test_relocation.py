"""Moving a run directory, or AppleDouble/Finder files appearing, must not change identities or force rebuilds."""
import pytest

from umi2robot.configuration import code_fingerprint, read_json
from umi2robot.pipeline import jobs
from umi2robot.pipeline.state import StepStore, digest_path
from synthetic_experiment import experiment


def test_a_moved_run_directory_resumes_without_rebuilding(tmp_path):
    pytest.importorskip("lerobot")
    p = experiment(tmp_path, episodes=2)
    first = tmp_path / "runA"
    out = jobs.run_experiment(str(p), run_dir=str(first))
    assert out["status"] == "released"
    moved = tmp_path / "runB"
    first.rename(moved)
    again = jobs.run_experiment(run_dir=str(moved))
    # Every artifact used to be quarantined as tampered and rebuilt, and the merged version changed with the path.
    assert again["status"] == "released" and again["merged_version"] == out["merged_version"]
    assert not list(moved.rglob("*.stale-*"))
    assert again["merged_root"].startswith(str(moved.resolve()))
    store = StepStore(str(moved / "state.sqlite"))
    rid = read_json(moved / "recordings.json")[0]["recording_id"]
    assert all(store.lookup(rid, step)[3].startswith(str(moved.resolve())) for step in ("extract", "prepare", "write"))


def test_cached_training_episodes_follow_a_moved_run(tmp_path):
    pytest.importorskip("lerobot")
    from umi2robot.training.data import cache_dir, prepare_cache
    p = experiment(tmp_path, episodes=1)
    first = tmp_path / "runA"
    jobs.run_experiment(str(p), run_dir=str(first))
    merged = read_json(first / "merged.json")
    cached = prepare_cache(merged["merged_root"], merged["repo_id"], cache_dir(first, (32, 32), merged["merged_version"]),
                           image_size=(32, 32))
    moved = tmp_path / "runB"
    first.rename(moved)
    jobs.run_experiment(run_dir=str(moved))                 # refreshes merged.json for the new location
    merged = read_json(moved / "merged.json")
    again = prepare_cache(merged["merged_root"], merged["repo_id"], cache_dir(moved, (32, 32), merged["merged_version"]),
                          image_size=(32, 32))
    # Reused records kept the old absolute paths, so training read from a directory that no longer existed.
    assert again["identity"] == cached["identity"]
    assert all(r["path"].startswith(str(moved.resolve())) for r in again["episodes"])


def test_appledouble_companions_do_not_change_the_code_fingerprint(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    (package / "module.py").write_text("x = 1\n")
    before = code_fingerprint(package)
    (package / "._module.py").write_bytes(b"\x00\x05\x16\x07AppleDouble")
    # rglob("*.py") matched ._module.py: the same code had another identity on another volume or after dot_clean.
    assert code_fingerprint(package) == before


def test_appledouble_and_finder_files_are_not_artifact_content(tmp_path):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "data.bin").write_bytes(b"payload")
    digest = digest_path(str(artifact))
    (artifact / "._data.bin").write_bytes(b"\x00\x05\x16\x07 AppleDouble extended attributes")
    (artifact / ".DS_Store").write_bytes(b"finder")
    assert digest_path(str(artifact)) == digest
    (artifact / "data.bin").write_bytes(b"changed")
    assert digest_path(str(artifact)) != digest


def test_a_dot_underscore_file_that_is_not_appledouble_is_content(tmp_path):
    # The pinned SDK globs */*.parquet and reads ._file-000.parquet too: only genuine companions may be skipped.
    artifact = tmp_path / "artifact"
    (artifact / "data").mkdir(parents=True)
    (artifact / "data" / "file-000.parquet").write_bytes(b"PAR1 real")
    digest = digest_path(str(artifact))
    (artifact / "data" / "._file-000.parquet").write_bytes(b"PAR1 planted rows")
    assert digest_path(str(artifact)) != digest


def test_readback_refuses_dot_underscore_files_in_a_dataset(tmp_path):
    pytest.importorskip("lerobot")
    from umi2robot.convert.writer import validate_dataset
    p = experiment(tmp_path, episodes=1)
    out = jobs.run_experiment(str(p), run_dir=str(tmp_path / "run"))
    root = out["merged_root"]
    assert validate_dataset(root)["ok"]
    from pathlib import Path
    parquet = next(Path(root).glob("data/*/*.parquet"))
    parquet.with_name("._" + parquet.name).write_bytes(b"\x00\x05\x16\x07 copied from exFAT")
    check = validate_dataset(root)
    assert not check["ok"] and "._" in check["errors"]["readable"][0]
