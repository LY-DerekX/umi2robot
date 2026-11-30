"""Runs that will write LeRobot datasets refuse an AppleDouble volume before extracting anything."""
import os
from pathlib import Path

import pytest

from umi2robot.pipeline import jobs
from synthetic_experiment import count_dirs, experiment


def appledouble(monkeypatch):
    """What exFAT on macOS does with an extended attribute: a ._name companion beside the file."""
    def set_xattr(path, name, value):
        Path(path).with_name("._" + Path(path).name).write_bytes(b"\x00\x05\x16\x07")
    monkeypatch.setattr(jobs, "_set_xattr", set_xattr)


def test_write_phases_refuse_an_appledouble_volume_before_extracting(tmp_path, monkeypatch):
    appledouble(monkeypatch)
    p = experiment(tmp_path, episodes=1)
    run = tmp_path / "run"
    # Every SDK write used to fail on such a volume only after the whole extraction, reported as "No QC-released shards".
    with pytest.raises(ValueError, match="AppleDouble"):
        jobs.run_experiment(str(p), run_dir=str(run))
    assert count_dirs(run / "normalized") == 0 and not list(run.glob(".xattr-probe-*"))
    assert jobs.run_experiment(str(p), run_dir=str(run), until="extract")["counts"] == {"extracted": 1}


def test_a_volume_with_native_extended_attributes_passes(tmp_path):
    assert jobs.appledouble_volume(tmp_path) is False
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not os.environ.get("UMI2ROBOT_APPLEDOUBLE_DIR"),
                    reason="set UMI2ROBOT_APPLEDOUBLE_DIR to a directory on an exFAT volume to check the real probe")
def test_the_probe_detects_a_real_exfat_volume():
    assert jobs.appledouble_volume(os.environ["UMI2ROBOT_APPLEDOUBLE_DIR"]) is True
