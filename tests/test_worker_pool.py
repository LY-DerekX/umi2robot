"""Several workers: Ctrl-C stops promptly, and a recording that kills its worker does not abort the run.

Workers are spawned processes, so the fault is injected by a wrapper script at module level (it is re-imported
as __mp_main__ in every worker), not by monkeypatch.
"""
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from synthetic_experiment import count_dirs, experiment

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and signals")

WRAPPER = '''
import json, os, sys, time
from pathlib import Path
from umi2robot.testing import synthetic

_original = synthetic.SyntheticAdapter.normalize


def _patched(self, ref):
    seed = json.loads(Path(ref.path).read_text())["seed"]
    if seed == int(os.environ.get("UMI_TEST_CRASH_SEED", "-1")):
        os._exit(9)                           # like an out-of-memory kill or a native crash: no cleanup, no log
    time.sleep(float(os.environ.get("UMI_TEST_DELAY_S", "0")))
    return _original(self, ref)


synthetic.SyntheticAdapter.normalize = _patched

if __name__ == "__main__":
    from umi2robot.cli import main
    sys.exit(main())
'''


def start(tmp_path, args, **env):
    wrapper = tmp_path / "cli_wrapper.py"
    wrapper.write_text(WRAPPER)
    log = open(tmp_path / "cli.log", "w")
    return subprocess.Popen([sys.executable, str(wrapper), *map(str, args)], stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, env={**os.environ, **env})


def test_ctrl_c_stops_a_multi_worker_run_without_draining_the_queue(tmp_path):
    p = experiment(tmp_path, episodes=24, frames=30)
    run = tmp_path / "run"
    proc = start(tmp_path, ["extract", "--config", p, "--run", run, "--workers", 2], UMI_TEST_DELAY_S="0.5")
    deadline = time.time() + 120
    while count_dirs(run / "normalized") < 2 and time.time() < deadline and proc.poll() is None:
        time.sleep(0.05)
    assert count_dirs(run / "normalized") >= 2, (tmp_path / "cli.log").read_text()
    os.killpg(proc.pid, signal.SIGINT)                     # what a terminal Ctrl-C sends
    try:
        code = proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        pytest.fail("Ctrl-C did not stop the run")
    # Every recording was queued up front and the pool drained the whole queue before exiting.
    assert code == 130, (tmp_path / "cli.log").read_text()
    assert count_dirs(run / "normalized") <= 6             # done before SIGINT plus at most one per worker
    assert "Interrupted" in (tmp_path / "cli.log").read_text()


def test_a_worker_crash_is_isolated_and_recorded(tmp_path):
    p = experiment(tmp_path, episodes=4, frames=60)
    run = tmp_path / "run"
    proc = start(tmp_path, ["run", "--config", p, "--run", run, "--workers", 2, "--until", "extract"],
                 UMI_TEST_CRASH_SEED="2")
    proc.wait(timeout=300)
    log = (tmp_path / "cli.log").read_text()
    # It used to exit 2 with BrokenProcessPool: no summary, no recording named, and the same on every resume.
    assert proc.returncode == 3, log
    summary = json.loads((run / "summary.json").read_text())
    assert summary["counts"] == {"error": 1, "extracted": 3}
    [error] = summary["errors"]
    assert "WorkerCrashed" in error["error"] and error["source_file"].endswith("recording_002.json")
    record = json.loads((run / "logs" / f"recording_{error['recording_id']}.json").read_text())
    assert record["status"] == "error"


def test_a_pool_that_breaks_between_wait_and_submit_keeps_every_recording(monkeypatch):
    # submit() raises BrokenProcessPool once a worker has died, even before the running futures fail; that
    # escaped the crash handling and aborted the whole run.
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool
    from umi2robot.pipeline import jobs

    class FakePool:
        submits = 0

        def __init__(self, max_workers):
            self.broken = False

        def submit(self, fn, payload):
            FakePool.submits += 1
            if FakePool.submits == 3:
                self.broken = True
            if self.broken:
                raise BrokenProcessPool("a worker died")
            future = Future()
            future.set_result(fn(payload))
            return future

        def shutdown(self, wait=True, cancel_futures=False):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(jobs, "ProcessPoolExecutor", FakePool)
    monkeypatch.setattr(jobs, "_worker", lambda p: {"recording_id": p, "status": "extracted"})
    results = jobs._run_workers(["a", "b", "c", "d", "e"], 2)
    assert sorted(r["recording_id"] for r in results) == ["a", "b", "c", "d", "e"]
