"""Manifest-driven, bounded parallel extraction/conversion with durable recovery.

Each worker owns a recording. SQLite stores only verified, atomically published
artifacts. The parent serializes manifest writes; one run lock prevents concurrent
invocations from racing to publish a release.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import asdict
import csv
import json
import os
from pathlib import Path
import time
import traceback
import uuid

from ..configuration import (atomic_json, read_json, read_yaml, resolve_path, code_fingerprint, resolve_source_paths,
                             resolve_convert_paths)
from .state import StepStore, fingerprint, digest_path, recover, staging, publish, write_provenance
from .release import ReleaseRow, write_manifest, read_manifest, training_episodes, effective_hours_by_task
from ..schema.hands import hand_label

PHASES = ("extract", "prepare", "write", "merge", "validate", "release")
WRITE_PHASES = ("write", "merge", "validate", "release")       # phases that run the LeRobot SDK writer
SELECTION = "selection.json"


def adapter_for(config):
    name = config.get("name", "realomni")
    if name == "realomni":
        from ..adapters.realomni import RealOmniAdapter
        return RealOmniAdapter(config)
    if name in ("determ", "determ_v1"):
        from ..adapters.determ import DetermAdapter
        return DetermAdapter(config)
    if name == "so101":
        from ..adapters.so101 import SO101Adapter
        return SO101Adapter(config)
    if name == "synthetic":
        from ..testing.synthetic import SyntheticAdapter
        return SyntheticAdapter(config)
    raise ValueError(f"Unknown source adapter: {name}")


REMOVED_SOURCE_KEYS = ("require_independent_right_hand", "require_right_hand_independent", "right_hand_filter")


def load_experiment(path):
    path = Path(path).resolve()
    cfg = read_yaml(path)
    out = dict(cfg)
    out["config_path"] = str(path)
    for key in ("source", "convert", "qc"):
        value = cfg[key]
        out[key] = read_yaml(resolve_path(value, path.parent)) if isinstance(value, str) else value
    if "robot_qc" in cfg:
        stage = cfg["robot_qc"]
        if not isinstance(stage, dict) or set(stage) != {"config"} or not isinstance(stage["config"], str) or not stage["config"].strip():
            raise ValueError("experiment.robot_qc requires a config path")
        out["robot_qc"] = {"config": str(resolve_path(stage["config"], path.parent))}
    if "data" not in out:
        raise ValueError("experiment.data is required")
    out["data"] = dict(out["data"])
    out["data"]["root"] = str(resolve_path(out["data"]["root"], path.parent))
    source_parent = resolve_path(cfg["source"], path.parent).parent if isinstance(cfg["source"], str) else path.parent
    convert_parent = resolve_path(cfg["convert"], path.parent).parent if isinstance(cfg["convert"], str) else path.parent
    # The same resolution the acceptance check applies to the files it references (acceptance/service.py).
    out["source"] = resolve_source_paths({**out["source"], "root": out["data"]["root"]}, source_parent, path.parent)
    out["convert"] = resolve_convert_paths(out["convert"], convert_parent)
    stale = [k for k in REMOVED_SOURCE_KEYS if k in out["source"]]
    if stale:
        # The right-hand independence gate is gone; silently ignoring it would change what a config means.
        raise ValueError(f"Source config keys {stale} were removed with the move to both hands: use `use_hands`")
    if out.get("reviews"):
        out["reviews"] = {k: str(resolve_path(v, path.parent)) if isinstance(v, str) else v
                          for k, v in dict(out["reviews"]).items()}
    return out


def opening_reviews(cfg) -> dict:
    """Reviewed labels for openings that never change: recording ID or relative MCAP path -> label.

    Applied at L0 in memory, like the session binding, so labelling a recording never re-extracts
    a source. The labels file's digest travels with every conclusion that used it.
    """
    path = (cfg.get("reviews") or {}).get("opening_constant")
    if not path:
        return {}
    from ..configuration import sha256_file
    from ..qc.checks.l0_raw import review_label
    labels = (read_json(path) if str(path).lower().endswith(".json") else read_yaml(path)) or {}
    if not isinstance(labels, dict):
        raise ValueError("reviews.opening_constant must map recording IDs or relative MCAP paths to labels")
    for label in labels.values():
        review_label(label)
    return {"source": str(path), "sha256": sha256_file(path), "labels": labels}


def recording_exclusions(cfg) -> dict:
    """Recordings excluded on review, each with a reason: recording ID or relative MCAP path -> reason.

    Meant for sources that keep failing to process (for example a truncated MCAP). A processing error
    otherwise blocks the release, because an unprocessed recording is neither a QC decision nor a
    recorded exclusion. Excluded recordings are listed in release/outcomes.json with this file's digest.
    """
    path = (cfg.get("reviews") or {}).get("recording_exclusions")
    if not path:
        return {}
    from ..configuration import sha256_file
    entries = (read_json(path) if str(path).lower().endswith(".json") else read_yaml(path)) or {}
    if not isinstance(entries, dict) or any(not isinstance(v, str) or not v.strip() for v in entries.values()):
        raise ValueError("reviews.recording_exclusions must map recording IDs or relative MCAP paths to a non-empty reason")
    return {"source": str(path), "sha256": sha256_file(path), "reasons": {str(k): v.strip() for k, v in entries.items()}}


def resolve_selection(root, stages=None, limit=None, select_all=False):
    """Which recordings a call works on: explicit flags, else the run directory's saved selection.

    Explicit --stages/--limit/--all define the whole selection, and every call saves it in selection.json.
    Without them a call inherits the saved selection, so `run --run <dir>`, re-passing --config or `sessions`
    keep the scope instead of widening to the whole manifest. Returns (selection, inherited); selection is
    None for a fresh run directory without flags, which run_experiment resolves after listing the source.
    """
    if select_all and (stages is not None or limit is not None):
        raise ValueError("--all cannot be combined with --stages or --limit")
    if stages is not None and not len(stages):
        raise ValueError("stages must list at least one stage")
    if limit is not None and (isinstance(limit, bool) or limit < 1):
        raise ValueError("limit must be positive")
    if stages is not None or limit is not None or select_all:
        return {"stages": sorted({int(s) for s in stages}) if stages is not None else None,
                "limit": limit, "all": bool(select_all), "implicit": False}, False
    saved = Path(root) / SELECTION
    if saved.is_file():
        s = read_json(saved)
        # "recordings": the IDs the selection resolved to when saved; an inherited selection must resolve the same.
        return {"stages": s.get("stages"), "limit": s.get("limit"), "all": bool(s.get("all")),
                "implicit": bool(s.get("implicit")), "recordings": s.get("recordings")}, True
    if (Path(root) / "recordings.json").exists():
        raise ValueError(f"{root} holds results of an earlier run but no saved selection ({SELECTION}, added later): "
                         "pass --stages/--limit for the recordings it covered, or --all for every recording")
    return None, False


def _apply_selection(refs, selection):
    if selection["stages"]:
        refs = [r for r in refs if int(r.extra.get("stage", 3)) in selection["stages"]]
    if selection["limit"] is not None:
        refs = refs[:selection["limit"]]
    return refs


def _set_xattr(path: str, name: str, value: bytes) -> None:
    if hasattr(os, "setxattr"):                          # Linux
        os.setxattr(path, name, value)
        return
    import ctypes
    import ctypes.util
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    call = libc.setxattr                                 # macOS: path, name, value, size, position, options
    call.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int]
    call.restype = ctypes.c_int
    if call(os.fsencode(path), name.encode(), value, len(value), 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), path)


def appledouble_volume(directory) -> bool:
    """True when the volume keeps extended attributes in ``._name`` companion files (exFAT/FAT/SMB on macOS).

    Deleting a file there deletes its companion too, so the pinned LeRobot SDK's shutil.rmtree of its temporary
    frames raises FileNotFoundError, and its ``glob('*/*.parquet')`` reads ``._*.parquet`` companions as data.
    macOS tags files written from many apps with ``com.apple.provenance``, so ordinary writes create companions.
    """
    probe = Path(directory) / f".xattr-probe-{uuid.uuid4().hex[:8]}"
    probe.mkdir()
    try:
        target = probe / "probe"
        target.write_bytes(b"0")
        try:
            # Linux accepts only namespaced names such as user.*; macOS has no namespaces.
            _set_xattr(str(target), "user.umi2robot.probe" if hasattr(os, "setxattr") else "org.umi2robot.probe", b"1")
        except (OSError, AttributeError):
            pass                                         # no extended attributes: nothing can create companions
        return any(name.startswith("._") for name in os.listdir(probe))
    finally:
        for name in os.listdir(probe):
            try:
                os.unlink(probe / name)
            except FileNotFoundError:
                pass                                     # a companion disappears with its primary file
        probe.rmdir()


def source_dependencies(source, base=None):
    """Content identities of referenced labels, robot models and calibration.

    Updating a CSV or URDF in place must invalidate extraction even when its
    filename and the source recording did not change. Raw directories are not
    traversed here; their per-recording identities are tracked separately.
    """
    from ..configuration import sha256_file
    found = {}
    extensions = {".yaml", ".yml", ".json", ".csv", ".urdf", ".toml"}
    def walk(value, parent):
        if isinstance(value, dict):
            for key, child in value.items():
                if key != "root":
                    walk(child, parent)
        elif isinstance(value, list):
            for child in value:
                walk(child, parent)
        elif isinstance(value, str) and "://" not in value and Path(value).suffix.lower() in extensions:
            path = resolve_path(value, parent).resolve()
            if str(path) in found:
                return
            found[str(path)] = sha256_file(path) if path.is_file() else "MISSING"
            if path.is_file() and path.suffix.lower() in {".yaml", ".yml", ".json"}:
                walk(read_json(path) if path.suffix.lower() == ".json" else read_yaml(path), path.parent)
    walk(source, Path(base or Path.cwd()))
    return found


@contextmanager
def run_lock(run_dir):
    import fcntl
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(run_dir) / ".run.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"Another process owns run {run_dir}") from e
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def audit_manifest(root, manifest="realomni_manifest.csv", content_hash=False):
    """No decoding: existence/size checks, optionally SHA256 for every file."""
    from ..configuration import sha256_file
    root = Path(root).resolve()
    manifest = resolve_path(manifest, root)
    with open(manifest, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    checked, failures, seen = [], [], set()
    for row in rows:
        rel = row.get("path") or row.get("relative_path") or row.get("file")
        if not rel:
            raise ValueError(f"Manifest requires path column; got {list(row)}")
        p = (root / rel).resolve()
        if not p.is_relative_to(root):
            raise ValueError(f"Path escapes dataset root: {rel}")
        item = {"path": rel, "exists": p.is_file()}
        if rel in seen:
            failures.append({"path": rel, "error": "duplicate path"})
        seen.add(rel)
        expected = row.get("size") or row.get("size_bytes") or row.get("bytes")
        if p.is_file():
            item["bytes"] = p.stat().st_size
            if expected and int(expected) != item["bytes"]:
                failures.append({"path": rel, "error": "size mismatch", "expected": int(expected), "actual": item["bytes"]})
            if content_hash:
                item["sha256"] = sha256_file(p)
                if row.get("sha256") and row["sha256"] != item["sha256"]:
                    failures.append({"path": rel, "error": "SHA256 mismatch"})
        else:
            failures.append({"path": rel, "error": "missing"})
        checked.append(item)
    return {"files": len(rows), "mcap_files": sum(x["path"].endswith(".mcap") for x in checked),
            "bytes": sum(x.get("bytes", 0) for x in checked), "failures": failures,
            "verification": "sha256" if content_hash else "existence_and_size_only", "items": checked}


def _limits(convert):
    age = (convert.get("view") or {}).get("command_max_age_ms")
    return dict(max_image_offset_ns=int(convert["image"]["max_offset_ms"] * 1e6),
                max_pose_span_ns=int(convert["interpolation"]["pose_max_span_ms"] * 1e6),
                max_width_span_ns=int(convert["interpolation"]["width_max_span_ms"] * 1e6),
                min_length_s=float(convert["segmentation"]["min_segment_s"]),
                max_command_age_ns=None if age is None else int(age * 1e6))


def _recording_id(ref):
    return ref.pipeline_id


def _extraction_source(source):
    # Session grouping rules act after extraction; changing them must not re-decode sources.
    return {k: v for k, v in source.items() if k != "session"}


def _extraction_extra(extra):
    return {k: v for k, v in extra.items() if k != "session_assignment"}


def _safe_dataset(path):
    from ..convert.writer import validate_dataset
    try:
        return bool(validate_dataset(path)["ok"])
    except Exception:
        return False


def _safe_normalized(path):
    from ..schema.normalized import read_normalized
    try:
        return not read_normalized(path).validate()
    except Exception:
        return False


def _safe_segments(path, limits):
    from ..schema.segment import read_segment
    try:
        idx = read_json(Path(path) / "segments.json")
        return all(not read_segment(str(Path(path) / i)).validate(**limits) for i in idx)
    except Exception:
        return False


def _worker(payload):
    """Picklable worker; all outcomes, including rejected recordings, are recorded."""
    cfg, run, ref_dict, until, code = payload
    from ..adapters.base import RecordingRef
    from ..schema.normalized import read_normalized, write_normalized
    from ..schema.segment import read_segment, write_segment
    from ..convert.prepare import prepare
    from ..qc.limits import opening_limits, out_of_range_intervals
    from ..qc.runner import evaluate_object
    from ..qc.report import render

    ref = RecordingRef(**ref_dict)
    rid = _recording_id(ref)
    root = Path(run)
    store = StepStore(str(root / "state.sqlite"))
    result = {"recording_id": rid, "source_file": ref.path, "source_fp": "",
              "status": "pending", "segments": [], "timing": {}}
    started = time.monotonic()
    try:
        if not Path(ref.path).exists():
            raise FileNotFoundError(ref.path)
        source_fp = digest_path(ref.path, fast=not cfg.get("hash_raw_content", False))
        result["source_fp"] = source_fp
        source_cfg, extra = _extraction_source(cfg["source"]), _extraction_extra(ref.extra)
        adapter = adapter_for(source_cfg)
        norm_path = root / "normalized" / rid
        norm_cfg = fingerprint(source_cfg, extra, cfg.get("source_dependencies", {}))
        state = recover(store, rid, "extract", source_fp, norm_cfg, code, str(norm_path), _safe_normalized)
        if state not in ("done", "registered"):
            from dataclasses import replace
            rec = adapter.normalize(replace(ref, extra={**extra, "_pipeline_recording_id": rid}))
            rec.recording_id = rid
            rec.meta.update(source_file=str(Path(ref.path).resolve()), source=ref.source, source_fp=source_fp)
            with staging(str(norm_path)) as tmp:
                write_normalized(rec, tmp)
                write_provenance(tmp, rid, "extract", source_fp, norm_cfg, code)
                publish(tmp, str(norm_path))
            store.record(rid, "extract", source_fp, norm_cfg, code, str(norm_path))
        rec = read_normalized(str(norm_path))
        # The session table spans all recordings and is built after extraction. Apply only this
        # recording's own assignment, in memory; the extracted artifact never depends on it.
        binding = ref.extra.get("session_assignment") or {}
        if binding:
            rec.meta.update(binding)
        elif until != "extract":
            raise ValueError("Session assignment is missing; sessions are established before preparation")
        reviews = opening_reviews(cfg)
        labels = reviews.get("labels", {})
        label = labels.get(rid, labels.get(ref.extra.get("relative_path")))
        review = None
        if label:
            # One label for the recording, or one per hand ({left: ..., right: ...}).
            review = {"by_hand" if isinstance(label, dict) else "label": label,
                      "source": reviews["source"], "sha256": reviews["sha256"]}
        # The reference prepare will use (convert.clock.reference first), so L0 walks the same clock chain.
        l0 = evaluate_object(rec, "L0", cfg["qc"], source_config=cfg["source"], source_file=ref.path,
                             purpose=cfg["qc"].get("purpose"), opening_review=review,
                             reference_clock=(cfg["convert"].get("clock") or {}).get("reference"))
        render(l0, str(root / "qc" / "L0" / rid))
        result.update(normalized=str(norm_path), l0=l0, meta=rec.meta)
        result["timing"]["extract_s"] = time.monotonic() - started
        if l0["decision"] != "release":
            result.update(status="hold" if l0["decision"] == "hold" else "rejected", stop="L0")
            return result
        if until == "extract":
            result["status"] = "extracted"
            return result
        seg_root = root / "segments" / rid
        norm_fp = digest_path(str(norm_path))
        prep_cfg = fingerprint(cfg["convert"], binding, cfg.get("convert_dependencies", {}))
        opening = opening_limits(cfg["qc"].get("thresholds"))
        if opening.local:
            # A registered tolerance turns samples beyond it into point invalid intervals for prepare,
            # in memory like the session binding; the extracted artifact never changes. A different
            # tolerance therefore needs a different preparation fingerprint.
            rec.invalid_intervals = list(rec.invalid_intervals) + out_of_range_intervals(rec, opening)
            prep_cfg = fingerprint(cfg["convert"], binding, cfg.get("convert_dependencies", {}), opening.as_dict())
        limits = _limits(cfg["convert"])
        state = recover(store, rid, "prepare", norm_fp, prep_cfg, code, str(seg_root),
                        lambda p: _safe_segments(p, limits))
        if state not in ("done", "registered"):
            segments, report = prepare(rec, cfg["convert"], cfg["convert"].get("view"))
            with staging(str(seg_root)) as tmp:
                ids = []
                for seg in segments:
                    seg.source.update(recording_id=rid, source_file=ref.path)
                    write_segment(seg, str(Path(tmp) / seg.segment_id), **limits)
                    ids.append(seg.segment_id)
                atomic_json(Path(tmp) / "segments.json", ids)
                atomic_json(Path(tmp) / "preparation.json", report)
                write_provenance(tmp, rid, "prepare", norm_fp, prep_cfg, code)
                publish(tmp, str(seg_root))
            store.record(rid, "prepare", norm_fp, prep_cfg, code, str(seg_root))
        segments = [read_segment(str(seg_root / sid)) for sid in read_json(seg_root / "segments.json")]
        accepted, l1s = [], {}
        for seg in segments:
            l1 = evaluate_object(seg, "L1", cfg["qc"], recording=rec, convert_config=cfg["convert"])
            render(l1, str(root / "qc" / "L1" / seg.segment_id))
            l1s[seg.segment_id] = l1
            result["segments"].append({"segment_id": seg.segment_id, "path": str(seg_root / seg.segment_id),
                                       "fingerprint": digest_path(str(seg_root / seg.segment_id)), "l1": l1})
            if l1["decision"] == "release":
                accepted.append(seg)
        result["timing"]["prepare_s"] = time.monotonic() - started - result["timing"]["extract_s"]
        if not accepted:
            result.update(status="rejected", stop="L1", reason="No usable segments; see preparation.json")
            return result
        if until == "prepare":
            result["status"] = "prepared"
            return result
        from ..convert.writer import write_shard
        shard = root / "lerobot" / "shards" / rid
        write_fp = fingerprint([(s.segment_id, digest_path(str(seg_root / s.segment_id))) for s in accepted])
        writer_cfg = fingerprint(cfg["convert"].get("lerobot"), cfg["convert"].get("image"))
        state = recover(store, rid, "write", write_fp, writer_cfg, code, str(shard), _safe_dataset)
        if state not in ("done", "registered"):
            # One frame source per hand's wrist camera.
            sources = {s.segment_id: {h: adapter.open_frames(rec, stream) for h, stream in s.image_streams().items()}
                       for s in accepted}
            wc = {**cfg["convert"], "qc_config": cfg["qc"], "provenance": {"item": rid, "step": "write", "input_fp": write_fp,
                   "config_fp": writer_cfg, "code_version": code}}
            wr = write_shard(accepted, sources, str(shard), repo_id=f"local/{rid}", config=wc,
                             l1_verdicts=l1s)
            atomic_json(root / "logs" / f"writer_{rid}.json", wr)
            store.record(rid, "write", write_fp, writer_cfg, code, str(shard))
        result.update(status="written", shard=str(shard))
        result["timing"]["total_s"] = time.monotonic() - started
        return result
    except Exception as e:
        result.update(status="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        return result
    except BaseException:
        result["status"] = "interrupted"                  # Ctrl-C: the staging directory has been removed
        raise
    finally:
        atomic_json(root / "logs" / f"recording_{rid}.json", result)


def _crash_result(payload, error):
    """The result of a recording whose worker process died: its own log was never written."""
    from ..adapters.base import RecordingRef
    _, run, ref_dict, _, _ = payload
    ref = RecordingRef(**ref_dict)
    rid = _recording_id(ref)
    result = {"recording_id": rid, "source_file": ref.path, "source_fp": "", "status": "error", "segments": [],
              "timing": {}, "error": f"WorkerCrashed: the worker process died while processing this recording ({error}), "
                                    "for example an out-of-memory kill or a crash in a native decoder; "
                                    "rerun it alone with --workers 1 to see where"}
    atomic_json(Path(run) / "logs" / f"recording_{rid}.json", result)
    return result


def _isolated(payload):
    with ProcessPoolExecutor(max_workers=1) as solo:
        try:
            return solo.submit(_worker, payload).result()
        except BrokenProcessPool as e:
            return _crash_result(payload, e)


def _run_workers(payloads, count_workers, progress=None):
    """Run _worker for every payload and return the results (in completion order).

    With several workers only as many recordings as workers are in flight, so Ctrl-C starts no new recording:
    the call waits only for the running ones, and a terminal Ctrl-C interrupts those too. Submitting every
    recording up front used to make Ctrl-C wait for the whole queue. A worker process that dies (out-of-memory
    kill, native crash) breaks the pool: the recordings that were in flight are rerun one at a time in a fresh
    process, the one that kills its worker again is recorded as an error, and the remaining work continues.
    """
    results = []

    def done(result):
        results.append(result)
        if progress:
            progress(len(results), result)

    if count_workers == 1:
        for p in payloads:
            done(_worker(p))
        return results
    queue = deque(payloads)
    idle_breaks = 0
    while queue:
        suspects, running, broken = [], {}, False
        pool = ProcessPoolExecutor(max_workers=count_workers)
        try:
            while not broken and (queue or running):
                while queue and len(running) < count_workers:
                    p = queue.popleft()
                    try:
                        running[pool.submit(_worker, p)] = p
                    except BrokenProcessPool:            # a worker died after the last wait returned
                        queue.appendleft(p)
                        broken = True
                        break
                if broken or not running:
                    break
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for f in finished:
                    p = running.pop(f)
                    try:
                        done(f.result())
                    except BrokenProcessPool:
                        suspects.append(p)
                        broken = True
            # A broken pool fails the other running futures promptly; keep any that finished first.
            for f in list(running):
                p = running.pop(f)
                try:
                    done(f.result())
                except BrokenProcessPool:
                    suspects.append(p)
        except BaseException:
            for f in running:
                f.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=True, cancel_futures=True)
        if broken and not suspects:
            idle_breaks += 1                             # a worker died with no recording in flight
            if idle_breaks >= 3:
                raise RuntimeError("Worker processes keep dying with no recording in flight; "
                                   "check memory limits or rerun with --workers 1")
        else:
            idle_breaks = 0
        for p in suspects:
            done(_isolated(p))
    return results


def _write_outcomes(root, results, excluded, exclusions, merged_version):
    """One line per selected recording, including errors and review exclusions that have no manifest row.

    Written only by calls that also rewrite the release manifest, stamped with the merged version they produced
    (None when blocked before merging), so an extract-only call cannot change what a release is said to contain.
    """
    lines = [{"recording_id": r["recording_id"], "source_file": r["source_file"], "status": r["status"],
              "stop": r.get("stop"), "reason": r.get("reason"),
              "error": str(r["error"]).splitlines()[0][:500] if r.get("error") else None} for r in results]
    atomic_json(Path(root) / "release" / "outcomes.json",
                {"merged_version": merged_version, "recordings": lines + list(excluded),
                 "exclusions": {k: exclusions[k] for k in ("source", "sha256")} if exclusions else None})


def _retire_train_episodes(root, keep=None):
    """train_episodes_<version>.json is the release record smoke and offline trust. Keep only the one the
    manifest just written supports: a later blocked attempt of the same version must not leave it behind."""
    for p in (Path(root) / "release").glob("train_episodes_*.json"):
        if keep is None or p.name != f"train_episodes_{keep}.json":
            p.unlink()


def _blocked_reason(results):
    counts = Counter(r["status"] for r in results)
    parts = [f"{counts[s]} {s}" for s in ("hold", "rejected") if counts.get(s)]
    return "No QC-released shards" + (f" ({', '.join(parts)})" if parts else "") + "; inspect per-recording L0/L1 reports"


def evidence_expected(cfg, source, device, opening):
    """Expected evidence versions of a source/device for this experiment.

    References in the source config are resolved from the experiment's directory, not from wherever the command
    was started: from another directory, items such as gripper_unit lost their registered version.
    """
    from .evidence import expected_versions
    return expected_versions(source, cfg["source"], [device], opening=opening, base_dir=Path(cfg["config_path"]).parent)


def _release_rows(records, cfg):
    from ..schema.segment import read_segment
    from .evidence import load_registry, covered_items
    from .release import evidence_level
    evidence_dir = cfg.get("evidence_dir")
    registry = load_registry(str(resolve_path(evidence_dir, Path(cfg["config_path"]).parent))) if evidence_dir else {}
    from ..qc.limits import opening_limits
    opening = opening_limits(cfg["qc"].get("thresholds"))
    rows = []
    for rec in records:
        meta = rec.get("meta", {})
        device = str(meta.get("device_version", "unknown"))
        source = meta.get("source", cfg["source"].get("name", "realomni"))
        expected = evidence_expected(cfg, source, device, opening)
        items = covered_items(registry, expected)
        for i in rec.get("segments", []):
            seg = read_segment(i["path"])
            l0, l1 = rec["l0"], i["l1"]
            good = l1["decision"] == "release" and rec["status"] == "written"
            rows.append(ReleaseRow(segment_id=seg.segment_id, recording_id=rec["recording_id"], source=source,
                source_file=rec["source_file"], device_version=device, hand=hand_label(seg.hands), task=seg.task,
                t_start_ns=int(seg.t_ns[0]), t_end_ns=int(seg.t_ns[-1]), duration_s=(len(seg.t_ns)-1)/seg.fps,
                purpose=cfg["qc"].get("purpose", "realomni_round1"), source_fp=rec["source_fp"], segment_fp=i["fingerprint"],
                l0_verdict=l0["verdict"], l0_rule_version=l0["rule_version"], l0_input_fp=rec["source_fp"],
                l1_verdict=l1["verdict"], l1_rule_version=l1["rule_version"], l1_input_fp=i["fingerprint"],
                shard_id=rec["recording_id"] if good else "", evidence_items=items,
                evidence_level=evidence_level(items, device, source, cfg["qc"].get("evidence", {})),
                exclude_reason="" if good else f"{rec['status']}; L1={l1['verdict']}",
                session_key=meta.get("session_key", ""), session_method=meta.get("session_method", ""),
                scene=meta.get("scene", ""), task_family=meta.get("task_family", seg.task), chunk=meta.get("chunk", "")))
    return rows


def _finish_release_summary(root, summary, robot_setup, workers):
    """Publish the release decision and screen its ticket under the same run lock."""
    if robot_setup is None:
        atomic_json(root / "summary.json", summary)
        return summary

    stage = {"config": robot_setup}
    summary["robot_qc"] = stage
    if summary.get("status") != "released":
        stage.update(status="skipped", reason="dataset_not_released")
        atomic_json(root / "summary.json", summary)
        return summary

    def save_status():
        atomic_json(root / "summary.json", summary)
        atomic_json(root / "progress.json", {"phase": "robot_qc", "status": stage["status"],
                                             "merged_version": summary["merged_version"]})

    stage["status"] = "running"
    save_status()  # The reader verifies the published summary and versioned episode ticket.
    try:
        from ..robot.quality import _run_robot_qc_locked
        result = _run_robot_qc_locked(root, robot_setup, workers=workers)
        report = (Path(result["output"]) / "summary.json").relative_to(root)
        stage.update(result, status="completed", report=report.as_posix())
    except KeyboardInterrupt:
        stage["status"] = "interrupted"
        save_status()
        raise
    except Exception as exc:
        stage.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    save_status()
    return summary


def run_experiment(config_path=None, *, run_dir=None, until="release", workers=None, limit=None, stages=None,
                   select_all=False, robot_qc_config=None):
    """Run the pipeline up to `until` on the selected recordings.

    Selection: explicit stages/limit/select_all, else the selection saved in the run directory (see
    resolve_selection). A new run of a manifest split into several stages needs an explicit selection, so a
    forgotten --stages never starts the whole dataset.
    """
    if until not in PHASES:
        raise ValueError(f"until must be one of {PHASES}")
    if config_path:
        cfg = load_experiment(config_path)
    elif run_dir:
        cfg = read_json(Path(run_dir) / "config.json")
    else:
        raise ValueError("Provide an experiment configuration or an existing run directory")
    if robot_qc_config is not None:
        if until != "release":
            raise ValueError("--robot-qc-config requires running through release")
        cfg["robot_qc"] = {"config": str(Path(robot_qc_config).expanduser().resolve())}
    robot_setup = (cfg.get("robot_qc") or {}).get("config") if until == "release" else None
    from ..qc.limits import opening_limits
    opening_limits(cfg["qc"].get("thresholds"))       # fail fast: malformed, unevidenced or repeated opening range
    opening_reviews(cfg)                              # fail fast: unknown opening review labels
    exclusions = recording_exclusions(cfg)            # fail fast: malformed exclusion reviews
    cfg["source_dependencies"] = source_dependencies(cfg["source"], Path(cfg["config_path"]).parent)
    cfg["convert_dependencies"] = source_dependencies(cfg["convert"], Path(cfg["config_path"]).parent)
    root = Path(run_dir or resolve_path(cfg.get("run_root", "runs"), Path(cfg["config_path"]).parent) / cfg.get("id", "run"))
    root = root.resolve()
    count_workers = int(workers if workers is not None else cfg.get("workers", 1))
    if count_workers < 1:
        raise ValueError("workers must be positive")
    with run_lock(root):
        for sub in ("normalized", "segments", "qc/L0", "qc/L1", "qc/L2", "lerobot/shards", "lerobot/merged", "release", "logs"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        if until in WRITE_PHASES and appledouble_volume(root):
            # Fail before extraction instead of after it: every SDK write would fail here (and every read back).
            raise ValueError(
                f"Run directory {root} is on a volume that keeps extended attributes in AppleDouble '._' files "
                "(for example exFAT on macOS). The pinned LeRobot SDK fails there when it deletes its temporary "
                "frames, and when it reads a dataset back it takes '._*.parquet' files for data. Put the run directory "
                "on APFS; the raw data can stay where it is. Extraction alone (--until extract or prepare) still runs here.")
        selection, inherited = resolve_selection(root, stages, limit, select_all)
        atomic_json(root / "config.json", cfg)
        import yaml
        (root / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        code = code_fingerprint()
        StepStore(str(root / "state.sqlite"))
        adapter = adapter_for(cfg["source"])
        manifest = cfg["data"].get("manifest")
        refs = adapter.list_recordings(cfg["data"]["root"], str(resolve_path(manifest, cfg["data"]["root"])) if manifest else None)
        stage_values = {str(r.extra["stage"]) for r in refs if "stage" in r.extra}
        # A defaulted "everything" (no flags on a one-stage source) is not a decision to take every stage later.
        if (selection is None or (inherited and selection.get("implicit"))) and len(stage_values) > 1:
            raise ValueError(f"No --stages/--limit given{' for a new run' if selection is None else ''}: that would select "
                             f"all {len(refs)} recordings across stages {sorted(stage_values)}. Pass --stages (for example "
                             "--stages 1) or --limit, or --all to process every recording")
        if selection is None:
            selection = {"stages": None, "limit": None, "all": True, "implicit": True}
        refs = _apply_selection(refs, selection)
        if not refs:
            raise ValueError("No source recordings selected")
        selected_ids = sorted(_recording_id(r) for r in refs)
        if inherited and selection.get("recordings") is not None and selected_ids != selection["recordings"]:
            # e.g. a saved --limit now covers other files, or the manifest changed: scope never drifts silently.
            before, now = set(selection["recordings"]), set(selected_ids)
            raise ValueError(f"The saved selection now resolves to other recordings ({len(now - before)} added, "
                             f"{len(before - now)} dropped since it was saved). Pass --stages/--limit/--all explicitly "
                             "to accept the new set")
        excluded, kept = [], []
        for r in refs:
            rid = _recording_id(r)
            reason = (exclusions.get("reasons") or {}).get(rid) or (exclusions.get("reasons") or {}).get(r.extra.get("relative_path"))
            if reason:
                excluded.append({"recording_id": rid, "source_file": r.path, "status": "excluded_on_review",
                                 "stop": None, "reason": reason, "error": None})
            else:
                kept.append(r)
        refs = kept
        atomic_json(root / SELECTION, {**{k: selection[k] for k in ("stages", "limit", "all", "implicit")},
                                       "selected": len(selected_ids), "excluded": len(excluded),
                                       "recordings": selected_ids})
        if not refs:
            raise ValueError(f"Every selected recording ({len(excluded)}) is excluded in reviews.recording_exclusions")

        def progress(phase):
            return lambda n, r: atomic_json(root / "progress.json", {"phase": phase, "finished": n, "total": len(refs),
                                                                     "last": r["status"]})
        payloads = [(cfg, str(root), asdict(r), "extract", code) for r in refs]
        results = _run_workers(payloads, count_workers, progress("extract"))
        results.sort(key=lambda x: x["recording_id"])
        refs = establish_sessions(root, cfg, refs, results)
        if until != "extract":
            payloads = [(cfg, str(root), asdict(r), until, code) for r in refs]
            results = _run_workers(payloads, count_workers, progress(until))
            results.sort(key=lambda x: x["recording_id"])
        atomic_json(root / "recordings.json", results)
        errors = [r for r in results if r["status"] == "error"]
        summary = {"run_dir": str(root), "selected": len(results), "code_fingerprint": code,
                   "counts": {s: sum(r["status"] == s for r in results) for s in sorted({r["status"] for r in results})},
                   "selection": {k: selection[k] for k in ("stages", "limit", "all")} | {"inherited": inherited}}
        if excluded:
            summary["excluded_on_review"] = len(excluded)
        if errors:
            summary["errors"] = [{"recording_id": r["recording_id"], "source_file": r["source_file"],
                                  "error": str(r.get("error", "")).splitlines()[0][:300] if r.get("error") else ""}
                                 for r in errors[:20]]
        if until in ("extract", "prepare", "write"):
            atomic_json(root / "summary.json", summary)
            return summary
        shards = [r["shard"] for r in results if r["status"] == "written"]
        rows = _release_rows(results, cfg)
        if errors:
            # Releasing the rest would silently shrink the dataset: an error is neither a QC decision nor a
            # recorded exclusion, and recordings that failed before L0 would not even have a manifest row.
            summary["status"] = "blocked"
            summary["reason"] = (f"{len(errors)} recording(s) failed with processing errors, which are not QC decisions; "
                                 "nothing is released until they succeed on a resume or are excluded with a reason in "
                                 "reviews.recording_exclusions. See summary.errors, release/outcomes.json and logs/recording_<id>.json")
            write_manifest(rows, str(root / "release" / "manifest.parquet"))
            _write_outcomes(root, results, excluded, exclusions, None)
            _retire_train_episodes(root)
            return _finish_release_summary(root, summary, robot_setup, count_workers)
        if not shards:
            summary["status"] = "blocked"
            summary["reason"] = _blocked_reason(results)
            write_manifest(rows, str(root / "release" / "manifest.parquet"))
            _write_outcomes(root, results, excluded, exclusions, None)
            _retire_train_episodes(root)
            return _finish_release_summary(root, summary, robot_setup, count_workers)
        from ..convert.merge import merge_shards
        # Paths relative to the run directory: moving or renaming the run must not change the merged version.
        shard_fps = [(Path(s).relative_to(root).as_posix(), digest_path(s)) for s in sorted(shards)]
        version = fingerprint(shard_fps, cfg["convert"], code)
        merged_root = root / "lerobot" / "merged" / version
        store = StepStore(str(root / "state.sqlite"))
        prov = dict(item="merged", step="merge", input_fp=fingerprint(shard_fps), config_fp=fingerprint(cfg["convert"]), code_version=code)
        status = recover(store, **prov, final_path=str(merged_root), validate=_safe_dataset)
        if status not in ("done", "registered"):
            merged = merge_shards(shards, str(merged_root), repo_id=f"local/merged_{version}",
                                  config={**cfg["convert"], "qc_config": cfg["qc"], "provenance": prov})
            atomic_json(root / "logs" / f"merge_{version}.json", merged)
            store.record(**prov, output_path=str(merged_root))
        else:
            from ..convert.writer import read_dataset_manifest
            merged = read_dataset_manifest(merged_root)
        mapping = {e["segment_id"]: e for e in merged["episodes"]}
        for row in rows:
            if row.segment_id in mapping:
                e = mapping[row.segment_id]
                row.merged_version, row.merged_episode = version, int(e["episode_index"])
                row.shard_episode = int(e.get("shard_episode", e.get("source_episode", 0)))
        # The registered content digest binds every downstream claim to these exact bytes.
        summary.update(merged_version=version, merged_root=str(merged_root), repo_id=merged.get("repo_id", f"local/merged_{version}"),
                       merged_digest=store.lookup("merged", "merge")[4])
        atomic_json(root / "merged.json", summary)
        if until != "merge":
            from ..qc.runner import evaluate_object
            from ..qc.report import render
            l2 = evaluate_object(str(merged_root), "L2", cfg["qc"], manifest=rows,
                                 segments={i["segment_id"]: i["path"] for r in results for i in r["segments"]},
                                 dataset_info=merged)
            render(l2, str(root / "qc/L2" / version))
            for row in rows:
                if row.merged_version == version:
                    row.l2_verdict, row.l2_rule_version, row.l2_input_version = l2["verdict"], l2["rule_version"], version
                    row.included = l2["decision"] == "release"
                    row.exclude_reason = "" if row.included else f"L2={l2['verdict']}"
            summary["l2"] = l2["verdict"]
            summary["status"] = "released" if l2["decision"] == "release" else "blocked"
        write_manifest(rows, str(root / "release/manifest.parquet"))
        _write_outcomes(root, results, excluded, exclusions, version)
        released = summary.get("status") == "released"
        if until == "release" and released:
            included = next(r for r in rows if r.included)
            rule_versions = {"L0": included.l0_rule_version, "L1": included.l1_rule_version, "L2": included.l2_rule_version}
            eps = training_episodes(rows, version, cfg["qc"].get("purpose", "realomni_round1"), rule_versions)
            atomic_json(root / "release" / f"train_episodes_{version}.json", {"merged_version": version, "episodes": eps, "rule_versions": rule_versions})
            summary.update(episodes=len(eps), effective_hours_by_task=effective_hours_by_task(rows))
        # `merge` alone writes the manifest without L2, so nothing it describes is released yet.
        _retire_train_episodes(root, keep=version if released else None)
        return _finish_release_summary(root, summary, robot_setup, count_workers)


def establish_sessions(root, cfg, refs, results):
    """Build the global, cross-task session table; give each recording only its own assignment.

    Extracted artifacts are not rewritten. The table-wide input fingerprint stays in
    sessions.parquet, so adding recordings re-binds only those whose session changed.
    """
    from .sessions import RecordingInfo,assign_sessions,write_sessions,session_binding
    from ..schema.normalized import read_normalized
    from dataclasses import replace
    root=Path(root); infos=[]
    for r in results:
        if not r.get("normalized"): continue
        rec=read_normalized(r["normalized"]); m=rec.meta
        t0=m.get("t_start_ns")
        if t0 is None:
            ts=[int(s.axis.t_ns[0]) for s in rec.streams.values() if len(s.axis.t_ns)]
            t0=min(ts) if ts else None
        elif isinstance(t0,str):
            # Manifest columns arrive as text; a declared start time must not silently degrade to chunk sessions.
            try:
                t0=int(t0)
            except ValueError as e:
                raise ValueError(f"{r['recording_id']}: declared t_start_ns must be integer nanoseconds") from e
        infos.append(RecordingInfo(recording_id=r["recording_id"],task=m["task"],chunk=m.get("chunk",""),
            task_family=m.get("task_family",m["task"]),scene=m.get("scene",""),device_id=m.get("device_id",""),
            t_start_ns=t0,clock_domain=m.get("clock_domain","unknown"),source_fp=r["source_fp"]))
    if not infos:
        return refs
    assignments=assign_sessions(infos,float(cfg["source"].get("session",{}).get("gap_s",1800)))
    write_sessions(infos,assignments,str(root/"sessions.parquet"))
    out=[]
    for ref in refs:
        rid=_recording_id(ref)
        if rid in assignments:
            ref=replace(ref,extra={**ref.extra,"session_assignment":session_binding(assignments[rid])})
        out.append(ref)
    return out


def create_split(run_dir,acceptance_path, *, signatures_path=None):
    from ..acceptance.config import load_acceptance
    from ..acceptance.split import build_split,write_split,dhash64
    from .sessions import read_sessions
    from ..training.data import cache_dir, prepare_cache
    import numpy as np
    root=Path(run_dir); cfg=load_acceptance(acceptance_path)
    rows=read_manifest(str(root/"release/manifest.parquet"))
    merged=read_json(root/"merged.json")
    out=root/"acceptance"/cfg.version; out.mkdir(parents=True,exist_ok=True)
    if signatures_path:
        signatures=read_json(signatures_path)
    else:
        cache=prepare_cache(merged["merged_root"],merged["repo_id"],cache_dir(root,(64,64),merged["merged_version"]),
                            image_size=(64,64))   # dhash input size
        by_ep={r["episode"]:r for r in cache["episodes"]}
        signatures={}
        count=int(cfg.get("split.near_duplicate.frames_per_segment") or 3)
        for row in rows:
            if not row.included: continue
            record=by_ep[row.merged_episode]
            images=np.load(Path(record["path"])/"image.npy",mmap_mode="r",allow_pickle=False)
            ids=np.unique(np.linspace(0,len(images)-1,count,dtype=int))
            frames=images if images.ndim==5 else images[:,None]          # (n, hands, h, w, 3)
            # Every hand's wrist view is signed: a near duplicate in either camera counts as leakage.
            signatures[row.segment_id]=[dhash64(frames[i,k]) for i in ids for k in range(frames.shape[1])]
    atomic_json(out/"signatures.json",signatures)
    sessions=read_sessions(str(root/"sessions.parquet"))
    unix={k for k,v in sessions.items() if v.get("clock_domain")=="unix"}
    split,summary=build_split(rows,cfg.get("split"),cfg.version,unix_clock_recordings=unix,signatures=signatures)
    write_split(split,str(out/"split.parquet"))
    from ..configuration import sha256_file
    summary.update(acceptance_version=cfg.version,merged_version=merged["merged_version"],
                   manifest_digest=sha256_file(root/"release/manifest.parquet"),sessions_digest=sha256_file(root/"sessions.parquet"))
    atomic_json(out/"split_summary.json",summary)
    return {"path":str(out/"split.parquet"),**summary}
