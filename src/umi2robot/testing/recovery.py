"""Fault injection against real SDK publication; no mocked dataset artifacts.

The fixtures validate software recovery. They are not a 500 GB soak test or
evidence of physical sensor quality. Use a new output directory per run.
"""
from pathlib import Path
from unittest.mock import patch

from ..configuration import atomic_json, code_fingerprint, read_json, sha256_file
from ..pipeline.state import StepStore, digest_path


def verify_recovery(out_dir, hands=None):
    """hands=None keeps the one-hand fixture; ["left", "right"] exercises the two-camera writer.

    Every evidence file records the code fingerprint and the hands, and acceptance compares both with the
    released dataset, so recovery evidence from other code or another hand layout does not count.
    """
    from ..cli import demo
    from ..convert.writer import require_lerobot, validate_dataset, read_dataset_manifest
    from ..pipeline.jobs import run_experiment
    from ..schema.hands import normalize_hands
    import yaml

    root = Path(out_dir).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("Recovery verification requires an empty output directory")
    root.mkdir(parents=True, exist_ok=True)
    code = code_fingerprint()
    Dataset = require_lerobot()
    records = {}
    hand_list = list(normalize_hands(hands)) if hands else ["right"]
    image_key = "observation.images.wrist" if len(hand_list) == 1 else f"observation.images.{hand_list[0]}_wrist"

    def record(item, observed, expected, **facts):
        path = root / f"{item}.json"
        atomic_json(path, {"item": item, "observed": observed, "expected": expected,
            "code_fingerprint": code, "hands": hand_list, "scope": "synthetic_fixture_real_official_sdk", **facts})
        records[item] = {"evidence_path": str(path), "sha256": sha256_file(path)}
        if observed != expected:
            raise AssertionError(f"Recovery check failed: {item}: {observed} != {expected}")

    # Interrupt the SDK before finalize. The real writer must leave no published
    # artifact or completion record, then succeed when restarted without fault.
    before = root / "before_finalize"
    with patch.object(Dataset, "finalize", side_effect=RuntimeError("injected_finalize_interrupt")):
        interrupted = demo(before, episodes=1, frames=75, skip_training=True, hands=hands)
    published_before = len([p for p in (before / "run/lerobot/shards").iterdir() if p.is_dir() and ".tmp-" not in p.name])
    before_rec = read_json(before / "run/recordings.json")[0]
    before_record = StepStore(str(before / "run/state.sqlite")).lookup(before_rec["recording_id"], "write")
    resumed = run_experiment(run_dir=before / "run")
    record("interrupt_before_finalize",
        {"failed_recordings": interrupted.get("counts", {}).get("error", 0), "published_before_restart": published_before, "registered_before_restart": before_record is not None,
         "restart_status": resumed.get("status"), "episodes": resumed.get("episodes")},
        {"failed_recordings": 1, "published_before_restart": 0, "registered_before_restart": False, "restart_status": "released", "episodes": 1})

    # Simulate process loss after writer atomic rename and before SQLite commit.
    # _worker catches the injected failure; published data is genuinely on disk.
    after = root / "after_publish"
    original_record = StepStore.record
    triggered = []
    def crash_once(self, *args, **kwargs):
        step = args[1] if len(args) > 1 else kwargs.get("step")
        if step == "write" and not triggered:
            triggered.append(True)
            raise RuntimeError("injected_crash_after_publish")
        return original_record(self, *args, **kwargs)
    with patch.object(StepStore, "record", crash_once):
        interrupted = demo(after, episodes=1, frames=75, skip_training=True, hands=hands)
    shards = [p for p in (after / "run/lerobot/shards").iterdir() if p.is_dir() and ".stale-" not in p.name]
    initial_digest = digest_path(str(shards[0])) if len(shards) == 1 else ""
    initial_stat = shards[0].stat() if shards else None
    after_rid = read_json(after / "run/recordings.json")[0]["recording_id"]
    store = StepStore(str(after / "run/state.sqlite"))
    unregistered = store.lookup(after_rid, "write") is None
    resumed = run_experiment(run_dir=after / "run")
    record("crash_after_publish_before_register",
        {"faults": len(triggered), "published_shards": len(shards), "restart_status": resumed.get("status"),
         "episodes": resumed.get("episodes"), "shard_unchanged": bool(shards and initial_digest == digest_path(str(shards[0]))),
         "same_inode": bool(initial_stat and shards[0].stat().st_ino == initial_stat.st_ino),
         "missing_record_before": unregistered, "record_exists_after": store.lookup(after_rid, "write") is not None,
         "quarantined_shards": len(list((after / "run/lerobot/shards").glob("*.stale-*")))},
        {"faults": 1, "published_shards": 1, "restart_status": "released", "episodes": 1, "shard_unchanged": True,
         "same_inode": True, "missing_record_before": True, "record_exists_after": True, "quarantined_shards": 0})

    # Identical rerun retains the same dataset bytes and IDs, not appended data.
    merged_path = resumed["merged_root"]
    original_digest = digest_path(merged_path)
    repeated = run_experiment(run_dir=after / "run")
    m = read_dataset_manifest(repeated["merged_root"])
    record("rerun_no_duplicate_episodes",
        {"same_version": repeated["merged_version"] == resumed["merged_version"], "same_bytes": digest_path(merged_path) == original_digest,
         "episodes": len(m["episodes"]), "unique_segments": len({e["segment_id"] for e in m["episodes"]}),
         "readback_ok": validate_dataset(merged_path)["ok"]},
        {"same_version": True, "same_bytes": True, "episodes": 1, "unique_segments": 1, "readback_ok": True})

    # Changing a real serialized feature invalidates the old writer artifact.
    cfg = read_json(after / "run/config.json")
    cfg["convert"]["image"]["size"] = [80, 64]
    changed_path = after / "changed.yaml"
    changed_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    changed = run_experiment(changed_path, run_dir=after / "run")
    changed_m = read_dataset_manifest(changed["merged_root"])
    record("config_change_invalidates",
        {"changed_version": changed["merged_version"] != resumed["merged_version"],
         "old_shard_quarantined": bool(list((after / "run/lerobot/shards").glob("*.stale-*"))),
         "image_shape": changed_m["features"][image_key]["shape"],
         "status": changed.get("status"), "episodes": changed.get("episodes")},
        {"changed_version": True, "old_shard_quarantined": True, "image_shape": [64, 80, 3], "status": "released", "episodes": 1})
    if code_fingerprint() != code:
        raise RuntimeError("Source code changed during recovery verification; rerun after edits finish")
    atomic_json(root / "resume_checks.json", records)
    return {"status": "passed", "checks": records, "scope": "software_fixture_only", "code_fingerprint": code,
            "hands": hand_list}
