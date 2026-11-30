"""Publish compatible RealOmni V3/V4 releases together, keeping each source QC decision."""
from __future__ import annotations

import argparse
import hashlib
from functools import lru_cache
from collections import Counter
from dataclasses import replace
from pathlib import Path

from umi2robot.configuration import atomic_json, code_fingerprint, read_json, sha256_file
from umi2robot.convert.merge import merge_shards
from umi2robot.convert.writer import read_dataset_manifest, require_lerobot
from umi2robot.pipeline.jobs import _finish_release_summary, run_lock
from umi2robot.pipeline.release import effective_hours_by_task, read_manifest, training_episodes, write_manifest
from umi2robot.pipeline.sessions import RecordingInfo, assign_sessions, read_sessions, write_sessions
from umi2robot.pipeline.state import digest_path, fingerprint
from umi2robot.qc.report import render
from umi2robot.qc.runner import evaluate_object
from umi2robot.robot.quality_input import load_released_trajectories


def cohort_provenance(cfg, episodes):
    """Check that this run's identity, geometry and timing apply to every published episode."""
    source = cfg["source"]
    identity = (source.get("device_identity") or {}).get("method")
    timing = cfg["convert"]["empirical_alignment"]
    device = timing["device_version"]
    model_path = source["tcp_model_file"]
    model = {"path": model_path, "sha256": cfg["source_dependencies"][model_path]}
    evidence = cfg["convert_dependencies"][timing["basis"]]
    for ep in episodes:
        src = ep["source"]
        observed = src["source_metadata"]["device_version"]
        method = (observed.get("inference") or {}).get("method")
        correction = src["empirical_alignment"]
        if (src["device_version"] != device or observed["effective"] != device or observed["conflicts"]
                or method != identity or (not method and observed["observed"] != device)):
            raise ValueError(f"{ep['segment_id']}: episode device identity differs from its parent cohort")
        if src["tcp_model_file"] != model:
            raise ValueError(f"{ep['segment_id']}: episode TCP model differs from its parent cohort")
        if (correction.get("applied") is not True or correction.get("basis_sha256") != evidence
                or any(correction.get(k) != v for k, v in timing.items())):
            raise ValueError(f"{ep['segment_id']}: episode timing differs from its parent cohort")
    return {"device_version": device, "identity_method": identity or "explicit_metadata",
            "tcp_model_file": model, "empirical_alignment": {**timing, "basis_sha256": evidence}}


def load_parent(path):
    # Verify its full content digest, release ticket, L2 verdict and canonical two-wrist layout.
    meta, _ = load_released_trajectories(path)
    rows = read_manifest(str(path / "release/manifest.parquet"))
    export = read_dataset_manifest(meta["dataset_root"])
    if meta["hands"] != ["left", "right"] or meta["episodes"] != list(range(len(export["episodes"]))):
        raise ValueError(f"{path}: expected a fully released dual-arm dataset")
    by_episode = {row.merged_episode: row for row in rows if row.included}
    for ep in export["episodes"]:
        row = by_episode[ep["episode_index"]]
        if (row.segment_id != ep["segment_id"] or row.device_version != ep["source"]["device_version"]
                or row.recording_id != ep["source"]["recording_id"]
                or row.l1_rule_version != ep["l1_rule_version"]
                or row.l1_verdict != ep["l1_verdict"]):
            raise ValueError(f"{path}: release row disagrees with its source episode")
    cfg = read_json(path / "config.json")
    meta["cohort"] = cohort_provenance(cfg, export["episodes"])
    meta["source_fingerprints"] = [fingerprint(ep["source"]) for ep in export["episodes"]]
    outcomes = read_json(path / "release/outcomes.json")
    if outcomes["merged_version"] != meta["merged_version"]:
        raise ValueError(f"{path}: outcomes belong to a different release")
    return meta, rows, cfg, outcomes["recordings"]




def numeric_hashes(roots):
    """Hash rows in SDK file order without loading whole files or depending on parquet encoding."""
    import numpy as np
    import pyarrow.parquet as pq

    keys = ("observation.state", "action", "source.timestamp_ns", "source.frame_index", "frame_index")
    hashes = {k: hashlib.sha256() for k in keys}
    total = 0
    for root in roots:
        cursor = 0
        for file in sorted((Path(root) / "data").glob("chunk-*/file-*.parquet")):
            for batch in pq.ParquetFile(file).iter_batches(batch_size=8192, columns=["index", *keys]):
                indices = batch.column("index").to_numpy()
                if not np.array_equal(indices, np.arange(cursor, cursor + len(batch))):
                    raise ValueError(f"Noncontiguous published rows in {file}")
                for key in keys:
                    values = batch.column(key)
                    if key in ("observation.state", "action", "source.frame_index"):
                        values = values.flatten()
                    hashes[key].update(np.ascontiguousarray(values.to_numpy()).tobytes())
                cursor += len(batch)
        total += cursor
    return total, {k: h.hexdigest() for k, h in hashes.items()}


def episode_video(root, row, key):
    prefix = f"videos/{key}/"
    chunk = row[prefix + "chunk_index"]
    file = row[prefix + "file_index"]
    return Path(root) / "videos" / key / f"chunk-{chunk:03d}/file-{file:03d}.mp4"

def verify_parent_content(metas, dataset_root, repo_id):
    """Check the copied video files and official SDK tensor values across all parent boundaries."""
    import torch

    Dataset = require_lerobot()
    joined = Dataset(repo_id=repo_id, root=dataset_root, video_backend="pyav")
    digest = lru_cache(maxsize=None)(sha256_file)
    video_counts = {}
    for key in metas[0]["image_keys"]:
        source = Counter(digest(p) for meta in metas
                         for p in (Path(meta["dataset_root"]) / "videos" / key).rglob("*.mp4"))
        dest = Counter(digest(p) for p in (dataset_root / "videos" / key).rglob("*.mp4"))
        if not source or source != dest:
            raise ValueError(f"{key}: video files differ from parent releases")
        video_counts[key] = sum(dest.values())
    offset = 0
    checked = []
    episode_offset = 0
    for meta in metas:
        parent = Dataset(repo_id=meta["repo_id"], root=Path(meta["dataset_root"]), video_backend="pyav")
        for i in range(parent.num_episodes):
            before = parent.meta.episodes[i]
            after = joined.meta.episodes[episode_offset + i]
            if (before["tasks"] != after["tasks"] or before["length"] != after["length"]
                    or after["episode_index"] != episode_offset + i
                    or any(before[k] + offset != after[k] for k in ("dataset_from_index", "dataset_to_index"))):
                raise ValueError(f"{meta['repo_id']}: task, length or bounds differ for episode {i}")
            for key in meta["image_keys"]:
                if (digest(episode_video(meta["dataset_root"], before, key)) != digest(episode_video(dataset_root, after, key))
                        or any(before[f"videos/{key}/{k}"] != after[f"videos/{key}/{k}"]
                               for k in ("from_timestamp", "to_timestamp"))):
                    raise ValueError(f"{meta['repo_id']}: {key} file or timestamp changed in episode {i}")
        episode_offset += parent.num_episodes
        for i in sorted({0, len(parent) // 2, len(parent) - 1}):
            src, dst = parent[i], joined[offset + i]
            for key in ("observation.state", "action", "source.timestamp_ns", "source.frame_index", *meta["image_keys"]):
                if not torch.equal(src[key], dst[key]):
                    raise ValueError(f"{meta['repo_id']}[{i}] differs for {key}")
            if src["task"] != dst["task"]:
                raise ValueError(f"Task remapping differs for {meta['repo_id']}[{i}]")
            checked.append(offset + i)
        offset += len(parent)
    if offset != len(joined):
        raise ValueError("Merged frame count differs from source releases")
    expected = numeric_hashes([m["dataset_root"] for m in metas])
    if expected != numeric_hashes([dataset_root]) or expected[0] != offset:
        raise ValueError("Published numeric rows differ from concatenated parent releases")
    return {"frames": offset, "numeric_sha256": expected[1], "episodes_with_matching_video_and_task": episode_offset,
            "video_files_with_identical_content": video_counts, "sdk_sample_indices": checked}

def combine(parents, out, workers):
    parents = [Path(p).resolve() for p in parents]
    out = Path(out).resolve()
    if len(parents) < 2 or len(set(parents)) != len(parents) or out in parents:
        raise ValueError("Specify at least two distinct parent runs and a separate output run")
    parts = [load_parent(p) for p in parents]
    metas = [part[0] for part in parts]
    rows = [r for _, rr, _, _ in parts for r in rr]
    outcomes = [o for _, _, _, oo in parts for o in oo]
    if len({r["recording_id"] for r in outcomes}) != len(outcomes):
        raise ValueError("Duplicate source recording across parent runs")
    if len({r.segment_id for r in rows}) != len(rows):
        raise ValueError("Duplicate source segment")
    qc = {**parts[0][2]["qc"], "purpose": "realomni_bimanual_approximate_offline",
          "version": "qc-realomni-combined-0.1"}
    setups = [part[2]["robot_qc"]["config"] for part in parts]
    if len({sha256_file(setup) for setup in setups}) != 1:
        raise ValueError("Different robot QC setups across the parent releases")
    source_policies = {}
    sessions = []
    release_sources = []
    for path, (meta, parent_rows, cfg, _) in zip(parents, parts, strict=True):
        if (qc["stages"]["L2"] != cfg["qc"]["stages"]["L2"]
                or qc["thresholds"]["L2"] != cfg["qc"]["thresholds"]["L2"]):
            raise ValueError("Parent releases use different L2 checks or tolerances")
        release_sources.append({"run": str(path), "version": meta["merged_version"],
                                "repo_id": meta["repo_id"], "digest": meta["merged_digest"],
                                "config_sha256": sha256_file(path / "config.json"),
                                "cohort": meta["cohort"], "rule_versions": meta["rule_versions"],
                                "episodes": len(meta["episodes"]), "qc_files": meta["release_file_sha256"]})
        for device in {r.device_version for r in parent_rows if r.included}:
            policy = {"purpose": meta["purpose"], "L0": meta["rule_versions"]["L0"],
                      "L1": meta["rule_versions"]["L1"]}
            if source_policies.setdefault(device, policy) != policy:
                raise ValueError(f"Conflicting parent policies for {device}")
        sessions.extend(RecordingInfo(**{k: s[k] for k in RecordingInfo.__dataclass_fields__})
                        for s in read_sessions(str(path / "sessions.parquet")).values())
    if set(source_policies) != {"V3", "V4"}:
        raise ValueError(f"Expected V3 and V4 source policies: {source_policies.keys()}")
    config = {"qc": qc, "parents": release_sources, "robot_qc": {"config": setups[0]}}
    version = fingerprint(release_sources, qc, code_fingerprint(), sha256_file(__file__))
    dataset_root = out / "lerobot/merged" / version
    repo_id = f"local/merged_{version}"
    args = {"concatenate_videos": False, "concatenate_data": False, "skip_image_quantiles": True}
    with run_lock(out):
        for d in ("release", "qc/L2"):
            (out / d).mkdir(parents=True, exist_ok=True)
        previous = out / "config.json"
        if previous.exists():
            saved = read_json(previous)
            # Older two-parent runs recorded these four lineage fields. Keep the same
            # output guard when adding the cohort evidence on an explicit rerun.
            old_keys = ("run", "version", "digest", "qc_files")
            legacy = {**config, "parents": [{k: parent[k] for k in old_keys} for parent in release_sources]}
            if saved != config and (len(parents) != 2 or saved != legacy):
                raise ValueError(f"Output already belongs to a different set of parent releases: {out}")
        atomic_json(previous, config)
        assignments = assign_sessions(sessions)
        write_sessions(sessions, assignments, str(out / "sessions.parquet"))
        combined_rows = []
        offset = 0
        for meta, parent_rows, _, _ in parts:
            for row in parent_rows:
                sid = assignments[row.recording_id]
                row = replace(row, session_key=sid.session_key, session_method=sid.session_method)
                if row.included:
                    row = replace(row, merged_episode=row.merged_episode + offset, merged_version=version,
                                  shard_id=meta["repo_id"], shard_episode=row.merged_episode,
                                  l2_input_version="", l2_rule_version="", l2_verdict="incomplete", included=False)
                combined_rows.append(row)
            offset += len(meta["episodes"])
        if not dataset_root.exists():
            atomic_json(out / "progress.json", {"phase": "merge", "parents": release_sources})
            merged = merge_shards([m["dataset_root"] for m in metas], dataset_root, repo_id=repo_id, config=args)
        else:
            merged = read_dataset_manifest(dataset_root)
        mapped = sorted((r for r in combined_rows if r.merged_version == version), key=lambda r: r.merged_episode)
        if (merged["repo_id"] != repo_id or len(mapped) != offset
                or [r.segment_id for r in mapped] != [e["segment_id"] for e in merged["episodes"]]):
            raise ValueError("Combined episode order differs from released source rows")
        if ([fingerprint(ep["source"]) for ep in merged["episodes"]]
                != [fp for meta in metas for fp in meta["source_fingerprints"]]):
            raise ValueError("Combined episode source metadata differs from the parent releases")
        atomic_json(out / "progress.json", {"phase": "validate", "episodes": offset})
        l2 = evaluate_object(str(dataset_root), "L2", qc)
        render(l2, str(out / "qc/L2" / version))
        if l2["decision"] == "release":
            readback = verify_parent_content(metas, dataset_root, repo_id)
            atomic_json(out / "final_readback.json", {"merged_version": version, **readback})
        for row in mapped:
            row.l2_input_version, row.l2_verdict, row.l2_rule_version = version, l2["verdict"], l2["rule_version"]
            row.included = l2["decision"] == "release"
            row.exclude_reason = "" if row.included else f"L2={l2['verdict']}"
        write_manifest(combined_rows, str(out / "release/manifest.parquet"))
        atomic_json(out / "release/outcomes.json", {"merged_version": version, "recordings": outcomes})
        summary = {"run_dir": str(out), "merged_root": str(dataset_root), "repo_id": repo_id,
                   "parents": release_sources, "selected": len(outcomes), "merged_version": version,
                   "merged_digest": digest_path(str(dataset_root)), "l2": l2["verdict"],
                   "counts": dict(Counter(o["status"] for o in outcomes)),
                   "episodes": len(mapped) if l2["decision"] == "release" else 0,
                   "effective_hours_by_task": effective_hours_by_task(combined_rows),
                   "status": "released" if l2["decision"] == "release" else "blocked"}
        atomic_json(out / "merged.json", summary)
        if summary["status"] == "released":
            rules = {"purpose": qc["purpose"], "by_device": source_policies, "L2": l2["rule_version"]}
            episodes = training_episodes(combined_rows, version, qc["purpose"], rules)
            if episodes != list(range(offset)):
                raise ValueError("Combined training ticket does not cover all published episodes")
            atomic_json(out / "release" / f"train_episodes_{version}.json",
                        {"merged_version": version, "episodes": episodes, "rule_versions": rules})
        return _finish_release_summary(out, summary, setups[0], workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parents", type=Path, nargs="+", help="At least two V3/V4 runs, in desired episode order")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    result = combine([p.resolve() for p in args.parents], args.out.resolve(), args.workers)
    print(result["status"], result["merged_root"], result.get("robot_qc", {}).get("status"), flush=True)
    raise SystemExit(int(result["status"] != "released" or result["robot_qc"]["status"] != "completed"))
