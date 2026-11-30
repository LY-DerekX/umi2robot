"""Read L2-released one-step TCP demonstrations, including the observed terminal target."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterator

import numpy as np
import pyarrow.parquet as pq

from ..configuration import read_json, sha256_file
from ..convert.writer import MANIFEST, STATE_NAMES
from ..pipeline.release import RELEASABLE, read_manifest, training_episodes
from ..pipeline.state import digest_path
from ..schema.hands import blocks, normalize_hands
from ..training.data import dataset_hands


@dataclass
class ReleasedTrajectory:
    episode_index: int
    segment_id: str
    recording_id: str
    task: str
    hands: tuple[str, ...]
    t_ns: np.ndarray
    values: np.ndarray      # time x hand x (xyz in m, first two rotation columns, width in m)
    frames: int             # published observation rows; values has one additional terminal target
    tcp_model: dict


def _export_manifest(root):
    # Older published runs use the same 0.4 segment contract under a former project name.
    files = [root / name for name in (MANIFEST, "_ego2lerobot.json", "_umi2lerobot.json") if (root / name).is_file()]
    if len(files) != 1:
        raise ValueError(f"Expected one project export manifest under {root}")
    return read_json(files[0])


def _features(info, export, hands):
    names = STATE_NAMES if len(hands) == 1 else [f"{h}.{n}" for h in hands for n in STATE_NAMES]
    frame_names = ["frame_index"] if len(hands) == 1 else [f"{h}.frame_index" for h in hands]
    for features in (info["features"], export["features"]):
        for key in ("observation.state", "action"):
            f = features[key]
            if f["names"] != names or f["dtype"] != "float32" or f["shape"] != [len(names)]:
                raise ValueError(f"{key}: expected published TCP/width layout for {hands}")
        refs = features.get("source.frame_index", {})
        if refs.get("names") != frame_names or refs.get("shape") != [len(hands)] or refs.get("dtype") != "int64":
            raise ValueError(f"source.frame_index: expected one ordered integer frame reference per hand: {hands}")
    image_keys = dataset_hands(info["features"])[1]
    if image_keys != dataset_hands(export["features"])[1]:
        raise ValueError("Wrist image keys differ between the LeRobot dataset and the export manifest")
    for key in image_keys:
        actual, expected = info["features"][key], export["features"][key]
        if any(actual.get(k) != expected.get(k) for k in ("names", "shape", "dtype")):
            raise ValueError(f"{key}: wrist image layout differs from the export manifest")
        size = actual.get("shape") or []
        if (actual.get("names") != ["height", "width", "channels"] or len(size) != 3
                or size[2] != 3 or min(size) < 1):
            raise ValueError(f"{key}: expected a positive height and width, and three RGB channels")
    return image_keys


def _episode_metadata(row, spec, hands):
    src = spec["source"]
    if (row.segment_id != spec["segment_id"] or row.recording_id != src["recording_id"]
            or row.task != src["task"] or row.source != src["source"]
            or row.l1_rule_version != spec["l1_rule_version"] or row.l1_verdict != spec["l1_verdict"]):
        raise ValueError(f"Release and merged episode lineage differ for episode {row.merged_episode}")
    if normalize_hands(src.get("hands") or src.get("hand")) != list(hands) or row.hand != "+".join(hands):
        raise ValueError(f"Hand order differs for {row.segment_id}")
    if (src.get("action_kind") != "future_state" or src.get("action_offset_frames") != 1
            or src.get("latency_ms") != 0):
        raise ValueError(f"{row.segment_id}: expected a one-frame future_state with zero extra latency")
    model = src.get("tcp_model") or {}
    keys = ("version", "model_id", "status", "physically_calibrated", "content_fingerprint",
            "point_definition", "nominal_cad_point_definition", "orientation_status",
            "reference_frame_convention", "uncertainty")
    if not isinstance(model, dict):
        raise ValueError(f"{row.segment_id}: invalid source TCP model")
    return {key: model[key] for key in keys if key in model}


def _read_episode(part, spec, row, root, hands, model, fps):
    n = spec["length"]
    if len(part) != n or n < 1 or not np.array_equal(part["frame_index"].to_numpy(), np.arange(n)):
        raise ValueError(f"{row.segment_id}: invalid episode length or frame order")
    vectors = []
    for key in ("observation.state", "action"):
        column = part[key].combine_chunks()
        lengths = column.value_lengths().to_numpy(zero_copy_only=False)
        if column.null_count or not np.all(lengths == len(STATE_NAMES) * len(hands)):
            raise ValueError(f"{row.segment_id}: invalid {key} vector width")
        arr = column.flatten().to_numpy(zero_copy_only=False).reshape(n, -1)
        if not np.isfinite(arr).all():
            raise ValueError(f"{row.segment_id}: nonfinite {key} rows")
        vectors.append(arr)
    state, action = vectors
    if not np.array_equal(action[:-1], state[1:]):
        raise ValueError(f"{row.segment_id}: future_state targets differ from next observations")
    # The last action is a real source measurement. Its exact ns time comes from the released
    # segment's target clock; adjacent 30 Hz integer ticks can differ by one nanosecond.
    sidecar = (root / spec["segment_path"] / "data.parquet").resolve()
    if not sidecar.is_relative_to(root):
        raise ValueError("Segment time sidecar outside the merged dataset")
    target = pq.read_table(sidecar, columns=["target_t_ns"])["target_t_ns"].to_numpy()
    times = part["source.timestamp_ns"].to_numpy()
    if (len(target) != n or not np.issubdtype(target.dtype, np.integer)
            or not np.issubdtype(times.dtype, np.integer) or not np.array_equal(target[:-1], times[1:])):
        raise ValueError(f"{row.segment_id}: target clock and observation grid differ")
    grid = np.r_[times, target[-1]]
    if (np.max(np.abs(np.diff(grid) - 1e9 / fps)) > 1.01
            or times[0] != row.t_start_ns or times[-1] != row.t_end_ns
            or grid[-1] > spec["source"]["t_end_ns"]):
        raise ValueError(f"{row.segment_id}: target time outside the released episode grid")
    values = blocks(np.vstack((state, action[-1])), len(hands))
    return ReleasedTrajectory(row.merged_episode, row.segment_id, row.recording_id, row.task,
                              hands, grid, values, n, model)


def _read_tracks(root, specs, selected_rows, hands, fps):
    # Each LeRobot v3 data file can contain multiple complete episodes. Read it just once
    # and select numeric columns from the published rows without opening video decoders.
    seen = set()
    cols = ["episode_index", "frame_index", "source.timestamp_ns", "observation.state", "action"]
    for path in sorted((root / "data").glob("chunk-*/file-*.parquet")):
        table = pq.read_table(path, columns=cols)
        ids = table["episode_index"].to_numpy()
        if not len(ids):
            continue
        bounds = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
            ep = int(ids[lo])
            if ep not in selected_rows:
                continue
            if ep in seen:
                raise ValueError(f"Duplicated data for released episode {ep}")
            seen.add(ep)
            row = selected_rows[ep]
            spec = specs[ep]
            model = _episode_metadata(row, spec, hands)
            yield _read_episode(table.slice(int(lo), int(hi-lo)), spec, row, root, hands, model, fps)
    if seen != set(selected_rows):
        raise ValueError(f"Missing rows for released episodes {sorted(set(selected_rows)-seen)}")


def load_released_trajectories(run_dir) -> tuple[dict, Iterator[ReleasedTrajectory]]:
    """Bind the release decisions to the exact artifact; yield trajectories in dataset order."""
    run = Path(run_dir).resolve()
    merged = read_json(run / "merged.json")
    summary = read_json(run / "summary.json")
    version = merged["merged_version"]
    if not isinstance(version, str) or len(version) != 20 or any(c not in "0123456789abcdef" for c in version):
        raise ValueError("Invalid merged version")
    if (summary.get("status") != "released" or summary.get("l2") not in RELEASABLE
            or any(merged.get(key) != summary.get(key) for key in ("merged_version", "repo_id", "merged_digest"))):
        raise ValueError("Robot QC requires a matching L2 released run")
    manifest_path = run / "release" / "manifest.parquet"
    ticket_path = run / "release" / f"train_episodes_{version}.json"
    l2_path = run / "qc" / "L2" / version / "qc.json"
    ticket = read_json(ticket_path)
    rules = ticket["rule_versions"]
    decision = read_json(l2_path)
    if (decision.get("stage") != "L2" or decision.get("decision") != "release"
            or decision.get("rule_version") != rules.get("L2") or decision.get("verdict") != summary["l2"]):
        raise ValueError("L2 report does not match the release")
    rows = read_manifest(str(manifest_path))
    eps = training_episodes(rows, version, decision["purpose"], rules)
    if (ticket.get("merged_version") != version or not eps or ticket.get("episodes") != eps
            or summary.get("episodes") != len(eps)):
        raise ValueError("Released episode list does not match the release manifest")
    selected = {r.merged_episode: r for r in rows if r.included}
    # Resolve from the current run directory so relocating a release does not change its identity.
    root = (run / "lerobot" / "merged" / version).resolve()
    if not root.is_dir() or digest_path(str(root)) != merged["merged_digest"]:
        raise ValueError("The released merged dataset is missing or its content digest changed")
    export = _export_manifest(root)
    info = read_json(root / "meta" / "info.json")
    manifest_eps = export["episodes"]
    if (not export.get("finalized") or info.get("codebase_version") != "v3.0"
            or export.get("repo_id") != merged["repo_id"] or info["fps"] != export["fps"]
            or not np.isfinite(info["fps"]) or info["fps"] <= 0
            or [e["episode_index"] for e in manifest_eps] != list(range(info["total_episodes"]))
            or len({e["segment_id"] for e in manifest_eps}) != len(manifest_eps)
            or eps[0] < 0 or eps[-1] >= len(manifest_eps)):
        raise ValueError("Unexpected merged LeRobot v3 contract or episode mapping")
    hands = tuple(selected[eps[0]].hand.split("+"))
    if not set(hands) <= {"left", "right"} or len(set(hands)) != len(hands):
        raise ValueError(f"Unknown or duplicated SO-101 hands {hands}")
    image_keys = _features(info, export, hands)
    metadata = {key: merged[key] for key in ("merged_version", "repo_id", "merged_digest")}
    metadata.update(dataset_root=str(root), purpose=decision["purpose"], fps=info["fps"], hands=list(hands), episodes=eps)
    metadata.update(robot_type=info.get("robot_type"), state_dim=info["features"]["observation.state"]["shape"][0],
                    action_dim=info["features"]["action"]["shape"][0], image_keys=image_keys)
    metadata["rule_versions"] = rules
    metadata["release_file_sha256"] = {str(path.relative_to(run)): sha256_file(path)
                                       for path in (manifest_path, ticket_path, l2_path)}
    return metadata, _read_tracks(root, manifest_eps, selected, hands, info["fps"])
