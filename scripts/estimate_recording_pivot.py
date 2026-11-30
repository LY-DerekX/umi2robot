"""Screen recorded poses for a stationary contact point; never approve a TCP.

Run with ego2robot. A low residual can describe a wrist pivot or incidental
motion center. Visual contact evidence and independent repeatability remain
necessary. Bootstrap intervals below are conditional stability diagnostics,
not physical accuracy intervals, and do not account for window selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from umi2robot.geometry.pivot import fit_pivot
from umi2robot.schema.normalized import read_normalized


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def rotation_diameter(rot):
    q = Rotation.from_matrix(rot).as_quat()
    return float(np.degrees(2 * np.arccos(np.clip(np.min(np.abs(q @ q.T)), 0, 1))))


def width_on_pose(pose, width):
    stamp = pose.axis.t_ns
    k = np.searchsorted(width.axis.t_ns, stamp)
    right = np.clip(k, 0, len(width.axis.t_ns) - 1)
    left = np.clip(k - 1, 0, len(width.axis.t_ns) - 1)
    # Exact matches require only that one encoder sample.
    left = np.where(width.axis.t_ns[right] == stamp, right, left)
    span = width.axis.t_ns[right] - width.axis.t_ns[left]
    valid = ((stamp >= width.axis.t_ns[0]) & (stamp <= width.axis.t_ns[-1]) &
             width.valid[left] & width.valid[right] & (span <= 30_000_000))
    fraction = np.divide(stamp - width.axis.t_ns[left], span,
                         out=np.zeros(len(stamp), float), where=span > 0)
    values = width.value[left] * (1 - fraction) + width.value[right] * fraction
    return values, valid


def temporal_diagnostics(rot, pos, seed=531, repeats=300):
    n = len(pos)
    point_fits, heldout = [], []
    for test in np.array_split(np.arange(n), 5):
        train = np.setdiff1d(np.arange(n), test)
        try:
            fit = fit_pivot(rot[train], pos[train])
        except ValueError:
            continue
        residual = np.einsum("nij,j->ni", rot[test], fit["point"]) + pos[test] - fit["world_center"]
        heldout.extend(np.linalg.norm(residual, axis=1).tolist())
        point_fits.append(fit["point"])
    halves = []
    for ix in np.array_split(np.arange(n), 2):
        try:
            fit = fit_pivot(rot[ix], pos[ix])
            halves.append({"point_m": fit["point"], "condition": fit["condition_number"]})
        except ValueError:
            halves.append(None)
    rng = np.random.default_rng(seed)
    block = min(10, n // 3)  # about 1/3 s at 30 Hz
    points = []
    for _ in range(repeats):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        ix = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        try:
            points.append(fit_pivot(rot[ix], pos[ix])["point"])
        except ValueError:
            pass
    return {
        "heldout_folds": len(point_fits),
        "heldout_rms_distance_mm": float(np.sqrt(np.mean(np.square(heldout))) * 1000) if heldout else None,
        "leave_block_out_points_m": point_fits,
        "half_fits": halves,
        "half_point_difference_mm": float(np.linalg.norm(halves[0]["point_m"] - halves[1]["point_m"]) * 1000) if all(halves) else None,
        "bootstrap_block_frames": block,
        "bootstrap_valid_replicates": len(points),
        "bootstrap_point_percentiles_2_5_50_97_5_m": np.percentile(points, [2.5, 50, 97.5], axis=0) if points else None,
        "uncertainty_scope": "Conditional temporal stability only. Does not include VIO bias/drift, incorrect contact model, or window-selection bias; not a TCP accuracy certificate.",
    }


def train_ranked_validation(rows, pose):
    """Rank on prefix fit only, then evaluate the chosen suffix once.

    Screening may inspect encoder/rotation coverage, but not suffix position
    residuals. Overlapping windows and exploratory selection mean this is still
    conditional validation, not an independent calibration experiment.
    """
    ranked = []
    for row in rows:
        if not row["passes_numeric_screen"]:
            continue
        first, last = row["first_pose_index"], row["last_pose_index"] + 1
        cut = first + int(.7 * (last - first))
        try:
            fit = fit_pivot(pose.rot[first:cut], pose.pos[first:cut])
        except ValueError:
            continue
        if fit["condition_number"] > 20 or fit["singular_values_per_sqrt_sample"][-1] < .02:
            continue
        ranked.append((fit["rms_distance"], row, cut, last, fit))
    if not ranked:
        return {"eligible_training_windows": 0, "best": None}
    _, row, cut, last, fit = min(ranked, key=lambda item: item[0])
    errors = np.einsum("nij,j->ni", pose.rot[cut:last], fit["point"]) + pose.pos[cut:last] - fit["world_center"]
    return {
        "eligible_training_windows": len(ranked),
        "selection": "Rank by first-70% training RMS, evaluate last-30% only after selection. Conditional validation, not a TCP accuracy bound.",
        "best": {"start_s": row["start_s"], "end_s": row["end_s"],
                 "train_point_m": fit["point"], "train_point_norm_m": float(np.linalg.norm(fit["point"])),
                 "train_rms_mm": fit["rms_distance"] * 1000,
                 "test_rms_mm": float(np.sqrt(np.mean(np.sum(errors ** 2, axis=1))) * 1000)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="Also draw diagnostics (requires matplotlib)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    recording = read_normalized(str(args.normalized))
    origin = min(s.axis.t_ns[0] for s in recording.streams.values())
    rows, hand_summary, selected = [], {}, []
    for hand in ("left", "right"):
        pose, width = recording.streams[f"pose.{hand}"], recording.streams[f"width.{hand}"]
        if pose.unit != "m":
            raise ValueError("Metre position units must be established before estimation")
        w, width_valid = width_on_pose(pose, width)
        valid = pose.valid & width_valid
        t = (pose.axis.t_ns - origin) / 1e9
        for interval in recording.invalid_intervals:
            if interval["stream"] in (f"pose.{hand}", f"width.{hand}"):
                valid &= ~((pose.axis.t_ns >= interval["t0_ns"]) & (pose.axis.t_ns < interval["t1_ns"]))
        hand_rows = []
        for duration in (1., 2., 3., 4., 5.):
            for start in np.arange(t[0], t[-1] - duration + 1e-8, 0.25):
                ix = np.flatnonzero((t >= start) & (t <= start + duration))
                if len(ix) < 20 or not valid[ix].all() or np.max(np.diff(pose.axis.t_ns[ix])) > 50_000_000:
                    continue
                r, p = pose.rot[ix], pose.pos[ix]
                try:
                    fit = fit_pivot(r, p)
                except ValueError:
                    continue
                width_span = float(np.ptp(w[ix]) * 1000)
                diameter = rotation_diameter(r)
                row = {
                    "hand": hand, "first_pose_index": int(ix[0]), "last_pose_index": int(ix[-1]),
                    "start_s": float(t[ix[0]]), "end_s": float(t[ix[-1]]), "frames": len(ix),
                    "width_mean_mm": float(w[ix].mean() * 1000), "width_min_mm": float(w[ix].min() * 1000),
                    "width_span_mm": width_span, "rotation_diameter_deg": diameter,
                    "point_m": fit["point"].tolist(), "world_center_m": fit["world_center"].tolist(),
                    "rms_distance_mm": fit["rms_distance"] * 1000,
                    "p95_distance_mm": float(np.percentile(fit["residuals"], 95) * 1000),
                    "condition_number": fit["condition_number"],
                    "normalized_min_singular_value": float(fit["singular_values_per_sqrt_sample"][-1]),
                    "camera_origin_rms_mm": float(np.sqrt(np.mean(np.sum((p - p.mean(0)) ** 2, axis=1))) * 1000),
                }
                row["passes_numeric_screen"] = bool(width_span <= 1 and row["width_min_mm"] > .5 and diameter >= 30 and row["condition_number"] <= 20 and row["normalized_min_singular_value"] >= .02)
                hand_rows.append(row)
        rows.extend(hand_rows)
        stable = [x for x in hand_rows if x["width_span_mm"] <= 1 and x["width_min_mm"] > .5]
        screened = [x for x in hand_rows if x["passes_numeric_screen"]]
        # Separate best low-residual windows from high-rotation windows; do not
        # disguise failure of a predeclared screen by selecting on residual alone.
        pools = [("numeric_screen", sorted(screened, key=lambda x: x["rms_distance_mm"])),
                 ("stable_width_low_residual_diagnostic", sorted(stable, key=lambda x: x["rms_distance_mm"])),
                 ("stable_width_max_rotation_diagnostic", sorted(stable, key=lambda x: -x["rotation_diameter_deg"])),
                 ("max_rotation_diagnostic", sorted(hand_rows, key=lambda x: -x["rotation_diameter_deg"]))]
        keys = set()
        for category, pool in pools:
            picked = []
            for row in pool:
                key = (row["first_pose_index"], row["last_pose_index"])
                if key in keys or any(max(row["start_s"], q["start_s"]) < min(row["end_s"], q["end_s"]) for q in picked):
                    continue
                keys.add(key); picked.append(row)
                item = {**row, "category": category, "contact_evidence": "not_yet_visually_verified", "approved_tcp": False}
                ix = np.arange(row["first_pose_index"], row["last_pose_index"] + 1)
                item["temporal_diagnostics"] = temporal_diagnostics(pose.rot[ix], pose.pos[ix])
                selected.append(item)
                if len(picked) >= (3 if category == "numeric_screen" else 2):
                    break
        whole = fit_pivot(pose.rot, pose.pos)
        hand_summary[hand] = {
            "pose_frames": len(pose.pos), "duration_s": float(t[-1] - t[0]),
            "window_count": len(hand_rows), "stable_width_1mm_window_count": len(stable),
            "numeric_screen_window_count": len(screened),
            "max_rotation_in_stable_width_windows_deg": max((x["rotation_diameter_deg"] for x in stable), default=None),
            "width_tolerance_sensitivity": {str(tol): sum(x["width_span_mm"] <= tol and x["rotation_diameter_deg"] >= 30 for x in hand_rows) for tol in (.5, 1., 2.)},
            "train_ranked_validation": train_ranked_validation(hand_rows, pose),
            "whole_recording_invalid_as_calibration": {"point_m": whole["point"], "rms_distance_mm": whole["rms_distance"] * 1000, "reason": "Width and world contact state vary; fit shown only as a negative control."},
        }
    frame = pd.DataFrame(rows)
    frame.to_parquet(args.out / "pivot_windows.parquet", index=False)
    report = {
        "schema_version": "recorded-pivot-estimate-1", "recording_id": recording.recording_id,
        "origin_timestamp_ns": int(origin), "normalized_source": str(args.normalized),
        "method": "Centered least squares of R_i p + t_i = c, with full-pair rotation diameter, singular-value excitation, contiguous holdout, and moving-block resampling.",
        "screen": {"window_lengths_s": [1, 2, 3, 4, 5], "step_s": .25, "width_full_range_max_mm": 1, "width_min_mm": .5, "rotation_diameter_min_deg": 30, "condition_max": 20, "normalized_min_singular_value_min": .02, "note": "Exploratory screening heuristics, not physical certification thresholds."},
        "hands": hand_summary, "selected_diagnostics": selected,
        "accepted_tcp": None, "orientation_estimated": False,
        "limitations": ["The fit cannot distinguish a tool-contact point from a wrist rotation center or another incidental stationary point.", "Moving objects and ordinary hinge grasp trajectories violate the stationary-world-point assumption.", "Stable encoder width alone does not prove contact, no slip, or constant TCP offset.", "Low residual and bootstrap precision are not physical accuracy; VIO and selection biases remain.", "No camera calibration or shared bimanual world frame is assumed; each hand is fit separately."],
        "method_reference": "https://scikit-surgerycalibration.readthedocs.io/en/latest/_modules/sksurgerycalibration/algorithms/pivot.html",
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.normalized.glob("*")) if p.is_file()},
    }
    (args.out / "pivot_estimate.json").write_text(json.dumps(jsonable(report), ensure_ascii=False, indent=2) + "\n")
    if not args.plot:
        print(json.dumps(jsonable(hand_summary), indent=2))
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), constrained_layout=True)
    for col, hand in enumerate(("left", "right")):
        pose, width = recording.streams[f"pose.{hand}"], recording.streams[f"width.{hand}"]
        axes[0, col].plot((width.axis.t_ns - origin) / 1e9, width.value * 1000)
        axes[0, col].set(title=hand, ylabel="Reported aperture (mm)", xlabel="Recording time (s)")
        subset = frame[frame.hand == hand]
        color = np.minimum(subset.width_span_mm, 10)
        scatter = axes[1, col].scatter(subset.rotation_diameter_deg, subset.rms_distance_mm, c=color, s=8, cmap="viridis")
        axes[1, col].axvline(30, color="red", linestyle="--", linewidth=1)
        axes[1, col].set(xlabel="Window rotation diameter (deg)", ylabel="Fitted 3-D residual RMS (mm)", yscale="log")
        fig.colorbar(scatter, ax=axes[1, col], label="Aperture range (mm, capped 10)")
    fig.suptitle("Exploratory pivot fits: low residual alone does not establish TCP")
    fig.savefig(args.out / "pivot_screen.png", dpi=160)
    plt.close(fig)
    print(json.dumps(jsonable(hand_summary), indent=2))


if __name__ == "__main__":
    main()
