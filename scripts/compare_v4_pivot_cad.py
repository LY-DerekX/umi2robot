"""Independently compare recorded pivot candidates with both nominal CAD points.

The CAD points are specified independently of recorded poses. Each residual
optimizes only the world center for that window. Agreement would still not prove
physical contact, TCP identity, or orientation. No calibration is approved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v4_cad_reference import DEFAULT_ASSETS, DEFAULT_OUT, MAPPINGS, V4CADReference, sha256


def width_at_pose(pose_ns, width):
    times = width.t_ns.to_numpy(np.int64)
    right = np.clip(np.searchsorted(times, pose_ns), 0, len(times) - 1)
    left = np.clip(right - 1, 0, len(times) - 1)
    left = np.where(times[right] == pose_ns, right, left)
    span = times[right] - times[left]
    valid = ((pose_ns >= times[0]) & (pose_ns <= times[-1])
             & width.valid.to_numpy(bool)[left] & width.valid.to_numpy(bool)[right]
             & (span <= 30_000_000))
    fraction = np.divide(pose_ns - times[left], span,
                         out=np.zeros(len(pose_ns)), where=span > 0)
    values = width.v0.to_numpy(float)
    return values[left] * (1 - fraction) + values[right] * fraction, valid


def scatter_metrics(world_points, heldout=False):
    center = world_points.mean(axis=0)
    distances = np.linalg.norm(world_points - center, axis=1)
    output = {"optimized_world_center_m": center.tolist(),
              "rms_distance_mm": float(np.sqrt(np.mean(distances**2)) * 1000),
              "p95_distance_mm": float(np.percentile(distances, 95) * 1000),
              "max_distance_mm": float(distances.max() * 1000)}
    if heldout:
        errors = []
        for test in np.array_split(np.arange(len(world_points)), 5):
            training = np.ones(len(world_points), dtype=bool)
            training[test] = False
            center_training = world_points[training].mean(axis=0)
            errors.extend(np.linalg.norm(world_points[test] - center_training, axis=1))
        output["heldout_center_only_rms_mm"] = float(np.sqrt(np.mean(np.square(errors))) * 1000)
    return output


def compare(pivot_path, assets_dir, out_dir):
    pivot_path, out_dir = Path(pivot_path).resolve(), Path(out_dir).resolve()
    pivot = json.loads(pivot_path.read_text())
    source = Path(pivot["normalized_source"]).resolve()
    reference = V4CADReference(assets_dir)
    streams, source_hashes = {}, {}
    for hand in ("left", "right"):
        pose_path, width_path = [source / f"stream_{kind}.{hand}.parquet"
                                 for kind in ("pose", "width")]
        for path in (pose_path, width_path):
            digest = sha256(path)
            if digest != pivot["input_sha256"][path.name]:
                raise ValueError(f"Pivot input hash changed: {path}")
            source_hashes[path.name] = digest
        pose, width = pd.read_parquet(pose_path), pd.read_parquet(width_path)
        widths, valid = width_at_pose(pose.t_ns.to_numpy(np.int64), width)
        streams[hand] = {
            "translation": pose[["px", "py", "pz"]].to_numpy(float),
            "rotation": pose[[f"r{i}{j}" for i in range(3) for j in range(3)]].to_numpy(float).reshape(-1, 3, 3),
            "valid": valid & pose.valid.to_numpy(bool),
            "widths": widths,
            "reference": {m: reference.evaluate(widths, m) for m in MAPPINGS},
        }

    def one_window(row, detailed=False):
        stream = streams[row["hand"]]
        ix = np.arange(int(row["first_pose_index"]), int(row["last_pose_index"]) + 1)
        if not stream["valid"][ix].all():
            raise ValueError("Candidate includes invalid pose/width interpolation")
        positions, rotations = stream["translation"][ix], stream["rotation"][ix]
        fitted = np.asarray(row["point_m"])
        fitted_world = positions + np.einsum("nij,j->ni", rotations, fitted)
        recomputed = scatter_metrics(fitted_world)
        if not np.isclose(recomputed["rms_distance_mm"], row["rms_distance_mm"],
                          rtol=1e-10, atol=1e-9):
            raise ValueError("Independent candidate residual disagrees with pivot report")
        item = {k: row[k] for k in ("hand", "first_pose_index", "last_pose_index",
                                    "start_s", "end_s", "rotation_diameter_deg",
                                    "passes_numeric_screen")}
        item["fitted_point_m"] = fitted.tolist()
        item["independent_fitted_point_residual"] = recomputed
        item["cad"] = {}
        for mapping in MAPPINGS:
            values = stream["reference"][mapping]
            local = values["position_m"][ix]
            world = positions + np.einsum("nij,nj->ni", rotations, local)
            distance = np.linalg.norm(local - fitted, axis=1)
            cad = {**scatter_metrics(world, heldout=detailed),
                   "local_reference_mean_m": local.mean(axis=0).tolist(),
                   "local_reference_axis_span_mm": (np.ptp(local, axis=0) * 1000).tolist(),
                   "fitted_point_to_CAD_distance_mm": {
                       "min": float(distance.min() * 1000),
                       "mean": float(distance.mean() * 1000),
                       "max": float(distance.max() * 1000)},
                   "width_mapping_outside_joint_limits_count": int((~values["within_joint_limits"][ix]).sum())}
            item["cad"][mapping] = cad
        if detailed:
            item["category"] = row["category"]
            item["contact_evidence_in_pivot_report"] = row["contact_evidence"]
            item["pivot_heldout_rms_distance_mm"] = row["temporal_diagnostics"]["heldout_rms_distance_mm"]
        return item

    windows_path = pivot_path.with_name("pivot_windows.parquet")
    windows = pd.read_parquet(windows_path)
    flat = []
    for row in windows.to_dict("records"):
        comparison = one_window(row)
        item = {k: comparison[k] for k in ("hand", "first_pose_index", "last_pose_index",
                                          "start_s", "end_s", "rotation_diameter_deg",
                                          "passes_numeric_screen")}
        item["fitted_pivot_rms_mm"] = comparison["independent_fitted_point_residual"]["rms_distance_mm"]
        for mapping, cad in comparison["cad"].items():
            item[f"{mapping}.rms_mm"] = cad["rms_distance_mm"]
            item[f"{mapping}.fitted_point_distance_mm"] = cad["fitted_point_to_CAD_distance_mm"]["mean"]
        flat.append(item)
    table = pd.DataFrame(flat)
    output_path = out_dir / "pivot_cad_comparison_windows.parquet"
    table.to_parquet(output_path, index=False)
    report = {
        "schema_version": "v4-pivot-cad-comparison-1",
        "status": "diagnostic_comparison_no_TCP_approval",
        "pivot_report": {"path": str(pivot_path), "sha256": sha256(pivot_path)},
        "pivot_windows_sha256": sha256(windows_path),
        "input_sha256": source_hashes,
        "script_sha256": sha256(Path(__file__)),
        "cad_source_audit_sha256": sha256(reference.audit_path),
        "method": "Independent forward transformation t_i + R_i*p_CAD(w_i), optimizing only each window's world center. Recorded widths are linearly interpolated between valid samples with a 30ms maximum bracket. Candidate-fit residuals are independently recomputed and required to match the pivot report.",
        "limitations": [
            "The selected intervals come from exploratory pivot screening; these are not independently collected calibration trials.",
            "Small residuals do not establish contact-point identity; limited rotation can make many different local points appear stationary.",
            "Large residuals refute a stationary CAD contact-center model for that interval, not necessarily the CAD dimensions themselves.",
            "The two nominal CAD references are compared without declaring either to be a physical calibration.",
            "Pivot points estimate position only under their assumptions; CAD orientation remains an externally chosen convention.",
        ],
        "selected_diagnostics": [one_window(row, detailed=True) for row in pivot["selected_diagnostics"]],
        "all_windows_table": {"path": str(output_path), "sha256": sha256(output_path), "rows": len(table)},
        "screened_summary": {},
    }
    for hand in ("left", "right"):
        subset = table[(table.hand == hand) & table.passes_numeric_screen]
        report["screened_summary"][hand] = {"windows": len(subset)}
        for column in ("fitted_pivot_rms_mm", *(f"{m}.rms_mm" for m in MAPPINGS),
                       *(f"{m}.fitted_point_distance_mm" for m in MAPPINGS)):
            report["screened_summary"][hand][column] = {
                "min": float(subset[column].min()), "max": float(subset[column].max())}
    (out_dir / "pivot_cad_comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pivot-report", type=Path, default=DEFAULT_OUT / "pivot_estimate.json")
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    report = compare(args.pivot_report, args.assets_dir, args.out_dir)
    print(json.dumps(report["screened_summary"], indent=2))
