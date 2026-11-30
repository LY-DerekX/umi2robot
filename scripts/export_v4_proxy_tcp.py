"""Export a conditional camera-origin TCP candidate with empirical stream alignment.

v2 subtracts the adopted CAD-root-to-projection-centre offset, retains the CAD
axis convention and applies explicitly estimated relative timing offsets. It is
not a measured physical calibration. The original v1 artifacts are preserved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from umi2robot.convert.alignment import shift_times
from umi2robot.convert.prepare import tcp_transforms
from umi2robot.convert.resample import bracket, interp_linear, interp_rot
from umi2robot.geometry.frames import make_T
from umi2robot.geometry.rotations import proper_rotation_mask
from v4_cad_reference import (
    DEFAULT_ASSETS, DEFAULT_NORMALIZED, PROJECT_ROOT, RECORDING_ID, SOURCE_BASENAME, V4CADReference, sha256,
)

LEGACY_OUT = PROJECT_ROOT / "runs/realomni_tcp_proxy_20261112"
DEFAULT_OUT = PROJECT_ROOT / "runs/v4_tcp_export"
DEFAULT_CORRECTIONS = PROJECT_ROOT / "evidence/sources/realomni_v4_empirical_corrections.json"
SOURCE_SHA256 = "da89529b13f18a6a5af75ebed509d132089bc0c17f6d18528b9912ac8be4c311"
MAX_WIDTH_M = 0.1033


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load_corrections(path):
    correction = json.loads(Path(path).read_text())
    if (correction.get("recording_id") != RECORDING_ID
            or correction.get("device_version") != "V4"
            or correction.get("source_sha256") != SOURCE_SHA256):
        raise ValueError("Correction evidence must identify this exact V4 recording")
    position = np.asarray(correction.get("projection_centre_in_urdf_root_m"), dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("Projection-centre correction must be a finite 3-vector in metres")
    alignment = correction.get("alignment", {})
    for key in ("recording_id", "device_version", "source_sha256"):
        if key in alignment and alignment[key] != correction[key]:
            raise ValueError("Time alignment and TCP correction scopes disagree")
    offsets = alignment.get("offsets_ns", {})
    expected = {f"{kind}.{hand}" for hand in ("left", "right") for kind in ("image", "width")}
    if set(offsets) != expected or any(isinstance(v, bool) or not isinstance(v, int) for v in offsets.values()):
        raise ValueError("Correction evidence must provide integer image/width offsets for both hands")
    return correction


def validate_normalized_contract(metadata):
    """Require the original verified Header timeline on every consumed stream."""
    meta = metadata.get("meta", {})
    prior = meta.get("empirical_alignment") or {}
    if meta.get("empirical_alignment_applied") or (isinstance(prior, dict) and prior.get("applied")):
        raise ValueError("Empirical alignment already applied to the input recording")
    clock = metadata.get("clocks", {}).get("realomni_recorded_header", {})
    if clock.get("verified") is not True or clock.get("method") != "source_specification" or clock.get("to"):
        raise ValueError("Use the verified original realomni_recorded_header reference clock")
    streams = metadata.get("streams", {})
    for hand in ("left", "right"):
        for kind in ("pose", "width", "image"):
            name = f"{kind}.{hand}"
            stream = streams.get(name, {})
            source = stream.get("time_source", {})
            if source.get("empirical_alignment_applied"):
                raise ValueError(f"Empirical alignment already applied to {name}")
            if (stream.get("clock") != "realomni_recorded_header" or stream.get("semantics") != "header"
                    or source.get("verified") is not True or source.get("field") != "header.timestamp"
                    or source.get("unit") != "ns" or not source.get("basis")):
                raise ValueError(f"{name}: expected verified original Header nanoseconds on realomni_recorded_header")
            if kind != "image" and stream.get("unit") != "m":
                raise ValueError(f"{name}: expected normalized metre units")
            if kind == "pose" and stream.get("reference") != "camera0_optical_center":
                raise ValueError(f"{name}: expected original camera0 optical-centre reference")


def align_width(query_ns, width, offset_ns=0):
    """Offset the encoder time axis, then use adjacent valid samples without extrapolation."""
    times = shift_times(width.t_ns.to_numpy(np.int64), offset_ns)
    values = width.v0.to_numpy(float)
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("Expected nonempty, strictly increasing width times")
    source_valid = width.valid.to_numpy(bool) & np.isfinite(values) & (values >= 0) & (values <= MAX_WIDTH_M)
    i, j, alpha, spans, valid = bracket(times, source_valid, query_ns, 30_000_000)
    result = np.full(len(query_ns), np.nan)
    result[valid] = interp_linear(values, i[valid], j[valid], alpha[valid])
    return result, valid, i, j, spans


def sample_pose(query_ns, pose):
    """Interpolate recorded pose on its unchanged reference time axis; maximum span 50 ms."""
    times = pose.t_ns.to_numpy(np.int64)
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("Expected nonempty, strictly increasing pose times")
    positions = pose[["px", "py", "pz"]].to_numpy(float)
    rotations = pose[[f"r{i}{j}" for i in range(3) for j in range(3)]].to_numpy(float).reshape(-1, 3, 3)
    good = pose.valid.to_numpy(bool) & np.isfinite(positions).all(axis=1) & proper_rotation_mask(rotations)
    i, j, alpha, spans, valid = bracket(times, good, query_ns, 50_000_000)
    out_p, out_r = np.full((len(query_ns), 3), np.nan), np.full((len(query_ns), 3, 3), np.nan)
    out_p[valid] = interp_linear(positions, i[valid], j[valid], alpha[valid])
    if valid.any():
        out_r[valid] = interp_rot(rotations, i[valid], j[valid], alpha[valid])
    return out_p, out_r, valid, i, j, spans


def candidate_positions(reference, widths, projection_centre, mapping="official_viewer"):
    return reference.evaluate(widths, mapping)["position_m"] - np.asarray(projection_centre, float)


def build_model(reference, correction, basis=DEFAULT_CORRECTIONS):
    delta = np.asarray(correction["projection_centre_in_urdf_root_m"], float)
    # Include joint-clamping breakpoints to avoid interpolating across a kink.
    knots = np.linspace(0, MAX_WIDTH_M, 208)
    for q in reference.joint_limits:
        w = (62.914 * np.cos(q + np.deg2rad(44.47))
             - 15.51 * np.cos(np.deg2rad(33)) + 19.517) / 500
        if 0 < w < MAX_WIDTH_M:
            knots = np.append(knots, w)
    knots = np.unique(knots)
    positions = candidate_positions(reference, knots, delta)
    transforms = make_T(np.broadcast_to(reference.rotation_matrix, (len(knots), 3, 3)), positions)
    basis = Path(basis).resolve()
    try:
        basis_name = str(basis.relative_to(PROJECT_ROOT))
    except ValueError:
        basis_name = str(basis)
    return {
        "version": "realomni-v4-camera-origin-candidate-2",
        "status": "approximate_tcp_candidate",
        "physically_calibrated": False,
        "recording_id": RECORDING_ID, "device_version": "V4", "source_sha256": SOURCE_SHA256,
        "applicable_hands": ["left", "right"], "basis": basis_name,
        "reference_frame_convention": "Recorded pose origin is provisionally identified with camera0 projection centre; axes retain the CAD-root convention",
        "composition": "T_world_candidate = T_world_recorded_pose @ T_reference_tcp(width_at_corrected_time)",
        "point_definition": "Candidate estimate of the CAD pad contact-area centroid midpoint, conditional on the origin and geometry assumptions; not a measured physical contact point",
        "nominal_cad_point_definition": reference.audit["contact_definition"]["description"],
        "orientation_status": "chosen_CAD_axes_not_estimated_from_motion",
        "projection_centre_in_urdf_root_m": delta.tolist(),
        "origin_formula": "p_recorded_tcp(w) = p_urdf_tcp(w) - projection_centre_in_urdf_root_m",
        "uncertainty": {
            "physical_accuracy_bound_mm": None,
            "origin_model_difference_from_v1_mm": float(np.linalg.norm(delta) * 1000),
            "origin_forward_difference_from_v1_mm": float(delta[0] * 1000),
            "interpretation": "About 20 mm is an origin-model sensitivity, not a confidence interval or a validated residual error bound",
            "width_mapping_sensitivity_is_total_accuracy": False,
            "remaining_sources": ["pose-origin attribution", "CAD/actual pad differences", "relative-time estimation", "VIO systematic errors"],
        },
        "width_dependent": True, "width_mapping": "official_viewer", "width_range_m": [0, MAX_WIDTH_M],
        "table": [{"width_m": float(w), "T_reference_tcp": t.tolist()} for w, t in zip(knots, transforms)],
    }


def metric_mm(delta):
    distance = np.linalg.norm(delta, axis=1) * 1000
    return {"max": float(distance.max()), "p95": float(np.percentile(distance, 95)),
            "rms": float(np.sqrt(np.mean(distance**2)))} if len(distance) else None


def add_tcp_columns(frame, valid, positions, rotations, local, reference):
    world, quat = np.full((len(frame), 3), np.nan), np.full((len(frame), 4), np.nan)
    if valid.any():
        world[valid] = positions[valid] + np.einsum("nij,nj->ni", rotations[valid], local[valid])
        quat[valid] = Rotation.from_matrix(rotations[valid] @ reference.rotation_matrix).as_quat(canonical=True)
    for i, label in enumerate("xyz"):
        frame[f"tcp_{label}_m"] = world[:, i]
        frame[f"local_tcp_{label}_m"] = local[:, i]
    for i, label in enumerate("xyzw"):
        frame[f"tcp_q{label}"] = quat[:, i]
    return world


def add_width_provenance(frame, width, valid, wi, wj, spans, offset_ns):
    raw = width.t_ns.to_numpy(np.int64)
    corrected = shift_times(raw, offset_ns)
    frame["width_axis_offset_ns"] = offset_ns
    frame["width_left_index"] = np.where(valid, wi, -1)
    frame["width_right_index"] = np.where(valid, wj, -1)
    frame["width_span_ns"] = np.where(valid, spans, -1)
    for side, ix in (("left", wi), ("right", wj)):
        frame[f"width_{side}_recorded_t_ns"] = np.where(valid, raw[ix], -1)
        frame[f"width_{side}_corrected_t_ns"] = np.where(valid, corrected[ix], -1)


def image_pairs(hand, image, pose, width, reference, delta, offsets):
    raw_times = image.t_ns.to_numpy(np.int64)
    times = shift_times(raw_times, offsets[f"image.{hand}"])
    pos, rot, pose_valid, pi, pj, ps = sample_pose(times, pose)
    widths, width_valid, wi, wj, ws = align_width(times, width, offsets[f"width.{hand}"])
    valid = image.valid.to_numpy(bool) & pose_valid & width_valid
    local = np.full((len(image), 3), np.nan)
    local[valid] = candidate_positions(reference, widths[valid], delta)
    reason = np.where(~image.valid.to_numpy(bool), "invalid_image", np.where(~pose_valid, "no_valid_pose_bracket", np.where(~width_valid, "no_valid_width_bracket", "")))
    frame = pd.DataFrame({"hand": hand, "image_index": np.arange(len(image)),
                          "image_frame_index": image.frame_index.to_numpy(np.int64),
                          "image_recorded_t_ns": raw_times, "effective_t_ns": times,
                          "image_axis_offset_ns": offsets[f"image.{hand}"],
                          "valid": valid, "invalid_reason": reason, "width_m": widths,
                          "pose_left_index": np.where(pose_valid, pi, -1),
                          "pose_right_index": np.where(pose_valid, pj, -1),
                          "pose_span_ns": np.where(pose_valid, ps, -1)})
    pose_times = pose.t_ns.to_numpy(np.int64)
    frame["pose_left_recorded_t_ns"] = np.where(pose_valid, pose_times[pi], -1)
    frame["pose_right_recorded_t_ns"] = np.where(pose_valid, pose_times[pj], -1)
    add_width_provenance(frame, width, width_valid, wi, wj, ws, offsets[f"width.{hand}"])
    add_tcp_columns(frame, valid, pos, rot, local, reference)
    return frame


def export(normalized, assets, out, corrections=DEFAULT_CORRECTIONS):
    normalized, out = Path(normalized).resolve(), Path(out).resolve()
    legacy = LEGACY_OUT.resolve()
    if out == legacy or out.is_relative_to(legacy):
        raise ValueError("The original v1 output is preserved; choose a different output directory")
    if out == normalized or out.is_relative_to(normalized):
        raise ValueError("Do not write derived artifacts into the normalized source")
    legacy_hashes = {str(p): file_hash(p) for p in sorted(legacy.rglob("*")) if p.is_file()}
    correction = load_corrections(corrections)
    delta = np.asarray(correction["projection_centre_in_urdf_root_m"], float)
    offsets = correction["alignment"]["offsets_ns"]
    meta_path = normalized / "meta.json"
    meta = json.loads(meta_path.read_text())
    source_path = Path(meta["meta"]["source_file"])
    if (meta["recording_id"] != RECORDING_ID or meta["meta"].get("device_version") != "V4"
            or source_path.name != SOURCE_BASENAME or file_hash(source_path) != SOURCE_SHA256):
        raise ValueError("This export is scoped to the audited V4 source recording")
    validate_normalized_contract(meta)
    reference = V4CADReference(assets)
    model = build_model(reference, correction, corrections)
    inputs = {str(meta_path): sha256(meta_path), str(Path(corrections).resolve()): sha256(Path(corrections))}
    p50 = candidate_positions(reference, 0.05, delta)
    report = {
        "schema_version": "realomni-tcp-candidate-2", "status": "approximate_tcp_candidate_exported",
        "recording_id": RECORDING_ID, "source_file": str(source_path), "source_sha256": SOURCE_SHA256,
        "method": "Nominal V4 CAD centre shifted to a candidate camera-origin frame; empirical relative stream alignment",
        "assumptions": [
            "The recorded pose origin is provisionally the physical camera0 projection centre; this is not uniquely established by one recording.",
            "Recorded pose axes use the CAD-root convention; TCP orientation remains the chosen CAD pad axes.",
            "The adopted projection centre is an approximate image-supported candidate, not an independently measured extrinsic.",
            "Relative stream offsets are applied once on the recorded pose time axis; they do not identify which hardware timestamp is wrong.",
        ],
        "physical_accuracy_bound_mm": None, "uncertainty": model["uncertainty"],
        "alignment": correction["alignment"],
        "alignment_formula": "effective_stream_time_ns = recorded_Header_ns + offset_ns; pose timestamps stay unchanged",
        "world_frames": "Each hand retains its recorded world frame; no cross-hand or cross-recording alignment is estimated",
        "coverage": "Only the identified V4 recording; other unknown-device recordings are outside scope",
        "audit_qualifications": [
            "Marker-fit mean shifts depend on marker-to-CAD placement assumptions; camera position and common marker height are not uniquely separable.",
            "Pure adopted translation improved 34/37 reconstructed silhouette frames; 37/37 belongs to a joint camera-position plus pad-thickness fit.",
            "Window-dependent origin estimates show estimator/systematic sensitivity; they do not establish that a physical origin changes position with frequency.",
            "Opening-map sensitivity near 1.1 mm excludes origin, geometry, timing and VIO errors.",
        ],
        "cad_provenance": reference.provenance,
        "implementation_sha256": {str(Path(__file__).resolve()): sha256(Path(__file__)),
                                  **{str(PROJECT_ROOT / name): sha256(PROJECT_ROOT / name) for name in (
                                      "scripts/v4_cad_reference.py", "src/umi2robot/convert/alignment.py",
                                      "src/umi2robot/convert/resample.py")}},
        "example_at_50mm": {"translation_m": p50.tolist(),
                            "rotation_quat_xyzw": Rotation.from_matrix(reference.rotation_matrix).as_quat().tolist(),
                            "T_reference_tcp": make_T(reference.rotation_matrix, p50).tolist()},
        "legacy_v1": {"directory": str(legacy), "preserved_file_sha256": legacy_hashes}, "hands": {},
    }
    frames, pairs = [], []
    for hand in ("left", "right"):
        paths = {kind: normalized / f"stream_{kind}.{hand}.parquet" for kind in ("pose", "width", "image")}
        inputs.update({str(p): sha256(p) for p in paths.values()})
        pose, width, image = [pd.read_parquet(paths[kind]) for kind in ("pose", "width", "image")]
        times = pose.t_ns.to_numpy(np.int64)
        positions, rotations, pose_valid, _, _, _ = sample_pose(times, pose)
        widths, width_valid, wi, wj, spans = align_width(times, width, offsets[f"width.{hand}"])
        old_widths, old_width_valid, _, _, _ = align_width(times, width)
        valid = width_valid & pose_valid
        if not valid.any():
            raise ValueError(f"No valid pose/width pairs: {hand}")
        nominal = reference.evaluate(widths[valid])
        local = np.full((len(pose), 3), np.nan)
        local[valid] = nominal["position_m"] - delta
        exact = make_T(np.broadcast_to(reference.rotation_matrix, (valid.sum(), 3, 3)), local[valid])
        world_pose = make_T(rotations[valid], positions[valid])
        world_tcp = world_pose @ exact
        vector_form = positions[valid] + np.einsum("nij,nj->ni", rotations[valid], local[valid])
        composition_error = float(np.max(np.abs(world_tcp[:, :3, 3] - vector_form)))
        recovery_error = float(np.max(np.abs(world_tcp @ np.linalg.inv(exact) - world_pose)))
        table_error = np.linalg.norm(tcp_transforms(model, widths[valid])[:, :3, 3] - local[valid], axis=1)
        if composition_error > 1e-12 or recovery_error > 1e-12 or table_error.max() > 1e-6:
            raise ValueError("Numerical transform verification failed")
        reason = np.where(~pose_valid, "invalid_pose", np.where(~width_valid, "no_valid_width_bracket", ""))
        frame = pd.DataFrame({"hand": hand, "pose_index": np.arange(len(pose)), "t_ns": times,
                              "pose_recorded_t_ns": times, "pose_axis_offset_ns": 0,
                              "valid": valid, "invalid_reason": reason, "width_m": widths,
                              "width_without_timing_correction_m": old_widths})
        add_width_provenance(frame, width, width_valid, wi, wj, spans, offsets[f"width.{hand}"])
        world = add_tcp_columns(frame, valid, positions, rotations, local, reference)
        common = valid & old_width_valid
        old_local = reference.evaluate(old_widths[common])["position_m"]
        world_old = positions[common] + np.einsum("nij,nj->ni", rotations[common], old_local)
        world_origin_only = positions[common] + np.einsum("nij,nj->ni", rotations[common], old_local - delta)
        for prefix, values in (("v1_proxy", world_old), ("origin_only", world_origin_only)):
            for i, label in enumerate("xyz"):
                frame[f"{prefix}_{label}_m"] = np.nan
                frame.loc[common, f"{prefix}_{label}_m"] = values[:, i]
        frames.append(frame)
        pair = image_pairs(hand, image, pose, width, reference, delta, offsets)
        pairs.append(pair)
        alternate = candidate_positions(reference, widths[valid], delta, "min_gap_fit")
        report["hands"][hand] = {
            "pose_samples": len(pose), "valid_tcp_samples": int(valid.sum()), "invalid_samples": int((~valid).sum()),
            "invalid_tcp_pose_indices": np.flatnonzero(~valid).tolist(),
            "image_samples": len(image), "valid_image_tcp_pairs": int(pair.valid.sum()),
            "invalid_image_indices": pair.loc[~pair.valid, "image_index"].tolist(),
            "width_range_m": [float(widths[valid].min()), float(widths[valid].max())],
            "local_translation_min_m": local[valid].min(axis=0).tolist(),
            "local_translation_max_m": local[valid].max(axis=0).tolist(),
            "local_translation_mean_m": local[valid].mean(axis=0).tolist(),
            "comparison_common_samples": int(common.sum()),
            "origin_only_vs_v1_mm": metric_mm(world_origin_only - world_old),
            "timing_only_vs_origin_only_mm": metric_mm(world[common] - world_origin_only),
            "combined_vs_v1_mm": metric_mm(world[common] - world_old),
            "width_mapping_sensitivity_mm": metric_mm(local[valid] - alternate),
            "viewer_clamped_samples": int(nominal["was_clamped"].sum()),
            "table_max_interpolation_error_mm": float(table_error.max() * 1000),
            "composition_max_error_m": composition_error, "inverse_recovery_max_error": recovery_error,
        }
    dense = np.linspace(0, MAX_WIDTH_M, 20001)
    table_error = np.linalg.norm(tcp_transforms(model, dense)[:, :3, 3] - candidate_positions(reference, dense, delta), axis=1)
    if table_error.max() > 1e-6:
        raise ValueError("TCP lookup table exceeds 1 micrometre approximation tolerance")
    report["table_dense_grid_max_interpolation_error_mm"] = float(table_error.max() * 1000)
    report["input_sha256"] = inputs
    for path, digest in {**inputs, **legacy_hashes}.items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Input or preserved v1 output changed during export: {path}")
    if file_hash(source_path) != SOURCE_SHA256:
        raise ValueError("Raw recording changed during export")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "tcp_model.json", model)
    table, pair_table = pd.concat(frames, ignore_index=True), pd.concat(pairs, ignore_index=True)
    for name, data in (("tcp_poses", table), ("image_tcp_pairs", pair_table)):
        data.to_parquet(out / f"{name}.parquet", index=False)
        data.to_csv(out / f"{name}.csv", index=False)
    files = ("tcp_model.json", "tcp_poses.parquet", "tcp_poses.csv", "image_tcp_pairs.parquet", "image_tcp_pairs.csv")
    report["artifacts"] = {name: {"path": str(out / name), "sha256": sha256(out / name)} for name in files}
    report["trajectory_columns"] = "tcp_{x,y,z}_m and tcp_q{x,y,z,w}: world pose of candidate; local_tcp_*: offset in recorded pose local frame; invalid rows have no TCP"
    report["pairing_columns"] = "image_recorded_t_ns is unchanged; effective_t_ns uses the estimated image offset; recorded and corrected bracketing timestamps identify exact source rows"
    report["source_and_legacy_unchanged"] = True
    write_json(out / "assessment.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path, default=DEFAULT_NORMALIZED)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--corrections", type=Path, default=DEFAULT_CORRECTIONS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    report = export(args.normalized, args.assets_dir, args.out, args.corrections)
    print(json.dumps({k: report[k] for k in ("status", "example_at_50mm", "hands", "artifacts")}, indent=2))


if __name__ == "__main__":
    main()
