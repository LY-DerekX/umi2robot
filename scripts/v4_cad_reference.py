"""Compare two nominal V4 CAD contact-center conventions using recorded widths.

Neither convention is a verified physical TCP calibration. The optional CAD
orientation is a chosen model convention, not an orientation estimated from data.
This script reads archived evidence and writes research outputs only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS = PROJECT_ROOT / "runs/realomni_raw_rgb_20261111/strict_evidence_20261111/v4_geometry"
RECORDING_ID = "3b25dc72634f9ee1be72"
DEFAULT_NORMALIZED = PROJECT_ROOT / "runs/v4_contract/normalized" / RECORDING_ID
DEFAULT_OUT = PROJECT_ROOT / "runs/v4_cad_reference"
MAPPINGS = ("official_viewer", "min_gap_fit")
SOURCE_BASENAME = "d984ac0759394828bb8ab835a5d1a4d5.mcap"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _xyz(element, key="xyz"):
    return np.asarray([float(v) for v in element.attrib[key].split()])


class V4CADReference:
    """An independently recomputed nominal contact-center reference.

    ``evaluate(width_m, mapping)`` accepts a scalar or numpy array and returns
    arrays of the same leading shape. ``position_m`` is expressed in the
    official model's base_link frame. The physical pose-to-TCP relationship is
    not established by this class.
    """

    def __init__(self, assets_dir: Path = DEFAULT_ASSETS):
        self.assets_dir = Path(assets_dir).resolve()
        self.audit_path = self.assets_dir / "ego_v4_tcp_geometry.json"
        self.audit = json.loads(self.audit_path.read_text())
        self.provenance = {}
        for name, evidence in self.audit["sources"].items():
            path = self.assets_dir / name
            digest = sha256(path)
            if digest != evidence["sha256"]:
                raise ValueError(f"Archived source hash mismatch: {path}")
            self.provenance[name] = {"path": str(path), "sha256": digest,
                                     "url": evidence["url"]}
        tree = ET.parse(self.assets_dir / "ego_V4.urdf").getroot()
        self.joints = {j.attrib["name"]: j for j in tree.findall("joint")}
        self.centroids = {}
        self.bounds = {}
        for link, sign in (("link_3", 1), ("link_4", -1)):
            path = self.assets_dir / f"ego_V4_{link}.npz"
            if sha256(path) != self.audit["links"][link]["npz_sha256"]:
                raise ValueError(f"Decoded mesh hash mismatch: {path}")
            with np.load(path) as mesh:
                points, faces = mesh["vertices"], mesh["faces"]
            centers = points[faces].mean(axis=1)
            cross = np.cross(points[faces[:, 1]] - points[faces[:, 0]],
                             points[faces[:, 2]] - points[faces[:, 0]])
            # Projected area times winding: no normal normalization is needed.
            inward_projected_area = -sign * cross[:, 1] / 2
            front_layer = (centers[:, 0] * np.sin(np.deg2rad(1))
                           + sign * centers[:, 1] * np.cos(np.deg2rad(1))) < -.0353
            selected = front_layer & (inward_projected_area > 0)
            weights = inward_projected_area[selected]
            centroid = np.average(centers[selected], axis=0, weights=weights)
            expected = self.audit["links"][link]["local_contact_centroid_m"]
            if not np.allclose(centroid, expected, rtol=0, atol=1e-12):
                raise ValueError(f"Recomputed contact centroid disagrees: {link}")
            self.centroids[link] = centroid
            self.bounds[link] = (points.min(axis=0), points.max(axis=0))
            self.provenance[path.name] = {"path": str(path), "sha256": sha256(path)}
        self.provenance[self.audit_path.name] = {
            "path": str(self.audit_path), "sha256": sha256(self.audit_path)}
        limit = self.joints["joint_1"].find("limit")
        self.joint_limits = (float(limit.attrib["lower"]), float(limit.attrib["upper"]))
        arm = _xyz(self.joints["joint_3"].find("origin"))
        base_left = _xyz(self.joints["joint_1"].find("origin"))
        base_right = _xyz(self.joints["joint_2"].find("origin"))
        self.arm_length_m = float(np.hypot(arm[0], arm[1]))
        self.phi_rad = float(np.arctan2(arm[0], arm[1]))
        self.minimum_gap_offset_m = float(base_left[1] - base_right[1]
                                         + self.bounds["link_3"][0][1]
                                         - self.bounds["link_4"][1][1])
        self.rotation_matrix = self._link_transform("link_3", np.asarray(0.0))[0]
        self._verify_against_archived_geometry()

    def _joint_transform(self, name, q):
        element = self.joints[name]
        origin = element.find("origin")
        origin_rotation = Rotation.from_euler("xyz", _xyz(origin, "rpy")).as_matrix()
        axis = _xyz(element.find("axis"))
        q = np.asarray(q, dtype=float)
        rotations = Rotation.from_rotvec(q.reshape(-1, 1) * axis).as_matrix()
        rotations = (origin_rotation @ rotations).reshape(q.shape + (3, 3))
        return rotations, _xyz(origin)

    def _link_transform(self, link, q):
        if link == "link_3":
            parent, child, parent_q, child_q = "joint_1", "joint_3", q, -q
        elif link == "link_4":
            parent, child, parent_q, child_q = "joint_2", "joint_4", -q, q
        else:
            raise ValueError(link)
        r1, p1 = self._joint_transform(parent, parent_q)
        r2, p2 = self._joint_transform(child, child_q)
        return r1 @ r2, p1 + np.einsum("...ij,j->...i", r1, p2)

    def position_from_q(self, q):
        q = np.asarray(q, dtype=float)
        centers = []
        for link in ("link_3", "link_4"):
            rotation, translation = self._link_transform(link, q)
            centers.append(translation + np.einsum("...ij,j->...i", rotation,
                                                   self.centroids[link]))
        return (centers[0] + centers[1]) / 2

    def evaluate(self, width_m, mapping="official_viewer"):
        """Return nominal position and validity without selecting a correct model.

        official_viewer reproduces the source formula and URDF joint clamping.
        min_gap_fit assumes reported width equals the CAD minimum projected pad
        gap. Its out-of-limit values are marked invalid and are never clamped.
        Values outside the acos domain or negative widths raise ValueError.
        """
        width = np.asarray(width_m, dtype=float)
        if not np.all(np.isfinite(width)) or np.any(width < 0):
            raise ValueError("Widths must be finite and nonnegative, in metres")
        if mapping == "official_viewer":
            argument = (500 * width + 15.51 * np.cos(np.deg2rad(33)) - 19.517) / 62.914
            offset = np.deg2rad(44.47)
        elif mapping == "min_gap_fit":
            argument = (width - self.minimum_gap_offset_m) / (2 * self.arm_length_m)
            offset = self.phi_rad
        else:
            raise ValueError(f"Unknown mapping: {mapping!r}")
        if np.any(np.abs(argument) > 1):
            raise ValueError(f"Width outside the {mapping} acos domain")
        q_raw = np.arccos(argument) - offset
        lower, upper = self.joint_limits
        q = np.clip(q_raw, lower, upper) if mapping == "official_viewer" else q_raw
        return {
            "width_m": width, "q_raw_rad": q_raw, "q_rad": q,
            "was_clamped": q != q_raw,
            "within_joint_limits": (q >= lower) & (q <= upper),
            "raw_within_joint_limits": (q_raw >= lower) & (q_raw <= upper),
            "position_m": self.position_from_q(q),
            "minimum_gap_m": self.minimum_gap_offset_m
                             + 2 * self.arm_length_m * np.cos(q + self.phi_rad),
            "rotation_matrix_cad_convention": self.rotation_matrix.copy(),
        }

    def _verify_against_archived_geometry(self):
        for entry in self.audit["width_comparisons"]:
            for mapping, key in (("official_viewer", "official_viewer_clamped"),
                                 ("min_gap_fit", "nominal_min_gap_fit")):
                result = self.evaluate(entry["reported_width_m"], mapping)
                expected = entry[key]
                expected_position = np.asarray(expected["parent_T_tcp"])[:3, 3]
                if not np.allclose(result["position_m"], expected_position,
                                   rtol=0, atol=1e-12):
                    raise ValueError("Independent FK disagrees with archived geometry")
                if not np.isclose(result["minimum_gap_m"],
                                  expected["minimum_projected_pad_gap_m"],
                                  rtol=0, atol=1e-12):
                    raise ValueError("Analytic gap disagrees with archived mesh gap")


def _summary(values):
    values = np.asarray(values)
    return {"min": values.min(axis=0).tolist(), "max": values.max(axis=0).tolist(),
            "mean": values.mean(axis=0).tolist(),
            "std": values.std(axis=0).tolist()}


def build_report(reference, normalized_dir, out_dir):
    normalized_dir, out_dir = Path(normalized_dir).resolve(), Path(out_dir).resolve()
    metadata_path = normalized_dir / "meta.json"
    metadata = json.loads(metadata_path.read_text())
    if (metadata["recording_id"] != RECORDING_ID
            or metadata["meta"].get("device_version") != "V4"
            or Path(metadata["meta"]["source_file"]).name != SOURCE_BASENAME):
        raise ValueError("This research report is scoped to the identified V4 recording only")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": "v4-cad-reference-1",
        "status": "research_reference_not_verified_tcp",
        "recording_id": RECORDING_ID,
        "source_file_basename": SOURCE_BASENAME,
        "normalized_metadata_sha256": sha256(metadata_path),
        "provenance": reference.provenance,
        "script_sha256": sha256(Path(__file__)),
        "point_definition": reference.audit["contact_definition"],
        "orientation": {
            "status": "chosen_CAD_axes_not_estimated_or_confirmed_TCP_orientation",
            "rotation_matrix_parent_R_cad": reference.rotation_matrix.tolist(),
            "quaternion_xyzw": Rotation.from_matrix(reference.rotation_matrix).as_quat().tolist(),
            "axis_definition": "x: pad longitudinal axis; y: base +y; z: x cross y",
        },
        "mappings": {
            "official_viewer": {
                "definition": "Exact archived official viewer width formula followed by URDF joint limits",
                "q_raw_formula": "acos((500*w_m+15.51*cos(33deg)-19.517)/62.914)-44.47deg",
                "joint_limits_rad": list(reference.joint_limits),
            },
            "min_gap_fit": {
                "definition": "Assume reported aperture equals the CAD minimum projected pad gap; invert CAD gap",
                "q_raw_formula": "acos((w_m-K)/(2*L))-phi",
                "K_m": reference.minimum_gap_offset_m,
                "L_m": reference.arm_length_m, "phi_rad": reference.phi_rad,
                "clamping": "none; out-of-limit results are explicitly marked invalid",
            },
        },
        "limitations": [
            "Neither width mapping has been established as a calibrated physical pose-to-TCP transform.",
            "The point is a selected nominal CAD pad-area-centroid midpoint; it need not be the actual contact point.",
            "Pose-only pivot fitting can estimate a fixed-point position under a stationary-point assumption; it cannot identify a TCP orientation or prove that the point is a contact center.",
            "Selecting stationary intervals and evaluating the same intervals can bias residuals downward; independent intervals are needed for validation.",
            "CAD comparison does not establish the recording's physical finger-head type or calibration.",
        ],
        "hands": {},
    }
    rows = []
    for hand in ("left", "right"):
        path = normalized_dir / f"stream_width.{hand}.parquet"
        data = pd.read_parquet(path)
        data = data.loc[data["valid"].astype(bool)].copy()
        widths = data["v0"].to_numpy(dtype=float)
        result = {mapping: reference.evaluate(widths, mapping) for mapping in MAPPINGS}
        hand_report = {"source_path": str(path), "sha256": sha256(path),
                       "valid_sample_count": len(data), "width_m": _summary(widths),
                       "mappings": {}}
        row = pd.DataFrame({"hand": hand, "t_ns": data["t_ns"].to_numpy(), "width_m": widths})
        for mapping, values in result.items():
            position = values["position_m"]
            displacement = position - position.mean(axis=0)
            hand_report["mappings"][mapping] = {
                "q_rad": _summary(values["q_rad"]),
                "position_m": _summary(position),
                "position_axis_span_m": np.ptp(position, axis=0).tolist(),
                "distance_from_mean_m": _summary(np.linalg.norm(displacement, axis=1)),
                "minimum_gap_minus_width_m": _summary(values["minimum_gap_m"] - widths),
                "clamped_count": int(values["was_clamped"].sum()),
                "outside_joint_limits_count": int((~values["within_joint_limits"]).sum()),
            }
            for key in ("q_raw_rad", "q_rad", "minimum_gap_m", "within_joint_limits", "was_clamped"):
                row[f"{mapping}.{key}"] = values[key]
            for axis, label in enumerate("xyz"):
                row[f"{mapping}.p_{label}_m"] = position[:, axis]
        delta = result["official_viewer"]["position_m"] - result["min_gap_fit"]["position_m"]
        hand_report["mapping_distance_m"] = _summary(np.linalg.norm(delta, axis=1))
        hand_report["mapping_delta_xyz_m"] = _summary(delta)
        report["hands"][hand] = hand_report
        rows.append(row)
    table_path = out_dir / "cad_reference_samples.parquet"
    pd.concat(rows, ignore_index=True).to_parquet(table_path, index=False)
    report["sample_table"] = {"path": str(table_path), "sha256": sha256(table_path),
                               "rows": sum(len(row) for row in rows)}
    report_path = out_dir / "cad_reference.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--normalized-v4", type=Path, default=DEFAULT_NORMALIZED)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    report = build_report(V4CADReference(args.assets_dir), args.normalized_v4, args.out_dir)
    print(json.dumps({"status": report["status"], "sample_table": report["sample_table"],
                      "hands": {h: {"count": v["valid_sample_count"],
                                    "mapping_distance_m": v["mapping_distance_m"]}
                                for h, v in report["hands"].items()}}, indent=2))


if __name__ == "__main__":
    main()
