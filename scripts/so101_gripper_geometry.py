"""SO-101 夹爪几何：从官方 URDF 和夹指网格推导 gripper.geometry，并用网格核对开口公式。

官方文件（TheRobotStudio/SO-ARM100，与 configs/robots/so101.yaml 固定的 URDF 同一提交）不随本项目分发，先取到一个目录：

    R=https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/a758567/Simulation/SO101
    mkdir so101_assets && cd so101_assets
    curl -LO $R/so101_new_calib.urdf -LO $R/assets/wrist_roll_follower_so101_v1.stl -LO $R/assets/moving_jaw_so101_v1.stl

    python scripts/so101_gripper_geometry.py --assets so101_assets --out evidence/sources/so101_gripper_geometry.json

结论（详见输出文件）：gripper_frame_link 的原点在固定夹指内侧面（指垫落位面）上，不在两指中间；
两个夹指的内侧面在夹指转角 0° 时平行。几何量都在 gripper_link 的 x–z 平面内，y 是夹指转轴方向。
"""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

from umi2robot.robot.so101 import JawGripperMap, rpy_to_rotmat

SOURCE = {"repository": "https://github.com/TheRobotStudio/SO-ARM100", "commit": "a758567", "license": "Apache-2.0",
          "directory": "Simulation/SO101"}
FIXED, MOVING = "wrist_roll_follower_so101_v1.stl", "moving_jaw_so101_v1.stl"


def transform(origin) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = rpy_to_rotmat([float(v) for v in origin.get("rpy").split()])
    M[:3, 3] = [float(v) for v in origin.get("xyz").split()]
    return M


def surface_points(path: Path, n=800_000, seed=0) -> np.ndarray:
    """Area-weighted surface samples of a binary STL; vertices alone are too sparse on flat faces."""
    raw = path.read_bytes()
    count = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    tri = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count, 84)["v"].astype(float)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(count, n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[pick]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


def apply(M, p):
    return p @ M[:3, :3].T + M[:3, 3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", required=True, help="directory with so101_new_calib.urdf and the two gripper STL files")
    ap.add_argument("--robot", default="configs/robots/so101.yaml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assets = Path(args.assets)
    robot = yaml.safe_load(Path(args.robot).read_text(encoding="utf-8"))
    urdf_text = (assets / "so101_new_calib.urdf").read_text(encoding="utf-8")
    sha = lambda b: hashlib.sha256(b).hexdigest()
    if sha(urdf_text.encode()) != robot["urdf_sha256"]:
        raise SystemExit("The URDF in --assets is not the one pinned by the robot config")

    root = ET.fromstring(urdf_text)
    link = {l.get("name"): l for l in root.findall("link")}
    joint = {j.get("name"): j for j in root.findall("joint")}

    def visual(link_name, mesh):
        return next(transform(v.find("origin")) for v in link[link_name].findall("visual")
                    if v.find("geometry/mesh").get("filename").endswith(mesh))

    jaw_joint, frame_joint = joint[robot["gripper"]["joint"]], joint["gripper_frame_joint"]
    parent = jaw_joint.find("parent").get("link")
    if frame_joint.find("parent").get("link") != parent or frame_joint.find("child").get("link") != robot["tip_link"]:
        raise SystemExit("The tip frame and the jaw joint must hang from the same link")
    G_J, G_F = transform(jaw_joint.find("origin")), transform(frame_joint.find("origin"))
    own_axis = np.array([float(v) for v in jaw_joint.find("axis").get("xyz").split()])
    if not np.allclose(own_axis, [0, 0, 1]):
        raise SystemExit(f"Expected the jaw joint to rotate about its own z axis, got {own_axis}")
    axis = G_J[:3, :3] @ own_axis
    limits = [float(jaw_joint.find("limit").get(k)) for k in ("lower", "upper")]
    P, F = G_J[:3, 3], G_F[:3, 3]
    # The planar model below is written for this layout; a different URDF needs the derivation redone.
    if not np.allclose(np.abs(axis), [0, 1, 0], atol=1e-4):         # the URDF rounds pi/2 to 1.5708
        raise SystemExit(f"Expected the jaw to rotate about the parent link's y axis, got {axis}")

    fixed = apply(visual(parent, FIXED), surface_points(assets / FIXED))
    child = jaw_joint.find("child").get("link")
    jaw_local = apply(visual(child, MOVING), surface_points(assets / MOVING, seed=1))

    def jaw_at(q):
        c, s = np.cos(q), np.sin(q)
        Rq = np.eye(4)
        Rq[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]                # the joint axis is the jaw frame's z
        return apply(G_J @ Rq, jaw_local)

    near_y = lambda p: np.abs(p[:, 1] - F[1]) < 0.004
    # Fixed jaw: the pad landing is the plane through the tip frame origin, normal to x.
    patch = fixed[near_y(fixed) & (np.abs(fixed[:, 2] - F[2]) < 0.003) & (np.abs(fixed[:, 0] - F[0]) < 0.003)]
    fixed_face_x = float(patch[:, 0].max())
    opening_sign = 1.0 if jaw_at(0.3)[:, 0].max() > jaw_at(0.0)[:, 0].max() else -1.0
    if abs(fixed_face_x - F[0]) > 2e-5 or opening_sign != 1.0 or patch[:, 0].max() - np.percentile(patch[:, 0], 80) > 2e-5:
        raise SystemExit("The tip frame origin is not on a flat fixed-jaw face opening towards +x")
    column = lambda p: p[near_y(p) & (p[:, 0] > F[0] - 0.004) & (p[:, 0] < F[0] + 0.03)]
    landing = lambda p, x, sign: p[sign * (p[:, 0] - x) < 2e-4]         # within 0.2 mm of the face plane
    fixed_landing = landing(column(fixed), fixed_face_x, -1)
    fixed_tip_z = float(fixed_landing[fixed_landing[:, 2] < F[2]][:, 2].min())
    # Moving jaw at 0 deg: its landing is parallel to the fixed one.
    jaw0 = jaw_at(0.0)
    col0 = near_y(jaw0) & (jaw0[:, 0] < P[0]) & (jaw0[:, 2] < F[2] + 0.003)
    moving_face_x = float(jaw0[col0 & (np.abs(jaw0[:, 2] - F[2]) < 0.003)][:, 0].min())
    for lo, hi in ((-0.006, -0.005), (0.001, 0.002)):                 # towards the tip and towards the pivot
        band = col0 & (jaw0[:, 2] > F[2] + lo) & (jaw0[:, 2] < F[2] + hi)
        if abs(float(jaw0[band, 0].min()) - moving_face_x) > 2e-5:
            raise SystemExit("The moving-jaw landing is not parallel to the fixed one at 0 deg")
    landing_local = jaw_local[col0 & (jaw0[:, 0] - moving_face_x < 5e-4)]   # landing and its tip fillet

    def landing_at(q):
        c, s = np.cos(q), np.sin(q)
        Rq = np.eye(4)
        Rq[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        return apply(G_J @ Rq, landing_local)

    at_zero = landing_at(0.0)
    tip_points = at_zero[:, 2] < at_zero[:, 2].min() + 3e-4            # the rounded end of the landing, tracked as it turns

    def mesh_opening(q):
        """Smallest gap to the fixed face between the station height and the tip; the tip itself once it is above the station."""
        p = landing_at(q)
        below = p[p[:, 2] <= F[2] + 1e-4]
        if len(below) >= 50:
            return float(below[:, 0].min() - fixed_face_x)
        return float(p[tip_points, 0].min() - fixed_face_x)

    geometry = {"fixed_face_to_pivot_m": float(P[0] - fixed_face_x), "pivot_to_moving_face_m": float(P[0] - moving_face_x),
                "pivot_to_station_m": float(P[2] - F[2]), "fixed_tip_beyond_station_m": float(F[2] - fixed_tip_z)}
    # The moving tip is rounded; take the tip length that reproduces the mesh gaps while the jaw closes.
    closing = np.deg2rad(np.arange(-12, -1.5, 1.0))
    target = np.array([mesh_opening(q) for q in closing])

    def model(tip, angles):
        return JawGripperMap(0.0, 100.0, -10.0, 100.0, 0.0, {**geometry, "moving_tip_m": tip}).width_at_angle(angles)

    tips = np.arange(0.078, 0.086, 1e-5)
    geometry["moving_tip_m"] = float(tips[np.argmin([np.abs(model(t, closing) - target).max() for t in tips])])
    geometry = {k: round(v, 6) for k, v in geometry.items()}
    # Centre of the fixed fingertip's end face, in tip-frame axes: the point to touch marks with when checking the arm.
    finger = column(fixed)
    end = finger[finger[:, 2] < finger[:, 2].min() + 3e-4]
    end_centre = np.array([(end[:, 0].min() + end[:, 0].max()) / 2, F[1], finger[:, 2].min()])
    geometry["fixed_tip_centre_tip_m"] = (np.round(G_F[:3, :3].T @ (end_centre - F), 5) + 0.0).tolist()
    geometry["closing_axis_tip"] = (np.round(G_F[:3, :3].T @ np.array([opening_sign, 0, 0]), 5) + 0.0).tolist()

    degrees = [-12, -11, -10, -8, -5, -2, 0, 2, 5, 10, 15, 20, 25, 30, 33, 36, 40, 50, 60, 70, 80, 90, 100]
    rows = []
    for deg in degrees:
        q = np.deg2rad(deg)
        rows.append({"angle_deg": deg, "mesh_opening_mm": round(mesh_opening(q) * 1000, 3),
                     "model_opening_mm": round(float(model(geometry["moving_tip_m"], q)) * 1000, 3)})
    worst = max(abs(r["mesh_opening_mm"] - r["model_opening_mm"]) for r in rows)
    bare = JawGripperMap(0.0, 100.0, -60.0, 120.0, 0.0, geometry)       # wide angles: the table then spans touch..peak
    record = {
        "record": "so101_gripper_geometry", "source": SOURCE,
        "files_sha256": {"so101_new_calib.urdf": sha(urdf_text.encode()),
                         FIXED: sha((assets / FIXED).read_bytes()), MOVING: sha((assets / MOVING).read_bytes())},
        "frames": {"parent_link": parent, "tip_link": robot["tip_link"], "jaw_joint": robot["gripper"]["joint"],
                   "tip_origin_in_parent_m": np.round(F, 6).tolist(), "jaw_pivot_in_parent_m": np.round(P, 6).tolist(),
                   "jaw_axis_in_parent": np.round(axis, 6).tolist(), "jaw_limits_deg": np.round(np.degrees(limits), 3).tolist()},
        "findings": [
            "The tip frame origin lies on the fixed jaw's inner pad landing (flat face), not midway between the jaws.",
            "At a jaw angle of 0 deg the two pad landings are parallel; the moving jaw is the only moving part.",
            "Without pads the CAD jaws touch at about %.2f deg; the perpendicular opening peaks at about %.2f mm near %.1f deg."
            % (np.degrees(bare._angles[0]), bare.width_open_m * 1000, np.degrees(bare._angles[-1])),
        ],
        "geometry": geometry,
        "opening_definition": "Perpendicular to the fixed pad face: the smallest gap between the two pad faces from the tip "
                              "frame's height to the fingertip; the moving tip's distance once it has risen above that height.",
        "model_vs_mesh": {"rows": rows, "max_abs_difference_mm": round(worst, 3),
                          "note": "Mesh gaps come from sampled surface points of the official STL files, independent of the "
                                  "formula except for moving_tip_m, which is fitted to the closing angles (-12..-2 deg). "
                                  "Above about 34 deg the mesh value follows the rounded end of the moving pad landing, "
                                  "the formula a sharp corner; the roughly 0.5 mm difference is that rounding."},
        "limits": ["CAD nominal: printed parts, added pads and servo backlash are not in these files.",
                   "Reading-to-angle calibration and pad thickness are per arm (scripts/calibrate_so101_gripper.py)."],
    }
    Path(args.out).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"geometry": geometry, "max_abs_difference_mm": record["model_vs_mesh"]["max_abs_difference_mm"],
                      "findings": record["findings"]}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
