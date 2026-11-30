"""SO-101 的 TCP 坐标轴与数据侧（RealOmni V4 候选 TCP）对齐：推导 tcp_rotation_xyzw 并写出依据。

数据侧 TCP 的三根轴（configs/tcp/realomni_v4_device_candidate.json）：x 沿指垫长度方向向前，y 从右指垫指向左指垫，
z = x × y，朝相机一侧。SO-101 这边 x 取夹指方向、y 取开合方向，剩下的只是“哪一侧算 z 的正方向”，也就是相机在哪一侧。
这里按官方腕部相机支架（SO-ARM100 的 Optional/SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module）装上后的位置来定：
支架用两颗 M3 螺钉固定在夹爪本体上，两个螺钉孔在官方网格里能找到，位置唯一。

官方文件不随本项目分发，先取到两个目录（与 so101_gripper_geometry.py 用的是同一提交）：

    R=https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/a758567
    mkdir so101_assets so101_cam_mount
    (cd so101_assets && curl -LO $R/Simulation/SO101/so101_new_calib.urdf \\
        -LO $R/Simulation/SO101/assets/wrist_roll_follower_so101_v1.stl -LO $R/Simulation/SO101/assets/moving_jaw_so101_v1.stl)
    (cd so101_cam_mount && curl -LO $R/Optional/SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module/stl/SO-ARM101_camera_wrist_mount.stl)

    python scripts/so101_tcp_axes.py --assets so101_assets --camera-mount so101_cam_mount/SO-ARM101_camera_wrist_mount.stl \\
        --out evidence/sources/so101_tcp_axes.json [--das-urdf ego_V4.urdf] [--dataset <合并库目录>]

--das-urdf（DAS V4 的 URDF）用来核对数据侧相机的朝向；--dataset 用来统计数据里夹爪绕夹指方向的滚转，
估计按这套轴执行时有多少帧会碰到腕转限位。两项都可以不给。
"""
import argparse
import glob
import hashlib
import itertools
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from umi2robot.robot.so101 import Chain, rpy_to_rotmat

SOURCE = {"repository": "https://github.com/TheRobotStudio/SO-ARM100", "commit": "a758567", "license": "Apache-2.0"}
WRIST = "wrist_roll_follower_so101_v1.stl"


def load_stl(path, R=np.eye(3), t=np.zeros(3), scale=1.0):
    raw = Path(path).read_bytes()
    count = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    tri = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count, 84)["v"].astype(float)
    tri = tri * scale @ R.T + t
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    return tri, cross / np.maximum(2 * area[:, None], 1e-12), area, tri.mean(1)


def round_holes(nrm, area, cen, r_lo=1.5, r_hi=1.8, min_directions=20):
    """Axis-aligned round holes of M3 clearance size: (axis, radius, centre on the two other axes, extent along the axis)."""
    best = {}
    for ax in range(3):
        a, b = [i for i in range(3) if i != ax]
        sel = (np.abs(nrm[:, ax]) < 0.05) & (area > 1e-4)
        P, N = cen[sel], nrm[sel]
        ang = np.degrees(np.arctan2(N[:, b], N[:, a]))
        for r in np.arange(r_lo, r_hi + 1e-9, 0.05):
            c = np.stack([P[:, a] + r * N[:, a], P[:, b] + r * N[:, b]], 1)      # a hole's wall normals point at its axis
            uniq, inv, cnt = np.unique(np.round(c / 0.15).astype(int), axis=0, return_inverse=True, return_counts=True)
            for u in np.where(cnt >= min_directions)[0]:
                m = inv == u
                directions = len(np.unique(np.round(ang[m] / 10)))
                if directions >= min_directions:
                    centre = c[m].mean(0)
                    key = (ax, round(centre[0] / 0.6), round(centre[1] / 0.6))
                    if key not in best or directions > best[key][0]:
                        best[key] = (directions, ax, float(r), centre, float(P[m][:, ax].min()), float(P[m][:, ax].max()))
    holes = []
    for h in sorted(best.values(), key=lambda v: -v[0]):               # one entry per hole: the fullest ring wins
        if not any(h[1] == k[0] and np.linalg.norm(h[3] - k[2]) < 1.0 for k in holes):
            holes.append(h[1:])
    return holes


def hole_pair(holes, spacing=None):
    """The two parallel holes that share an axis; with a spacing, the pair that far apart."""
    pairs = []
    for h1, h2 in itertools.combinations(holes, 2):
        if h1[0] == h2[0]:
            d = float(np.linalg.norm(h1[2] - h2[2]))
            if (spacing is None and 4 < d < 20) or (spacing is not None and abs(d - spacing) < 0.15):
                pairs.append((d, h1, h2))
    if len(pairs) != 1:
        raise SystemExit(f"Expected exactly one matching pair of M3 holes, found {len(pairs)}")
    return pairs[0]


def point(ax, centre, along):
    p = np.empty(3)
    a, b = [i for i in range(3) if i != ax]
    p[ax], p[a], p[b] = along, centre[0], centre[1]
    return p


def plane_faces(tri, nrm, area, cen):
    """Coplanar triangle groups: (unit normal, offset, area, points)."""
    key = np.round(np.c_[nrm * 60, (nrm * cen).sum(1, keepdims=True) / 0.2]).astype(int)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    total = np.bincount(inv, weights=area)
    out = []
    for u in np.argsort(-total)[:40]:
        m = inv == u
        n = nrm[m].mean(0)
        n /= np.linalg.norm(n)
        out.append((n, float((n * cen[m]).sum(1).mean()), float(total[u]), tri[m].reshape(-1, 3)))
    return out


def official_camera(assets: Path, mount_path: Path, urdf_root):
    """Pose of the official wrist camera plate in gripper_link (mm), from the two M3 holes both parts share."""
    link = {l.get("name"): l for l in urdf_root.findall("link")}
    visual = next(v for v in link["gripper_link"].findall("visual") if v.find("geometry/mesh").get("filename").endswith(WRIST))
    o = visual.find("origin")
    R = rpy_to_rotmat([float(v) for v in o.get("rpy").split()])
    t = np.array([float(v) for v in o.get("xyz").split()]) * 1000
    wtri, wn, wa, wc = load_stl(assets / WRIST, R, t, scale=1000.0)                  # the wrist part in gripper_link, mm
    mtri, mn, ma, mc = load_stl(mount_path)                                           # the mount in its own frame, mm
    spacing, m1, m2 = hole_pair(round_holes(mn, ma, mc))
    _, w1, w2 = hole_pair(round_holes(wn, wa, wc), spacing)
    m_ax, w_ax = m1[0], w1[0]
    # Mating faces: the mount's flat face square to its screw axis that the screws leave through, and the wrist
    # part's outer face around its two holes.
    m_faces = [f for f in plane_faces(mtri, mn, ma, mc) if abs(abs(f[0][m_ax]) - 1) < 1e-3]
    m_mate = max(m_faces, key=lambda f: f[2])
    m_sign = float(np.sign(m_mate[0][m_ax]))                                          # screws run this way into the arm
    w_mid = (point(w_ax, w1[2], 0) + point(w_ax, w2[2], 0)) / 2
    others = [i for i in range(3) if i != w_ax]
    near = (np.abs(np.abs(wn[:, w_ax]) - 1) < 1e-3) & (np.linalg.norm(wc[:, others] - w_mid[others], axis=1) < 12)
    hole_side = float(np.sign((w1[3] + w1[4]) / 2))                                   # the wall the holes go through
    outer = near & (np.sign(wn[:, w_ax]) == hole_side) & (np.sign(wc[:, w_ax]) == hole_side)
    levels = np.round(wc[outer, w_ax], 1)
    w_face = float(max(np.unique(levels), key=lambda v: wa[outer][levels == v].sum()))
    # Rigid transform mount -> gripper_link. The screw axis and the hole spacing fix it up to a half turn about the
    # screws; the camera has to look towards the fingertips, which picks the turn.
    m_c1, m_c2 = point(m_ax, m1[2], m_mate[1] * m_sign), point(m_ax, m2[2], m_mate[1] * m_sign)
    w_c1, w_c2 = point(w_ax, w1[2], w_face), point(w_ax, w2[2], w_face)
    e_m = np.eye(3)[m_ax] * m_sign                                                    # into the arm, mount frame
    e_w = -np.eye(3)[w_ax] * hole_side                                                # into the arm, gripper_link
    plates = [f for f in plane_faces(mtri, mn, ma, mc) if abs(f[0][m_ax]) < 0.95 and np.abs(f[0]).max() < 0.99 and f[2] > 300]
    plate = max(plates, key=lambda f: abs((f[3].mean(0) - m_c1) @ e_m))               # the flat face farthest from the wall
    look_m = plate[0] if plate[0] @ e_m > 0 else -plate[0]                            # the camera looks back at the arm
    front = max((f for f in plates if np.allclose(f[0], look_m, atol=0.02)), key=lambda f: f[2])
    centre_m = (front[3].min(0) + front[3].max(0)) / 2
    e1 = np.cross(look_m, np.eye(3)[np.argmin(np.abs(look_m))])
    e1 /= np.linalg.norm(e1)
    size = [float(np.ptp(front[3] @ e1)), float(np.ptp(front[3] @ np.cross(look_m, e1)))]
    if (m_c1 - centre_m) @ e_m < 20 or min(size) < 28:
        raise SystemExit("The camera plate should be a 32 mm class plate standing clear of the mounting wall")
    candidates = []
    for a_m, b_m, a_w, b_w in ((m_c1, m_c2, w_c1, w_c2), (m_c1, m_c2, w_c2, w_c1)):
        u_m, u_w = (b_m - a_m) / np.linalg.norm(b_m - a_m), (b_w - a_w) / np.linalg.norm(b_w - a_w)
        Rm = np.stack([e_m, u_m, np.cross(e_m, u_m)], 1)
        Rw = np.stack([e_w, u_w, np.cross(e_w, u_w)], 1)
        Rgm = Rw @ Rm.T
        candidates.append((Rgm, a_w - Rgm @ a_m))
    return {"wrist": (wtri, w_ax, hole_side, w_face, w_c1, w_c2), "spacing": spacing, "candidates": candidates,
            "look_m": look_m, "centre_m": centre_m, "plate_size_mm": size}


def roll_from_upright(z_axis, approach):
    """Angle of z_axis about the approach axis, measured from the most upward direction square to the approach."""
    up = np.array([0.0, 0.0, 1.0])
    u = up - approach * (approach @ up)[..., None]
    norm = np.linalg.norm(u, axis=-1)
    ok = norm > 0.2
    u = u[ok] / norm[ok, None]
    z, a = z_axis[ok], approach[ok]
    return np.degrees(np.arctan2(np.einsum("ij,ij->i", np.cross(u, z), a), np.einsum("ij,ij->i", u, z))), ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--camera-mount", required=True)
    ap.add_argument("--robot", default="configs/robots/so101.yaml")
    ap.add_argument("--tcp-model", default="configs/tcp/realomni_v4_device_candidate.json")
    ap.add_argument("--das-urdf", help="DAS V4 URDF, to read the dataset camera's optical axes (joint_ca2)")
    ap.add_argument("--dataset", help="merged LeRobot dataset root, for roll statistics")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    robot = yaml.safe_load(Path(args.robot).read_text(encoding="utf-8"))
    assets = Path(args.assets)
    urdf_text = (assets / "so101_new_calib.urdf").read_text(encoding="utf-8")
    if hashlib.sha256(urdf_text.encode()).hexdigest() != robot["urdf_sha256"]:
        raise SystemExit("The URDF in --assets is not the one pinned by the robot config")
    root = ET.fromstring(urdf_text)
    joint = {j.get("name"): j for j in root.findall("joint")}
    mm = lambda v: np.round(np.asarray(v, float), 2).tolist()
    unit = lambda v: (np.round(np.asarray(v, float), 4) + 0.0).tolist()

    # ---- dataset side: what the three TCP axes mean
    model = json.loads(Path(args.tcp_model).read_text(encoding="utf-8"))
    rows = sorted(model["table"], key=lambda r: r["width_m"])
    T = np.asarray(rows[len(rows) // 2]["T_reference_tcp"], float)
    if any(not np.allclose(np.asarray(r["T_reference_tcp"])[:3, :3], T[:3, :3]) for r in rows):
        raise SystemExit("The dataset TCP rotation changes with the opening; the alignment below assumes it is fixed")
    camera_in_tcp = T[:3, :3].T @ (-T[:3, 3]) * 1000                    # the recorded pose origin is the camera centre
    dataset = {"tcp_model": args.tcp_model, "tcp_model_sha256": sha(args.tcp_model), "version": model["version"],
               "axes": {"x": "pad longitudinal axis, forwards along the fingers", "y": "from the right pad to the left pad",
                        "z": "x cross y, the camera's side"},
               "definition": model["nominal_cad_point_definition"],
               "camera_centre_in_tcp_axes_mm": mm(camera_in_tcp), "at_opening_m": rows[len(rows) // 2]["width_m"]}
    if camera_in_tcp[0] >= 0 or camera_in_tcp[2] <= 0:
        raise SystemExit("Expected the dataset camera behind (-x) and on the +z side of its TCP")
    if args.das_urdf:
        ca = {j.get("name"): j for j in ET.parse(args.das_urdf).getroot().findall("joint")}["joint_ca2"]
        R_cam = Rotation.from_euler("xyz", [float(v) for v in ca.find("origin").get("rpy").split()]).as_matrix()
        cam_axes = T[:3, :3].T @ R_cam                                   # columns: image right, image down, forwards
        dataset["camera_optical_axes_in_tcp_axes"] = {"image_right": unit(cam_axes[:, 0]), "image_down": unit(cam_axes[:, 1]),
                                                      "forward": unit(cam_axes[:, 2])}
        dataset["camera_pitch_below_fingers_deg"] = round(float(np.degrees(np.arcsin(-cam_axes[2, 2]))), 2)
        dataset["das_urdf_sha256"] = sha(args.das_urdf)

    # ---- SO-101 side: the tip frame's axes, and where the official wrist camera sits
    frame, pivot = joint["gripper_frame_joint"], joint[robot["gripper"]["joint"]]
    G_F = np.eye(4)
    G_F[:3, :3] = rpy_to_rotmat([float(v) for v in frame.find("origin").get("rpy").split()])
    G_F[:3, 3] = np.array([float(v) for v in frame.find("origin").get("xyz").split()]) * 1000
    closing_tip = np.asarray(robot["gripper"]["geometry"]["closing_axis_tip"], float)     # fixed pad face -> moving jaw
    cam = official_camera(assets, Path(args.camera_mount), root)
    wtri, w_ax, hole_side, w_face, w_c1, w_c2 = cam["wrist"]
    # Finger direction: the tip frame lies ahead of the jaw pivot; what is left of that offset after removing the
    # closing axis and the pivot axis runs along the fingers.
    F = G_F[:3, 3]
    G_J = rpy_to_rotmat([float(v) for v in pivot.find("origin").get("rpy").split()])
    pivot_axis_tip = G_F[:3, :3].T @ G_J @ np.array([float(v) for v in pivot.find("axis").get("xyz").split()])
    ahead = G_F[:3, :3].T @ (F - np.array([float(v) for v in pivot.find("origin").get("xyz").split()]) * 1000)
    ahead = ahead - closing_tip * (ahead @ closing_tip) - pivot_axis_tip * (ahead @ pivot_axis_tip)
    approach_tip = np.round(ahead / np.linalg.norm(ahead), 3) + 0.0
    if abs(np.abs(approach_tip).max() - 1) > 1e-3 or abs(approach_tip @ closing_tip) > 1e-3:
        raise SystemExit("The fingers do not run along a tip-frame axis square to the closing axis")
    approach_tip = np.round(approach_tip)
    poses = []
    for Rgm, tgm in cam["candidates"]:
        centre_G, look_G = Rgm @ cam["centre_m"] + tgm, Rgm @ cam["look_m"]
        poses.append((centre_G, look_G, float(look_G @ (G_F[:3, :3] @ approach_tip))))
    centre_G, look_G, towards_tip = max(poses, key=lambda p: p[2])
    if towards_tip <= 0.5 or min(p[2] for p in poses) > 0:
        raise SystemExit("Could not tell which way round the camera mount goes")
    centre_tip = G_F[:3, :3].T @ (centre_G - F)
    look_tip = G_F[:3, :3].T @ look_G
    side = centre_tip - approach_tip * (centre_tip @ approach_tip) - closing_tip * (centre_tip @ closing_tip)
    z_tip = np.round(side / np.linalg.norm(side))                         # the camera's side of the gripper
    if abs(np.abs(z_tip).sum() - 1) > 1e-9:
        raise SystemExit("The camera is not on one side of the finger plane")
    x_tip, y_tip = approach_tip, np.cross(z_tip, approach_tip)
    if abs(abs(y_tip @ closing_tip) - 1) > 1e-9:
        raise SystemExit("The remaining axis is not the closing axis")
    R_tip_tcp = np.stack([x_tip, y_tip, z_tip], 1)
    quat = Rotation.from_matrix(R_tip_tcp).as_quat()
    quat = quat * (1 if quat[3] >= 0 else -1)

    def camera_in_tcp_axes(width):
        origin_tip = closing_tip * width / 2 * 1000                        # pad midpoint, no pads
        return R_tip_tcp.T @ (centre_tip - origin_tip)

    look_tcp = R_tip_tcp.T @ look_tip
    so101 = {
        "tip_link": robot["tip_link"],
        "axes_in_tip_frame": {"x": unit(x_tip), "y": unit(y_tip), "z": unit(z_tip)},
        "meaning": {"x": "along the fingers towards the fingertips",
                    "y": "from the moving jaw to the fixed jaw" if y_tip @ closing_tip < 0 else "from the fixed jaw to the moving jaw",
                    "z": "the side of the gripper body that carries the official wrist camera mount"},
        "jaw_roles": {"left_pad": "fixed jaw" if y_tip @ closing_tip < 0 else "moving jaw",
                      "right_pad": "moving jaw" if y_tip @ closing_tip < 0 else "fixed jaw"},
        "R_tip_tcp": (np.round(R_tip_tcp, 6) + 0.0).tolist(),
        "tcp_rotation_xyzw": (np.round(quat, 6) + 0.0).tolist(),
        "official_camera_mount": {
            "screw_holes_in_gripper_link_mm": [mm(w_c1), mm(w_c2)], "hole_spacing_mm": round(cam["spacing"], 2),
            "wall": f"{'+' if hole_side > 0 else '-'}{'xyz'[w_ax]} face of gripper_link at {w_face:g} mm",
            "plate_size_mm": mm(sorted(cam["plate_size_mm"])),
            "plate_centre_in_gripper_link_mm": mm(centre_G), "looks_along_in_gripper_link": unit(look_G),
            "plate_centre_in_tcp_axes_mm": {"closed": mm(camera_in_tcp_axes(0.0)), "opening_50mm": mm(camera_in_tcp_axes(0.05))},
            "looks_along_in_tcp_axes": unit(look_tcp),
            "pitch_below_fingers_deg": round(float(np.degrees(np.arcsin(-look_tcp[2]))), 2),
            "note": "Centre of the mount's camera plate, not a calibrated optical centre; the lens sits a few millimetres in front.",
        },
    }
    if so101["official_camera_mount"]["plate_centre_in_tcp_axes_mm"]["closed"][2] <= 0:
        raise SystemExit("The camera must end up on the +z side of the SO-101 TCP")

    # ---- what the choice costs: the wrist roll that holds the gripper upright, and the roll range that leaves
    chain = Chain.from_urdf(urdf_text, robot["base_link"], robot["tip_link"])
    roll_joint = chain.active[-1]
    lift, elbow, flex = np.deg2rad([-60.0, 50.0, 40.0])                    # a tabletop reach, approach about 30 deg down
    def roll_at(wr):
        Tb = chain.fk([0.0, lift, elbow, flex, wr])
        Rb = Tb[:3, :3] @ R_tip_tcp
        return float(roll_from_upright(Rb[None, :, 2], Rb[None, :, 0])[0][0])
    grid = np.deg2rad(np.arange(-180.0, 180.0, 0.1))
    upright = float(grid[np.argmin([abs(roll_at(w)) for w in grid])])
    slope = float(np.sign(roll_at(upright + 0.1) - roll_at(upright - 0.1)))  # +1: roll grows with the joint
    lo, hi = sorted([slope * (roll_joint.lower - upright), slope * (roll_joint.upper - upright)])
    limits = {"joint": roll_joint.name, "limits_deg": mm(np.degrees([roll_joint.lower, roll_joint.upper])),
              "upright_at_deg": round(float(np.degrees(upright)), 1),
              "reachable_roll_from_upright_deg": [round(float(np.degrees(lo)), 1), round(float(np.degrees(hi)), 1)],
              "note": "Roll of the TCP z axis about the approach axis, 0 when z is as upright as the approach allows; "
                      "evaluated for an approach about 30 degrees below horizontal."}
    if args.dataset:
        import pandas as pd
        S = np.concatenate([np.stack(pd.read_parquet(f, columns=["observation.state"])["observation.state"].values)
                            for f in sorted(glob.glob(str(Path(args.dataset) / "data/*/*.parquet")))]).astype(float)
        info = json.loads((Path(args.dataset) / "meta/info.json").read_text())
        names = info["features"]["observation.state"]["names"]
        hands = [n.split(".")[0] for n in names[::10]]
        stats = {}
        for k, hand in enumerate(hands):
            x, y = S[:, 10 * k + 3:10 * k + 6], S[:, 10 * k + 6:10 * k + 9]
            roll, ok = roll_from_upright(np.cross(x, y), x)
            stats[hand] = {"frames": int(ok.sum()), "approach_pitch_deg_p5_p50_p95": mm(np.percentile(np.degrees(np.arcsin(np.clip(x[ok, 2], -1, 1))), [5, 50, 95])),
                           "roll_deg_p1_p5_p50_p95_p99": mm(np.percentile(roll, [1, 5, 50, 95, 99])),
                           "outside_reachable_roll_percent": round(float(np.mean((roll < np.degrees(lo)) | (roll > np.degrees(hi))) * 100), 3),
                           "outside_with_z_flipped_percent": round(float(np.mean((roll > -np.degrees(lo)) | (roll < -np.degrees(hi))) * 100), 3)}
        limits["dataset"] = {"root": str(args.dataset), "total_frames": int(info["total_frames"]), "hands": stats,
                             "note": "outside_with_z_flipped is the same count had the other side of the gripper been called +z."}

    record = {"record": "so101_tcp_axes", "source": SOURCE,
              "files_sha256": {"so101_new_calib.urdf": sha(assets / "so101_new_calib.urdf"), WRIST: sha(assets / WRIST),
                               Path(args.camera_mount).name: sha(args.camera_mount)},
              "rule": "x and y follow the gripper itself (finger direction, closing direction). The sign of z, the only free "
                      "choice, is the side that carries the camera, as in the dataset.",
              "dataset": dataset, "so101": so101, "wrist_roll": limits,
              "limits": ["CAD nominal positions of the official mount; a different camera mount on the other side needs the opposite z "
                         "(tcp_rotation_xyzw [0.5, -0.5, 0.5, 0.5]).",
                         "Axis meaning only: nothing here was checked on the hardware, and the camera pose is not a calibration."]}
    Path(args.out).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"tcp_rotation_xyzw": so101["tcp_rotation_xyzw"], "axes_in_tip_frame": so101["axes_in_tip_frame"],
                      "jaw_roles": so101["jaw_roles"], "official_camera_mount": so101["official_camera_mount"],
                      "dataset_camera_centre_in_tcp_axes_mm": dataset["camera_centre_in_tcp_axes_mm"],
                      "dataset_camera_pitch_deg": dataset.get("camera_pitch_below_fingers_deg"), "wrist_roll": limits},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
