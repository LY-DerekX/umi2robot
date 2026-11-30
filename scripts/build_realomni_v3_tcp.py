"""Derive a V3 pad-centre model from the publisher's V3 CAD and recorded wrist images.

Fit the projection centre only on labelled V3 recordings.  Record per-recording pad
reprojection errors and gyro-to-pose axis alignment on labelled and held-out videos.
Paths in the input JSON are relative to the project root.  The resulting model is
a conditional offline estimate, not a hardware calibration.
"""
import argparse
import csv
import hashlib
import json
import struct
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import av
import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
CAD = Path("RealOmni UMI data/DAS_Gripper_V3.zip")
BASIS = Path("evidence/sources/realomni_v3_recovered_geometry.json")
MODEL = Path("configs/tcp/realomni_v3_recovered_candidate.json")
VIEWER = Path("runs/realomni_raw_rgb_20261111/strict_evidence_20261111/v4_geometry/ego_monitor_MonitorPane.js")
THUMB = (400, 325)


def xyz(element, key):
    return np.fromstring(element.attrib[key], sep=" ")


def load_geometry():
    with zipfile.ZipFile(ROOT / CAD) as z:
        prefix = "DAS_Gripper_V3/"
        urdf = ET.fromstring(z.read(prefix + "urdf/DAS_Gripper_V3.urdf"))
        js = {j.attrib["name"]: j for j in urdf.findall("joint")}
        pos = {k: xyz(j.find("origin"), "xyz") for k, j in js.items()}
        rot = {k: Rotation.from_euler("xyz", xyz(j.find("origin"), "rpy")).as_matrix() for k, j in js.items()}
        pads = []
        centers = []
        for link, sign in (("link_3", 1), ("link_4", -1)):
            raw = z.read(prefix + "meshes/" + link + ".STL")
            n, = struct.unpack_from("<I", raw, 80)
            dtype = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
            points = np.frombuffer(raw, dtype, n, 84)["vertices"].reshape(-1, 3).astype(float)
            # The physical pad face has textured ridges on a face tilted about 1 degree.
            # Select its exposed 1 mm layer then integrate the convex face footprint.
            tilt = np.deg2rad(1)
            depth = points[:, 0] * np.sin(tilt) + sign * points[:, 1] * np.cos(tilt)
            outer = points[depth <= depth.min() + .001]
            poly = outer[ConvexHull(outer[:, [0, 2]]).vertices].copy()
            poly[:, 1] = sign * (np.median(depth[depth <= depth.min() + .001]) - poly[:, 0] * np.sin(tilt)) / np.cos(tilt)
            areas = np.abs(np.cross(poly[1:-1] - poly[0], poly[2:] - poly[0])[:, 1])
            center = np.average((poly[1:-1] + poly[2:] + poly[0]) / 3, axis=0, weights=areas)
            pads.append(poly)
            centers.append(center)
    return pos, rot, pads, centers


def angle(width):
    # The archived official viewer maps das_gripper_v3 to its gripper-v4 visualizer.
    # Its opening formula applies to the V3 linkage here; the geometry is read from V3.
    q = np.arccos((500 * width + 15.51 * np.cos(np.deg2rad(33)) - 19.517) / 62.914) - np.deg2rad(44.47)
    return np.clip(q, 0, .925)


def pad_points(geom, width, side, poly=True):
    pos, rot, pads, centers = geom
    parent = ("joint_1", "joint_2")[side]
    child = ("joint_3", "joint_4")[side]
    q = angle(width) * (-1 if side == 0 else 1)
    hinge = Rotation.from_euler("z", q).apply(pos[child])
    return pos[parent] + ((pads if poly else centers)[side] + hinge) @ rot[parent].T


def project(points, optical_center, cam_rot, intr):
    xyz_cam = (points - optical_center) @ cam_rot
    r = np.hypot(xyz_cam[:, 0], xyz_cam[:, 1])
    theta = np.arctan2(r, xyz_cam[:, 2])
    u = theta * theta
    k, d = intr
    theta_dist = theta * (1 + u * (d[0] + u * (d[1] + u * (d[2] + u * d[3]))))
    return xyz_cam[:, :2] * (theta_dist / np.maximum(r, 1e-12))[:, None] * k[:2] + k[2:]


def polygon_center(uv):
    mom = cv2.moments(cv2.convexHull(uv.astype(np.float32)))
    return np.asarray([mom["m10"], mom["m01"]]) / mom["m00"]


def blue_pads(im):
    b, g, r = im.transpose(2, 0, 1).astype(np.int16)
    blue = ((b - np.maximum(g, r) > 7) & (b > 1.32 * r) & (b > 26)).astype(np.uint8)
    blue[:int(.45 * THUMB[1])] = 0
    _, _, stats, cents = cv2.connectedComponentsWithStats(blue)
    out = []
    for st, center in zip(stats[1:], cents[1:]):
        x, y, w, h, area = st
        if 100 <= area <= 2500 and 5 <= w <= 100 and 12 <= h <= 100 and area >= .28 * w * h:
            out.append((center, area))
    return out


def scan(path, *, keep_edges=False, selected_hands=(0, 1), read_visual_width=None):
    topics = ["vio/eef_pose", "sensor/imu", "sensor/magnetic_encoder", "sensor/camera0/camera_info", "sensor/camera0/compressed"]
    hands = [dict(width=[], pose=[], gyro=[], frames=[], edges=[], visual_widths=[], intr=None, count=0) for _ in range(2)]
    decoders = [av.CodecContext.create("h264", "r") for _ in hands]
    with path.open("rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, ch, _, msg in reader.iter_decoded_messages(topics=[f"/robot{h}/{t}" for h in selected_hands for t in topics]):
            h = int(ch.topic[6])
            hand = hands[h]
            t = int(msg.header.timestamp)
            if ch.topic.endswith("camera_info"):
                if len(msg.K) == 9 and len(msg.D) >= 4 and hand["intr"] is None:
                    sx, sy = THUMB[0] / msg.width, THUMB[1] / msg.height
                    intr = [msg.K[0] * sx, msg.K[4] * sy, (msg.K[2] + .5) * sx - .5, (msg.K[5] + .5) * sy - .5]
                    hand["intr"] = (np.array(intr), np.array(msg.D[:4]))
            elif ch.topic.endswith("eef_pose"):
                q = msg.pose.orientation
                hand["pose"].append((t, [q.x, q.y, q.z, q.w]))
            elif ch.topic.endswith("/imu"):
                g = msg.angular_velocity
                hand["gyro"].append((t, [g.x, g.y, g.z]))
            elif ch.topic.endswith("magnetic_encoder"):
                hand["width"].append((t, msg.value))
            elif ch.topic.endswith("compressed"):
                try:
                    frames = decoders[h].decode(av.Packet(bytes(msg.data)))
                except av.error.InvalidDataError:
                    continue
                for frame in frames:
                    hand["count"] += 1
                    if hand["count"] % 17 == 1:
                        im = frame.reformat(width=THUMB[0], height=THUMB[1], format="bgr24").to_ndarray()
                        hand["frames"].append((t, blue_pads(im)))
                        if read_visual_width is not None:
                            hand["visual_widths"].append((t, read_visual_width(frame)))
                        if keep_edges:
                            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                            edges = cv2.Canny(gray, 20, 60)
                            distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
                            hand["edges"].append((t, distance.astype(np.float16)))
    return [hands[h] for h in selected_hands]


def guess_axes(hand, imu_rotation):
    times, quats = zip(*hand["pose"])
    ti, gyros = zip(*hand["gyro"])
    t0 = times[0]
    t = (np.array(times) - t0) / 1e9
    ti = (np.array(ti) - t0) / 1e9
    gyros = np.asarray(gyros)
    dt = np.diff(t)
    rs = Rotation.from_quat(quats)
    omega = (rs[:-1].inv() * rs[1:]).as_rotvec() / dt[:, None]
    mid = (t[1:] + t[:-1]) / 2
    keep = (dt > .012) & (dt < .07) & (mid > ti[0]+.12) & (mid < ti[-1]-.12)
    x = omega[keep]
    x = x - x.mean(0)
    best = (np.inf, None)
    for lag in np.arange(-.060, .061, .002):
        y = np.stack([np.interp(mid[keep]+lag, ti, gyros[:, i]) for i in range(3)], 1)
        y -= y.mean(0)
        r, _ = Rotation.align_vectors(y, x)
        err = np.mean((y-r.apply(x))**2)
        if err < best[0]:
            best = err, r
    return float(np.degrees((Rotation.from_matrix(imu_rotation) * best[1]).magnitude()))


def observations(hands, geom):
    pos, rot, _, _ = geom
    out, quality = [], []
    for h, hand in enumerate(hands):
        errs = guess_axes(hand, rot["joint_imu"])
        times, widths = map(np.asarray, zip(*hand["width"]))
        matched = 0
        for t, blobs in hand["frames"]:
            # Nearly stationary aperture windows make the image-to-encoder offset immaterial.
            widths_near = np.interp(t + np.array([-70, 0, 70])*1e6, times, widths)
            if np.ptp(widths_near) > .003 or not 0 <= widths_near[1] <= .1033 or hand["intr"] is None:
                continue
            chosen = []
            for side in (0, 1):
                points = pad_points(geom, widths_near[1], side)
                uv = project(points, pos["joint_ca2"], rot["joint_ca2"], hand["intr"])
                expected = polygon_center(uv)
                area = cv2.contourArea(cv2.convexHull(uv.astype(np.float32)))
                candidates = [(np.linalg.norm(c-expected), tuple(c)) for c, a in blobs
                              if .35 * area < a < 2.0 * area and np.linalg.norm(c-expected) < 45]
                if candidates:
                    chosen.append((points, hand["intr"], min(candidates)[1], widths_near[1]))
            # Requiring two distinct blue pads suppresses background objects and hand occlusions.
            if len(chosen) == 2 and chosen[0][2] != chosen[1][2]:
                out.extend(chosen)
                matched += 1
        quality.append(dict(hand=h, decoded_frames=hand["count"], sampled_frames=len(hand["frames"]),
                            visible_stable_pairs=matched, gyro_to_cad_axes_difference_deg=errs))
    return out, quality


def residual(records, cam, rotation):
    return np.asarray([polygon_center(project(points, cam, rotation, intr)) - obs
                       for points, intr, obs, _ in records])


def summarize(records, cam, rotation):
    if not records:
        return {"pad_observations": 0}
    err = np.linalg.norm(residual(records, cam, rotation), axis=1)
    return dict(pad_observations=len(err), width_range_m=np.quantile([r[3] for r in records], [0, 1]).tolist(),
                median_error_at_400px=float(np.median(err)), p90_error_at_400px=float(np.quantile(err, .9)))


def verify_edges(path, geom, cam):
    """Image-only validation of projected pad outlines with two translated controls.

    Sample the same stable intervals without blue-mask detection.  Use open pads
    for which both surfaces have visible area, and include all eligible frames.
    """
    return edge_distances(scan(path, keep_edges=True), geom, cam)


def edge_distances(hands, geom, cam):
    results = []
    for hand in hands:
        times, widths = map(np.asarray, zip(*hand["width"]))
        distances = []
        for t, image in hand["edges"]:
            near = np.interp(t + np.array([-70, 0, 70]) * 1e6, times, widths)
            if np.ptp(near) > .003 or not .030 <= near[1] <= .1033:
                continue
            for side in (0, 1):
                points = pad_points(geom, near[1], side)
                uv = project(points, cam, geom[1]["joint_ca2"], hand["intr"])
                hull = cv2.convexHull(uv.astype(np.float32))[:, 0]
                segments = np.roll(hull, -1, axis=0) - hull
                perim = np.r_[0.0, np.cumsum(np.linalg.norm(segments, axis=1))]
                positions = np.linspace(0, perim[-1], 72, endpoint=False)
                outline = np.vstack([hull, hull[0]])
                sampled = np.column_stack([np.interp(positions, perim, outline[:, k]) for k in (0, 1)])
                x, y = np.rint(sampled).astype(int).T
                if x.min() < 12 or x.max() + 12 >= image.shape[1] or y.min() < 0 or y.max() >= image.shape[0]:
                    continue
                distances.append([float(np.mean(image[y, x+shift])) for shift in (0, -12, 12)])
        if distances:
            d = np.asarray(distances)
            means = np.median(d, axis=0)
            results.append(dict(visible_pad_outlines=len(d), median_outline_mean_distance_px=means[0],
                                control_minus12_px=means[1], control_plus12_px=means[2]))
        else:
            results.append(dict(visible_pad_outlines=0))
    return results


def edges_confirm(outcomes):
    return len(outcomes) == 2 and all(
        hand["visible_pad_outlines"] >= 4 and hand["median_outline_mean_distance_px"] < 4 and
        hand["median_outline_mean_distance_px"] < min(hand["control_minus12_px"], hand["control_plus12_px"])
        for hand in outcomes
    )


def build_model(geom, cam):
    table = []
    for width in np.linspace(0, .1033, 208):
        center = np.mean([pad_points(geom, width, side, poly=False) for side in (0, 1)], 0)
        transform = np.eye(4)
        transform[:3, :3] = geom[1]["joint_1"]
        transform[:3, 3] = center - cam
        table.append(dict(width_m=float(width), T_reference_tcp=transform.tolist()))
    return dict(version="realomni-v3-paired-calibration-pad-center-1", status="approximate_tcp_candidate",
                physically_calibrated=False, device_version="V3", applicable_hands=["left", "right"],
                basis=str(BASIS), reference_frame_convention="Recorded pose at camera0 optical centre in V3 CAD-root axes",
                point_definition="V3 CAD midpoint of the two pad contact-area centroids, expressed relative to camera0",
                nominal_cad_point_definition="Use the convex xz footprint of the outermost 1 mm textured pad layer, area-weight each footprint centroid, then average the two centroids after URDF forward kinematics.",
                uncertainty=dict(physical_accuracy_bound_mm=None,
                                 method="Independent optical-centre fit and held-out silhouette reprojection; residuals are reported in image pixels only",
                                 source=str(BASIS),
                                 limitations=["Assembly differences, pose origin, real pad geometry and aperture mapping lack physical calibration."]),
                orientation_status="V3 CAD local +x along each pad toward the fingertip, +y from right pad to left, +z = x cross y; same choice as V4",
                projection_centre_in_urdf_root_m=cam.tolist(), width_dependent=True,
                width_mapping="official viewer gripper opening formula with V3 joint limits",
                width_range_m=[0, .1033], table=table)


def validate_sources(samples):
    manifest = ROOT / "configs/manifests/realomni_v3_recovered.csv"
    with manifest.open() as handle:
        rows = list(csv.DictReader(handle))
    raw_folder = CAD.parent
    known = {str(raw_folder / row["v3_reference_path"]): row["v3_reference_sha256"] for row in rows}
    recovered = {str(raw_folder / row["path"]): row["sha256"] for row in rows}
    for row in samples:
        if row["group"] in ("known_fit", "known_holdout"):
            allowed = known
        elif row["group"] == "recovered_holdout":
            allowed = recovered
        else:
            raise ValueError(f"Unknown validation group {row['group']!r}")
        expected = allowed.get(row["path"])
        if expected is None:
            raise ValueError(f"Unlisted calibration source {row['path']}")
        with (ROOT / row["path"]).open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Geometry source differs from verified manifest {row['path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="JSON list of {group: known_fit/known_holdout/recovered_holdout, path}")
    parser.add_argument("--write-model", action="store_true")
    parser.add_argument("--report", type=Path, default=ROOT / BASIS)
    args = parser.parse_args()
    sample_list = json.loads(args.samples.read_text())
    if isinstance(sample_list, dict):
        sample_list = sample_list["samples"]
    samples = [{"group": row["group"], "path": row["path"]} for row in sample_list]
    if len({r["path"] for r in samples}) != len(samples):
        raise ValueError("Fit and validation recordings must be distinct")
    validate_sources(samples)
    geom = load_geometry()
    pos, rot, _, _ = geom
    records, quality = [], []
    for sample in samples:
        obs, diag = observations(scan(ROOT / sample["path"]), geom)
        print(sample["group"], Path(sample["path"]).stem, "pads",len(obs),"axis",[round(h["gyro_to_cad_axes_difference_deg"],2) for h in diag], flush=True)
        records.append(obs)
        quality.append(dict(**sample, hands=diag))
    train = sum((rec for s, rec in zip(samples, records) if s["group"] == "known_fit"), [])
    sol = least_squares(lambda center: residual(train, center, rot["joint_ca2"]).ravel(), pos["joint_ca2"],
                        loss="soft_l1", f_scale=1.5, bounds=(-.05,.05))
    for rec, row in zip(records, quality):
        row["fitted"] = summarize(rec, sol.x, rot["joint_ca2"])
        row["nominal"] = summarize(rec, pos["joint_ca2"], rot["joint_ca2"])
    for row in quality:
        if row["fitted"].get("median_error_at_400px", np.inf) > 8:
            row["gray_outline_check"] = verify_edges(ROOT / row["path"], geom, sol.x)
    report = dict(version="v3-paired-calibration-geometry-1", archive=str(CAD),
                  archive_sha256=hashlib.sha256((ROOT / CAD).read_bytes()).hexdigest(),
                  recorded_pose_origin_source="evidence/sources/realomni_public_contract.json",
                  viewer_mapping_url="https://monitor.genrobot.click", viewer_bundle_sha256=hashlib.sha256((ROOT / VIEWER).read_bytes()).hexdigest(),
                  fitted_center_m=sol.x.tolist(), nominal_camera_link_m=pos["joint_ca2"].tolist(),
                  pad_centroids_local_m=np.asarray(geom[3]).tolist(), samples=quality,
                  limitations=["The blue pad footprint has unknown thickness and threshold-dependent boundaries.",
                               "The recorded pose origin uses the publisher's camera0 convention; solid geometry and unit variability are uncalibrated.",
                               "Small or occluded pads and fast opening changes are excluded from the image check.",
                               "A matched camera calibration does not identify the physical hardware model by itself."])
    report["accuracy_bound_mm"] = None
    report["fit_method"] = ("Soft-L1 fit of a common optical-centre translation in URDF axes from both pad "
                            "silhouettes, using labelled recordings only. Match distinct blue components to "
                            "the CAD on stable aperture intervals; residuals are centroid distances at 400x325.")
    report["axes_method"] = ("Fit recorded local angular velocity to body gyro with an independent delay search "
                             "and compare orientation to the fixed V3 URDF IMU joint.")
    report["edge_validation_method"] = ("When blue-centroid validation is inadequate, require both hands to pass "
                                        "a separate grayscale silhouette test with stable open pads, all eligible "
                                        "frames, a median below 4 px and better agreement than both +/-12 px controls.")
    args.report.write_text(json.dumps(report, indent=2)+"\n")
    if args.write_model:
        publish_model(report, geom)


def publish_model(report, geom):
    for group in ("known_fit", "known_holdout", "recovered_holdout"):
        subset = [row for row in report["samples"] if row["group"] == group]
        if not subset:
            raise ValueError(f"Missing independent data for {group}")
        for row in subset:
            adequate = row["fitted"].get("pad_observations", 0) >= 8
            if adequate:
                adequate = row["fitted"]["median_error_at_400px"] <= 8
            if not adequate and row["group"] == "recovered_holdout":
                adequate = edges_confirm(row.get("gray_outline_check", []))
            axes = [h["gyro_to_cad_axes_difference_deg"] for h in row["hands"]]
            if not adequate or not all(np.isfinite(a) and a <= 4 for a in axes):
                raise ValueError(f"Insufficient image or gyro support in {row['path']}")
    center = np.asarray(report["fitted_center_m"])
    model = build_model(geom, center)
    (ROOT / MODEL).write_text(json.dumps(model, indent=1) + "\n")


if __name__ == "__main__":
    main()
