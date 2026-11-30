"""Fit an effective wrist-image projection offset from background scene tracks.

The wrist motion and camera0 pose origin come from the recording. Fit one
principal-point offset and a time lag to the explicit V3 reference, then freeze
the offset for the recovered wrists. The output is an offline projection check;
it does not change any camera intrinsics in the dataset or any TCP transform.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from build_realomni_v3_tcp import CAD, ROOT, load_geometry
from check_recovered_v3_wrist import MANIFEST, inspect


def read_scene(path, hand):
    times, poses, frames = [], [], []
    calibration = None
    decoder = av.CodecContext.create("h264", "r")
    topics = [f"/robot{hand}/{t}" for t in ("vio/eef_pose", "sensor/camera0/camera_info", "sensor/camera0/compressed")]
    index = 0
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, channel, _, msg in reader.iter_decoded_messages(topics=topics):
            stamp = msg.header.timestamp
            if channel.topic.endswith("eef_pose"):
                p, q = msg.pose.position, msg.pose.orientation
                times.append(stamp)
                poses.append([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
            elif channel.topic.endswith("camera_info") and len(msg.K) == 9:
                sx, sy = 400 / msg.width, 325 / msg.height
                k = np.array([msg.K[0]*sx, msg.K[4]*sy, (msg.K[2]+.5)*sx-.5, (msg.K[5]+.5)*sy-.5])
                calibration = k, np.asarray(msg.D[:4])
            elif channel.topic.endswith("compressed"):
                try:
                    decoded = decoder.decode(av.Packet(bytes(msg.data)))
                except av.error.InvalidDataError:
                    continue
                for frame in decoded:
                    if index % 3 == 0:
                        frames.append((stamp, frame.reformat(width=400, height=325, format="gray").to_ndarray()))
                    index += 1
    if calibration is None or len(frames) < 10:
        raise ValueError(f"Insufficient calibrated frames in {path}")
    return np.asarray(times), np.asarray(poses), frames, calibration


def scene_tracks(frames):
    y, x = np.ogrid[:325, :400]
    # Exclude the fingers and the periphery of the fisheye.
    mask = ((y < 185) & (np.hypot(y-162, x-200) < 186)).astype(np.uint8)*255
    tracks = []
    for start in range(0, len(frames)-9, 15):
        previous = frames[start][1]
        points = cv2.goodFeaturesToTrack(previous, 140, .01, 6, mask=mask)
        if points is None:
            continue
        ids = np.arange(len(points))
        by_feature = {int(i): [[start, *p]] for i, p in zip(ids, points[:, 0])}
        for index in range(start+1, min(start+25, len(frames))):
            image = frames[index][1]
            forward, ok1, _ = cv2.calcOpticalFlowPyrLK(previous, image, points, None)
            backward, ok2, _ = cv2.calcOpticalFlowPyrLK(image, previous, forward, None)
            q = forward[:, 0]
            ok = ((np.linalg.norm((backward-points)[:, 0], axis=1) < .7) & (ok1[:, 0] == 1) &
                  (ok2[:, 0] == 1) & (q[:, 0] >= 1) & (q[:, 0] < 399) & (q[:, 1] >= 1) & (q[:, 1] < 185))
            ids, points, previous = ids[ok], forward[ok], image
            if len(ids) < 4:
                break
            for feature, p in zip(ids, points[:, 0]):
                by_feature[int(feature)].append([index, *p])
        for feature in by_feature.values():
            obs = np.asarray(feature)
            if len(obs) >= 8 and np.linalg.norm(np.ptp(obs[:, 1:], axis=0)) >= 8:
                tracks.append(obs[::2])
    return tracks


class SceneFit:
    def __init__(self, path, hand):
        times, poses, frames, self.calibration = read_scene(path, hand)
        self.times = (times-times[0])*1e-9
        self.frame_times = (np.asarray([f[0] for f in frames])-times[0])*1e-9
        self.positions = poses[:, :3]
        self.orientations = Slerp(self.times, Rotation.from_quat(poses[:, 3:]))
        self.base_camera = load_geometry()[1]["joint_ca2"]
        self.use_tracks(scene_tracks(frames))

    def use_tracks(self, tracks):
        if not tracks:
            raise ValueError("No moving background tracks with usable depth")
        self.tracks = tracks
        self.counts = np.array([len(tr) for tr in tracks])
        self.starts = np.r_[0, np.cumsum(self.counts[:-1])]
        self.track_id = np.repeat(np.arange(len(tracks)), self.counts)
        self.obs = np.vstack(tracks)
        self.frame_index = self.obs[:, 0].astype(int)

    def residuals(self, params, *, with_depth=False):
        shift, lag = params[:2], params[2]*1e-3
        k, d = self.calibration
        uv = (self.obs[:, 1:] - k[2:] - shift) / k[:2]
        radius = np.linalg.norm(uv, axis=1)
        theta = radius.copy()
        for _ in range(6):
            z = theta**2
            numerator = theta*(1+z*(d[0]+z*(d[1]+z*(d[2]+z*d[3]))))-radius
            derivative = 1+z*(3*d[0]+z*(5*d[1]+z*(7*d[2]+9*z*d[3])))
            theta -= numerator/derivative
        rays = np.column_stack([uv * (np.sin(theta)/np.maximum(radius, 1e-12))[:, None], np.cos(theta)])
        t = np.clip(self.frame_times+lag, self.times[0], self.times[-1])
        rotations = self.orientations(t).as_matrix() @ self.base_camera
        directions = np.einsum("nij,nj->ni", rotations[self.frame_index], rays)
        origins = np.column_stack([np.interp(t, self.times, c) for c in self.positions.T])[self.frame_index]
        ray_planes = np.eye(3)[None] - directions[:, :, None]*directions[:, None, :]
        lhs = np.add.reduceat(ray_planes, self.starts, axis=0)
        rhs = np.add.reduceat(np.einsum("nij,nj->ni", ray_planes, origins), self.starts, axis=0)
        landmarks = np.linalg.solve(lhs+1e-9*np.eye(3), rhs[:, :, None])[:, :, 0]
        diff = landmarks[self.track_id]-origins
        err = np.einsum("nij,nj->ni", ray_planes, diff)/np.maximum(np.linalg.norm(diff, axis=1), 1e-10)[:, None]*k[0]
        if with_depth:
            return err, np.sum(directions*diff, axis=1), np.linalg.eigvalsh(lhs)[:, 0]/self.counts
        return err.ravel()

    def select_tracks(self, params, threshold):
        err, depth, conditioning = self.residuals(params, with_depth=True)
        norms = np.linalg.norm(err, axis=1)
        p75 = np.array([np.quantile(norms[i:i+n], .75) for i, n in zip(self.starts, self.counts)])
        keep = ((p75 < threshold) & (conditioning > .00012) & (np.minimum.reduceat(depth, self.starts) > .05) &
                (np.maximum.reduceat(depth, self.starts) < 9))
        self.use_tracks([tr for tr, ok in zip(self.tracks, keep) if ok])

    def fit(self, start):
        return least_squares(self.residuals, start, bounds=([-15,-15,-80], [15,15,80]),
                             loss="soft_l1", f_scale=.45, x_scale="jac").x

    def median(self, params):
        return float(np.median(np.linalg.norm(self.residuals(params).reshape(-1,3), axis=1)))


def scene(path, hand, frozen=None):
    cv2.setNumThreads(1)
    fit = SceneFit(path, hand)
    start = np.array([0., 0., -35.])
    fit.select_tracks(start, 4.)
    estimate = fit.fit(start)
    fit.select_tracks(estimate, 1.5)
    estimate = fit.fit(estimate)
    fit.select_tracks(estimate, 1.)
    estimate = fit.fit(estimate)
    result = dict(track_count=len(fit.tracks), ray_count=len(fit.obs),
                  estimated_offset_px=estimate[:2].tolist(), estimated_lag_ms=float(estimate[2]),
                  nominal_scene_median_px=fit.median(np.r_[0, 0, estimate[2]]),
                  fitted_scene_median_px=fit.median(estimate))
    if frozen is not None:
        result["frozen_reference_scene_median_px"] = fit.median(np.r_[frozen, estimate[2]])
    return result


def candidate(task):
    row, hand, offset = task
    check = inspect((row, hand), projection_shift=offset)
    check["scene"] = scene(ROOT / CAD.parent / row["path"], hand, frozen=offset)
    return check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--hand", required=True, type=int, choices=(0, 1))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with MANIFEST.open() as handle:
        rows = [r for r in csv.DictReader(handle) if Path(r["v3_reference_path"]).name == args.reference]
    if not rows:
        raise ValueError("No matching calibration group")
    reference = rows[0]["v3_reference_path"]
    fit = scene(ROOT / CAD.parent / reference, args.hand)
    offset = fit["estimated_offset_px"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        checks = list(pool.map(candidate, [(r, args.hand, offset) for r in rows]))
    report = dict(reference=reference, right_wrist=args.hand == 1, reference_scene_fit=fit,
                  method="Background-only scene tracks, triangulated in recorded poses, with frozen offset from the explicit V3 reference. Only the effective image principal point is adjusted for this diagnostic.",
                  limitations="An effective 2D offset may absorb optical orientation or resizing errors. Reprojection does not establish a millimetre accuracy bound.",
                  recovered_checks=checks)
    args.output.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
