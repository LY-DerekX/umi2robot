"""Cross-check the four bright linkage pivots when clothing confounds pad colour.

Calibrate per-marker apparent offsets on a separate explicitly labelled V3 wrist.
Use stable encoder intervals in the candidate videos. This only verifies image
geometry; it does not fit or update the published three-dimensional TCP.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from scipy.spatial.transform import Rotation

from build_realomni_v3_tcp import BASIS, CAD, ROOT, angle, load_geometry, project


def pivot_points(geom, width):
    pos, rot, _, _ = geom
    pivots = []
    for side, (a, b, child) in enumerate((("joint_1", "joint_5", "joint_3"),
                                           ("joint_2", "joint_6", "joint_4"))):
        q = angle(width)*(-1 if side == 0 else 1)
        moving = pos[a] + rot[a] @ Rotation.from_euler("z", q).apply(pos[child])
        pivots.extend((moving, moving+pos[b]-pos[a]))
    return np.array(pivots)


def locate_pins(gray, expected):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    detections = []
    for marker, (u, v) in enumerate(expected):
        x0, y0 = max(0, int(u)-22), max(0, int(v)-22)
        window = contrast[y0:int(v)+23, x0:int(u)+23].astype(float)
        if not window.size:
            continue
        _, _, stats, centers = cv2.connectedComponentsWithStats((window > 25).astype(np.uint8))
        candidates = []
        for (x, y, w, h, area), center in zip(stats[1:], centers[1:]):
            if not (6 <= area <= 75 and 3 <= w <= 14 and 2 <= h <= 10 and area >= .45*w*h):
                continue
            point = [x0, y0] + center
            distance = np.linalg.norm(point - [u, v])
            if distance <= 18:
                brightness = np.mean(window[y:y+h, x:x+w])
                candidates.append((distance-min(4, brightness/32), point))
        if candidates:
            detections.append((marker, min(candidates, key=lambda candidate:candidate[0])[1]))
    return detections


def scan_pins(raw_path):
    cv2.setNumThreads(1)
    geom = load_geometry()
    cam = np.array(json.loads((ROOT/BASIS).read_text())["fitted_center_m"])
    path = ROOT / CAD.parent / raw_path
    times, widths, frames = [], [], []
    decoder = av.CodecContext.create("h264", "r")
    n = 0
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        topics = [f"/robot0/sensor/{t}" for t in ("camera0/camera_info", "camera0/compressed", "magnetic_encoder")]
        for _, channel, _, msg in reader.iter_decoded_messages(topics=topics):
            if channel.topic.endswith("magnetic_encoder"):
                times.append(int(msg.header.timestamp))
                widths.append(msg.value)
            elif channel.topic.endswith("camera_info") and len(msg.K) == 9:
                sx, sy = 400/msg.width, 325/msg.height
                intr = (np.array([msg.K[0]*sx, msg.K[4]*sy, (msg.K[2]+.5)*sx-.5, (msg.K[5]+.5)*sy-.5]),
                        np.array(msg.D[:4]))
            elif channel.topic.endswith("compressed"):
                try:
                    decoded = decoder.decode(av.Packet(bytes(msg.data)))
                except av.error.InvalidDataError:
                    continue
                for frame in decoded:
                    if n % 7 == 0:
                        gray = frame.reformat(width=400, height=325, format="gray").to_ndarray()
                        frames.append((int(msg.header.timestamp), gray))
                    n += 1
    rows = []
    for stamp, frame in frames:
        near = np.interp(stamp + np.array([-65,0,65])*1e6, times, widths)
        if np.ptp(near) > .003 or not 0 <= near[1] <= .104:
            continue
        uv = project(pivot_points(geom, near[1]), cam, geom[1]["joint_ca2"], intr)
        for marker, measured in locate_pins(frame, uv):
            rows.append((marker, near[1], *(measured - uv[marker])))
    return np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    review = json.loads(args.review.read_text())
    paths = [review["pin_reference"]] + [r["path"] for r in review["recording_checks"]
                                          if r["review_outcome"] == "geometry_supported_by_linkage_markers"]
    with ProcessPoolExecutor(args.workers) as pool:
        reference, *checks = list(pool.map(scan_pins, paths))
    offsets = np.array([np.median(reference[reference[:,0] == j, 2:], axis=0) for j in range(4)])
    results = []
    for path, row in zip(paths[1:], checks):
        markers = []
        for index in range(4):
            delta = row[row[:,0] == index, 2:] - offsets[index]
            if len(delta) >= 8:
                markers.append(dict(marker=index, n=len(delta), median_dxdy=np.median(delta, axis=0).tolist(),
                                    median_distance=float(np.median(np.linalg.norm(delta, axis=1)))))
        results.append(dict(path=path, markers=markers))
    args.output.write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
