"""Review each recording in a calibration group with ambiguous image evidence.

Use the independently derived V3 model; no parameter is fitted to these candidates.
The optical gap signal detects two slanted pads without using the encoder. Check
its separation against the reported width only on stable intervals. If common 2D
registration is ambiguous, retain the diagnostics for subsequent review.
"""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import build_realomni_v3_tcp as geometry
from estimate_v3_aperture_latency import pad_separation

ROOT = geometry.ROOT
MANIFEST = ROOT / "configs/manifests/realomni_v3_recovered.csv"


def check_width(hand, geom, center):
    ts, widths = map(np.asarray, zip(*hand["width"]))
    gaps = []
    for t, gap in hand["visual_widths"]:
        near = np.interp(t + np.array([-70, 0, 70])*1e6, ts, widths)
        if not np.isfinite(gap) or np.ptp(near) > .003 or not 0 <= near[1] <= .1033:
            continue
        centers = []
        for side in (0, 1):
            pts = geometry.pad_points(geom, near[1], side)
            poly = geometry.project(pts, center, geom[1]["joint_ca2"], hand["intr"])
            centers.append(geometry.polygon_center(poly)[0])
        gaps.append((near[1], gap - abs(centers[1]-centers[0])))
    if not gaps:
        return dict(count=0)
    ws, errors = np.array(gaps).T
    return dict(count=len(ws), width_range_m=[ws.min(), ws.max()], median_abs_error_px=np.median(abs(errors)),
                p90_abs_error_px=np.quantile(abs(errors), .9), errors_over_16px=int(np.sum(abs(errors)>16)))


def inspect(args, projection_shift=None):
    row, idx = args
    cv2.setNumThreads(1)
    geom = geometry.load_geometry()
    center = np.asarray(json.loads((ROOT/geometry.BASIS).read_text())["fitted_center_m"])
    raw = ROOT / geometry.CAD.parent / row["path"]
    with raw.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"Raw recording differs from recovery manifest: {row['path']}")
    hands = geometry.scan(raw, selected_hands=(idx,), keep_edges=True, read_visual_width=pad_separation)
    if projection_shift is not None:
        # A scene-only projection diagnostic. The TCP and pose labels stay tied to the V3 CAD model.
        k, d = hands[0]["intr"]
        k = k.copy()
        k[2:] += projection_shift
        hands[0]["intr"] = k, d
    observations, _ = geometry.observations(hands, geom)
    centroid = geometry.summarize(observations, center, geom[1]["joint_ca2"])
    edge = geometry.edge_distances(hands, geom, center)[0]
    gap = check_width(hands[0], geom, center)
    cent_ok = centroid["pad_observations"] >= 8 and centroid["median_error_at_400px"] <= 8
    edge_ok = (edge["visible_pad_outlines"] >= 4 and edge["median_outline_mean_distance_px"] < 4 and
               edge["median_outline_mean_distance_px"] < min(edge["control_minus12_px"], edge["control_plus12_px"]))
    # A failed independent encoder check needs inspection even when a subset of frames reprojects well.
    gap_bad = gap["count"] >= 8 and gap["median_abs_error_px"] > 16
    visual = "supported" if (cent_ok or edge_ok) and not gap_bad else "review"
    return dict(path=row["path"], sha256=row["sha256"], hand=idx, evidence=visual,
                silhouette_centroids=centroid, gray_outline=edge, independent_aperture=gap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="Explicit V3 witness basename including .mcap")
    parser.add_argument("--hand", type=int, choices=(0, 1), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    with MANIFEST.open() as handle:
        rows = [row for row in csv.DictReader(handle) if Path(row["v3_reference_path"]).name == args.reference]
    if not rows:
        raise ValueError("Reference missing from the paired-calibration recovery manifest")
    rows.sort(key=lambda r:r["path"])
    with ProcessPoolExecutor(args.workers) as pool:
        reviewed = list(pool.map(inspect, [(r,args.hand) for r in rows]))
    report = dict(reference=args.reference, geometry_sha256=hashlib.sha256((ROOT/geometry.BASIS).read_bytes()).hexdigest(),
                  pixel_units="400 by 325 processing image; optical gap extractor operates at the same width",
                  interpretation="Review is a request to inspect weak or conflicting evidence, not a hardware classification.",
                  recordings=reviewed)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(f"{len(rows)} reviewed, {sum(r['evidence']=='supported' for r in reviewed)} supported, "
          f"{sum(r['evidence']=='review' for r in reviewed)} need review", flush=True)


if __name__ == "__main__":
    main()
