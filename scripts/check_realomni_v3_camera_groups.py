"""Check a held-out recording and its labelled V3 witness for each of the 14 smaller calibration groups.

The seven largest groups are already sampled by build_realomni_v3_tcp.py.
Run this script after generating its geometry report. Outputs per-wrist visible-pad reprojection
errors without refitting the camera centre on these recordings.
"""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from build_realomni_v3_tcp import BASIS, ROOT, edges_confirm, load_geometry, observations, scan, summarize, verify_edges
from umi2robot.configuration import atomic_json, read_json, sha256_file

MANIFEST = ROOT / "configs/manifests/realomni_v3_recovered.csv"


def read_groups(manifest):
    groups = defaultdict(list)
    with manifest.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[row["left_camera_sha256"], row["right_camera_sha256"]].append(row)
    return groups


def collect_sample(path):
    cv2.setNumThreads(1)
    geom = load_geometry()
    observations_by_hand, wrists = observations(scan(ROOT / "RealOmni UMI data" / path), geom)
    return path, observations_by_hand, wrists


def collect(manifest, workers):
    groups = read_groups(manifest)
    selected = sorted(groups, key=lambda pair: (-len(groups[pair]), pair))[7:]
    samples = []
    jobs = []
    for pair in selected:
        files = sorted(groups[pair], key=lambda r: (int(r["size_bytes"]), r["path"]))
        c = files[len(files)//2]
        sample = {"left_camera_sha256": pair[0], "right_camera_sha256": pair[1], "cohort_count": len(files)}
        for role, key in (("unversioned", "path"), ("explicit_V3", "v3_reference_path")):
            sample[role] = c[key]
            jobs.append(c[key])
        samples.append(sample)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        readings = {path: (obs, wrists) for path, obs, wrists in pool.map(collect_sample, jobs)}
    return samples, readings


def report(manifest, geometry_report, samples, readings, output):
    geom = load_geometry()
    cam = np.asarray(read_json(geometry_report)["fitted_center_m"])
    rotation = geom[1]["joint_ca2"]
    for sample in samples:
        for role in ("unversioned", "explicit_V3"):
            path = sample[role]
            obs, wrists = readings[path]
            count = 0
            for wrist in wrists:
                end = count + 2*wrist["visible_stable_pairs"]
                wrist.update(summarize(obs[count:end], cam, rotation))
                count = end
            assert count == len(obs)
            sample[role] = {"path": path, "wrists": wrists, "both_wrists": summarize(obs, cam, rotation)}
    atomic_json(output, {
        "purpose": "Held-out V3 CAD pad reprojection using the fit from labelled V3 wrist video",
        "geometry_report": str(geometry_report.relative_to(ROOT)), "geometry_report_sha256": sha256_file(geometry_report),
        "identity_manifest_sha256": sha256_file(manifest),
        "selection": "For each of the 14 groups not covered by the seven largest groups in the primary "
                     "geometry report, select the median file by byte length (path tie-break) and the "
                     "explicit V3 witness assigned by the identity manifest.",
        "image_resolution": [400,325], "fitted_center_m": cam.tolist(), "groups": samples,
        "limitations": "Only sampled, fairly stationary grasps with two detected blue pads contribute. "
                       "Pixel residuals measure consistency with the CAD projection and do not measure physical TCP error."
    })


def check_outlines(spec):
    path, cam = spec
    cv2.setNumThreads(1)
    rows = verify_edges(ROOT / "RealOmni UMI data" / path, load_geometry(), np.asarray(cam))
    return path, rows, edges_confirm(rows)


def add_outline_checks(output, workers):
    result = read_json(output)
    geom = ROOT / BASIS
    if result["geometry_report_sha256"] != sha256_file(geom):
        raise ValueError("Geometry evidence changed after computing the blue-pad observations")
    rows = [group[role] for group in result["groups"] for role in ("unversioned", "explicit_V3")]
    def weak(row):
        return (any(not wrist["visible_stable_pairs"] for wrist in row["wrists"]) or
                row["both_wrists"].get("median_error_at_400px", float("inf")) > 8)
    rows.sort(key=lambda row: not weak(row))
    by_path = {row["path"]: row for row in rows}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for path, wrists, confirmed in pool.map(check_outlines, [(path, result["fitted_center_m"]) for path in by_path]):
            by_path[path]["outlines"] = {"wrists": wrists, "both_wrists_confirm": confirmed}
            print(path.rsplit("/", 1)[-1], confirmed, [round(w.get("median_outline_mean_distance_px", 999),2) for w in wrists], flush=True)
    result["outline_controls"] = ("Independent of blue-pad detection, evaluate each projected outline and two "
                                  "horizontal shifts (-12/+12 px); edges_confirm is defined by the geometry estimator.")
    atomic_json(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--edges-only", action="store_true")
    args = parser.parse_args()
    output = ROOT / "evidence/sources/realomni_v3_recovered_camera_groups.json"
    if not args.edges_only:
        samples, readings = collect(MANIFEST, args.workers)
        report(MANIFEST, ROOT / BASIS, samples, readings, output)
    add_outline_checks(output, args.workers)


if __name__ == "__main__":
    main()
