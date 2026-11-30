"""Rebuild the exact ordered-camera V3 cohort from the locally downloaded RealOmni MCAPs.

Run in the project's Python environment, from the repository root:
    python scripts/build_realomni_v3_recovered.py
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

from umi2robot.adapters.realomni_identity import scan_metadata
from umi2robot.configuration import atomic_json, sha256_file


def verify_candidate(item):
    path, pair = item
    if scan_metadata(path, complete=True) != ("unknown", pair):
        raise ValueError(f"Candidate identity or camera pair changes within the recording: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("RealOmni UMI data"))
    parser.add_argument("--manifest", type=Path, default=Path("configs/manifests/realomni_v3_recovered.csv"))
    parser.add_argument("--evidence", type=Path,
                        default=Path("evidence/sources/realomni_v3_recovered_identity.json"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    root = args.root.resolve()
    paths = sorted(p for p in root.rglob("*.mcap") if not p.name.startswith("._"))
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        metadata = dict(zip(paths, workers.map(scan_metadata, paths)))
        by_pair = defaultdict(list)
        labeled = defaultdict(set)
        for path, (label, pair) in metadata.items():
            if label not in ("conflict", "unknown"):
                for digest in pair:
                    if digest:
                        labeled[digest].add(label)
            if label == "V3" and all(pair):
                by_pair[pair].append(path)
        candidates = {
            path: pair for path, (label, pair) in metadata.items()
            if label == "unknown" and pair in by_pair and all(labeled[h] == {"V3"} for h in pair)
        }
        def witness(pair):
            for reference in by_pair[pair]:
                if scan_metadata(reference, complete=True) == ("V3", pair):
                    return reference, sha256_file(reference)
            raise ValueError(f"No stable explicit V3 recording for camera pair {pair}")

        pairs = sorted(set(candidates.values()))
        witnesses = dict(zip(pairs, workers.map(witness, pairs)))
        print("device_counts", Counter(label for label, _ in metadata.values()),
              "candidates", len(candidates), "distinct_pairs", len(pairs), flush=True)
        for p, pair in list(candidates.items())[:3]:
            print("example", p.relative_to(root), witnesses[pair][0].relative_to(root), flush=True)

        with ProcessPoolExecutor(max_workers=args.workers) as validators:
            for _ in validators.map(verify_candidate, candidates.items(), chunksize=2):
                pass
        fields = ["stage", "path", "size_bytes", "sha256", "v3_reference_path", "v3_reference_sha256",
                  "left_camera_sha256", "right_camera_sha256"]
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=args.manifest.parent,
                                prefix=f".{args.manifest.name}.", delete=False) as f:
            tmp = Path(f.name)
            writer = csv.writer(f)
            writer.writerow(fields)
            for path, digest in zip(candidates, workers.map(sha256_file, candidates)):
                pair = candidates[path]
                ref, ref_digest = witnesses[pair]
                writer.writerow((1, path.relative_to(root).as_posix(), path.stat().st_size, digest,
                                 ref.relative_to(root).as_posix(), ref_digest, *pair))
        tmp.chmod(0o644)
        tmp.replace(args.manifest)
        counts = Counter(candidates.values())
        manifest_sha = sha256_file(args.manifest)
        atomic_json(args.evidence, {
            "method": "v3_ordered_camera_pair",
            "selection": "Both source hands lack an explicit version. An explicitly V3 recording has the "
                         "same ordered left/right camera pair. Each camera signature occurs only in V3 "
                         "among the versioned recordings scanned.",
            "signature_fields": ["width", "height", "distortion_model", "K", "D", "T_b_c"],
            "coverage": "Candidates and chosen V3 references checked over all identity and camera_info "
                        "messages. All other recordings screened using the first message of each topic.",
            "limitations": "Identical wrist-camera calibration does not independently identify gripper hardware, "
                           "calibrate TCP geometry, certify synchronization or pass recording QC.",
            "generator": "scripts/build_realomni_v3_recovered.py",
            "manifest": str(args.manifest), "manifest_sha256": manifest_sha,
            "raw_recordings": len(paths),
            "explicit_and_unversioned_counts": dict(sorted(Counter(v for v, _ in metadata.values()).items())),
            "stable_recovered_candidates": len(candidates),
            "candidate_source_bytes": sum(path.stat().st_size for path in candidates),
            "distinct_ordered_pairs": len(witnesses),
            "groups": [{"left_camera_sha256": pair[0], "right_camera_sha256": pair[1],
                        "candidates": counts[pair], "reference_path": ref.relative_to(root).as_posix(),
                        "reference_sha256": digest} for pair, (ref, digest) in witnesses.items()],
        })
        print(args.manifest, manifest_sha, args.evidence, flush=True)


if __name__ == "__main__":
    main()
