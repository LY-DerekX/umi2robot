"""Select every RealOmni recording that identifies itself as V4 and scope the V4 candidate to them.

Read-only on raw data. Writes three project files:
  * a manifest (stage,path,size_bytes,sha256): stage 1 = one pilot recording per task
    directory plus the audited d984ac recording, stage 2 = the rest;
  * a device-scoped copy of the recording-scoped V4 TCP candidate (same table, no
    recording/source binding, explicit scope assumptions);
  * an evidence file recording the selection counts and the image-latency check
    (lines produced by scripts/estimate_image_latency.py).

Selection reads the first robot_info/system_info message of each hand: a hand counts as
V4 when it carries at least one explicit V4 identifier and no other version. Extraction
re-checks identity over the whole recording, so a later conflict still stops that file.

Usage (ego2robot env, project root):
  python scripts/build_realomni_v4_family.py --latency-results LATENCY.jsonl
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import re
import statistics
from datetime import date
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = "configs/tcp/realomni_v4_d984ac_candidate.json"
BASIS = "evidence/sources/realomni_v4_empirical_corrections.json"
AUDITED = "d984ac0759394828bb8ab835a5d1a4d5.mcap"
TOPICS = ["/robot0/system_info", "/robot1/system_info", "/robot0/sim/robot_info", "/robot1/sim/robot_info"]
# d984ac estimates (convert/realomni_v4_approx.yaml); the device value is the mean of the two hands.
D984AC_OFFSETS = {"image": (-37_237_106, -36_480_373), "width": (12_762_894, 8_519_627)}


def _version(identifier: str):
    match = re.fullmatch(r"(?:das[_-])?gripper[_-]v([1-9][0-9]*)", identifier or "", re.IGNORECASE)
    return f"V{match.group(1)}" if match else None


def _identify(path: str) -> dict:
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory
    found = {}
    with open(path, "rb") as fh:
        reader = make_reader(fh, decoder_factories=[DecoderFactory()])
        for _, channel, _, msg in reader.iter_decoded_messages(topics=TOPICS):
            robot = channel.topic.split("/")[1]
            key = (robot, "module" if channel.topic.endswith("system_info") else "name")
            found.setdefault(key, msg.header.module_name if key[1] == "module" else msg.robot_name)
            if len(found) == 4:
                break
    versions = {robot: {_version(found.get((robot, k), "")) for k in ("module", "name")} - {None}
                for robot in ("robot0", "robot1")}
    if all(v == {"V4"} for v in versions.values()):
        device = "V4"
    elif all(len(v) == 1 for v in versions.values()) and len(set().union(*versions.values())) == 1:
        device = next(iter(versions["robot0"]))
    else:
        device = "unknown"
    return {"device": device, "identifiers": {f"{r}.{k}": v for (r, k), v in sorted(found.items())}}


def _describe(path: str) -> dict:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return {**_identify(path), "size_bytes": os.path.getsize(path), "sha256": digest.hexdigest()}


def _scan(path: str) -> dict:
    return _identify(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="RealOmni UMI data")
    parser.add_argument("--manifest", default="configs/manifests/realomni_v4_family.csv")
    parser.add_argument("--model", default="configs/tcp/realomni_v4_device_candidate.json")
    parser.add_argument("--evidence", default="evidence/sources/realomni_v4_family_scope.json")
    parser.add_argument("--latency-results", required=True, help="JSON lines from scripts/estimate_image_latency.py")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    data_root = (ROOT / args.data_root).resolve()
    files = sorted(str(p) for p in data_root.rglob("*.mcap"))
    with Pool(args.workers) as pool:
        scanned = dict(zip(files, pool.map(_scan, files, chunksize=8)))
    counts = collections.Counter(v["device"] for v in scanned.values())
    v4 = [f for f, v in scanned.items() if v["device"] == "V4"]
    with Pool(args.workers) as pool:
        described = dict(zip(v4, pool.map(_describe, v4, chunksize=4)))

    def rel(f):
        return Path(f).relative_to(data_root).as_posix()

    def task(f):
        return "/".join(rel(f).split("/")[:-2])

    pilot, seen = set(), set()
    for f in sorted(v4):
        if task(f) not in seen or f.endswith(AUDITED):
            pilot.add(f)
            seen.add(task(f))
    rows = sorted(({"stage": 1 if f in pilot else 2, "path": rel(f), "size_bytes": d["size_bytes"],
                    "sha256": d["sha256"]} for f, d in described.items()), key=lambda r: (r["stage"], r["path"]))
    manifest = ROOT / args.manifest
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["stage", "path", "size_bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)

    candidate_path = ROOT / CANDIDATE
    model = json.loads(candidate_path.read_text())
    for key in ("recording_id", "source_sha256"):
        model.pop(key)
    model["version"] = "realomni-v4-camera-origin-candidate-2-device-1"
    model["scope"] = "device_version V4: every recording whose hands identify as V4 in robot_info/system_info"
    model["scope_basis"] = args.evidence
    model["derived_from"] = {"file": CANDIDATE, "sha256": _sha256(candidate_path),
                             "version": "realomni-v4-camera-origin-candidate-2"}
    model["scope_assumptions"] = [
        "All V4 units share the public V4 CAD geometry, official-viewer opening map and recorded-pose origin convention.",
        "The projection-centre offset was estimated on one recording (both hands agreed within about 1.5 mm); "
        "unit-to-unit assembly differences are not measured.",
    ]
    model["uncertainty"]["remaining_sources"] = sorted(set(model["uncertainty"]["remaining_sources"])
                                                       | {"unit-to-unit variation across V4 devices"})
    (ROOT / args.model).write_text(json.dumps(model, indent=1, ensure_ascii=False) + "\n")

    latency = [json.loads(line) for line in open(args.latency_results) if line.strip()]
    deltas = [h["delta_ms"] for rec in latency for h in rec["hands"].values()]
    control = next((rec for rec in latency if rec["path"].endswith(AUDITED)), None)
    device_offsets = {kind: int(round(sum(v) / 2)) for kind, v in D984AC_OFFSETS.items()}
    evidence = {
        "checked_date": date.today().isoformat(),
        "purpose": "Extend the d984ac V4 approximate TCP candidate and relative stream alignment to every "
                   "recording that identifies as V4; approximate offline use only",
        "selection": {
            "rule": "both hands carry an explicit V4 identifier (system_info.header.module_name or "
                    "robot_info.robot_name) and no other version; first message of each topic",
            "counts_by_device": dict(sorted(counts.items())),
            "manifest": args.manifest, "manifest_sha256": _sha256(manifest), "recordings": len(rows),
            "pilot_stage_1": sum(r["stage"] == 1 for r in rows),
        },
        "tcp_model": {"file": args.model, "derived_from": model["derived_from"],
                      "scope_assumptions": model["scope_assumptions"]},
        "alignment": {
            "device_offsets_ns": {"image": device_offsets["image"], "width": device_offsets["width"]},
            "derivation": "mean of the two hands' d984ac estimates: image -37237106/-36480373 ns, "
                          "width +12762894/+8519627 ns (pose timeline unchanged)",
            "family_check": {
                "method": "scripts/estimate_image_latency.py: angular-speed cross-correlation, KLT on the "
                          "gripper camera vs recorded pose; magnitudes only",
                "recordings": len(latency), "hand_estimates": len(deltas),
                "delta_ms_median": round(statistics.median(deltas), 2),
                "delta_ms_range": [round(min(deltas), 2), round(max(deltas), 2)],
                "control_d984ac_delta_ms": ({h: round(v["delta_ms"], 2) for h, v in control["hands"].items()}
                                            if control else None),
                "interpretation": "Image latency is systematic across V4 recordings (median about -34 ms "
                                  "with this method, which reads about 4 ms smaller than the d984ac bundle "
                                  "fit); per-recording residuals after the device offset are mostly within "
                                  "+-5 ms, a few up to about 10 ms.",
                "results": latency,
            },
            "limitations": [
                "Encoder offset is not re-estimated on other recordings; it carries the d984ac value.",
                "Relative alignment estimates, not exposure timestamps or hardware clock calibration.",
            ],
        },
        "basis_files": {p: _sha256(ROOT / p) for p in (CANDIDATE, BASIS)},
    }
    (ROOT / args.evidence).write_text(json.dumps(evidence, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"counts_by_device": evidence["selection"]["counts_by_device"], "v4": len(rows),
                      "pilot": evidence["selection"]["pilot_stage_1"], "device_offsets_ns": device_offsets,
                      "latency_median_ms": evidence["alignment"]["family_check"]["delta_ms_median"]}))


if __name__ == "__main__":
    main()
