"""Summarize extracted source facts and L0 blockers without decoding raw video again.

Usage: python scripts/summarize_realomni_readiness.py --run /path/to/run --out report.json
Run with the project's installed environment (or PYTHONPATH=src).
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from umi2robot.configuration import atomic_json, read_json, sha256_file
from umi2robot.qc.limits import opening_limits, range_facts
from umi2robot.schema.normalized import read_normalized


def summarize(run_dir):
    root = Path(run_dir).resolve()
    cfg = read_json(root / "config.json")
    limits = opening_limits(cfg["qc"].get("thresholds"))
    records, blockers, versions = [], Counter(), Counter()
    for result in read_json(root / "recordings.json"):
        rid = result["recording_id"]
        path = root / "normalized" / rid
        if not (path / "meta.json").is_file():
            records.append({"recording_id": rid, "status": result["status"], "error": result.get("error")})
            continue
        rec = read_normalized(str(path))
        qc = read_json(root / "qc" / "L0" / rid / "qc.json")
        checks = {c["id"]: c for c in qc["results"]}
        pending = sorted(set(qc["missing"] + qc["insufficient"] + qc["blocking"]))
        blockers.update(pending)
        versions[rec.meta["device_version"]] += 1
        hands = {}
        for h in rec.meta.get("hands", []):
            facts = (rec.meta.get("source_metadata", {}).get("hands") or {}).get(h, {})
            width = rec.streams.get(f"width.{h}")
            opening = None
            if width is not None:
                opening = {"unit": width.unit, **range_facts(width.value, width.valid, limits)}
                values = np.asarray(width.value)[width.valid]
                opening["exactly_constant"] = bool(len(values) >= 2 and np.ptp(values) == 0)
            hands[h] = {"opening": opening,
                        "camera_info_messages": (facts.get("camera_info") or {}).get("count", 0),
                        "camera": facts.get("camera"), "device_observation": facts.get("device_version")}
        records.append({"recording_id": rid, "relative_path": rec.meta.get("relative_path"),
                        "status": result["status"], "device_version": rec.meta["device_version"],
                        "tcp_model": {k: v for k, v in rec.tcp_model.items() if k != "table" and k != "hands"},
                        "normalized_meta_sha256": sha256_file(path / "meta.json"),
                        "l0_report_sha256": sha256_file(root / "qc" / "L0" / rid / "qc.json"),
                        "blockers": pending, "hands": hands,
                        "checks": {cid: {"status": c["status"], "summary": c["summary"]} for cid, c in checks.items()},
                        "opening_review": checks.get("l0_width_constant", {}).get("facts", {}).get("review")})
    hand_rows = [h for r in records for h in r.get("hands", {}).values()]
    all_openings = [h["opening"] for h in hand_rows if h.get("opening")]
    return {"schema_version": "realomni-readiness-1", "run_dir": str(root),
            "run_summary": read_json(root / "summary.json"),
            "purpose": cfg["qc"].get("purpose"),
            "empirical_alignment": cfg["convert"].get("empirical_alignment"),
            "method": "Current normalized streams, full-pass source metadata aggregates and L0 reports. No assumed units or new video decoding.",
            "summary": {"recordings": len(records), "status_counts": dict(Counter(r["status"] for r in records)),
                        "device_version_counts": dict(versions), "blocking_check_counts": dict(sorted(blockers.items())),
                        "hand_streams": len(hand_rows),
                        "camera_info_present_hand_streams": sum(h["camera_info_messages"] > 0 for h in hand_rows),
                        "opening_valid_samples": sum(w["valid_samples"] for w in all_openings),
                        "opening_beyond_tolerance_samples": sum(w["beyond_tolerance"] for w in all_openings),
                        "constant_opening_hand_streams": sum(w["exactly_constant"] for w in all_openings)},
            "limitations": ["Observed metadata is not physical calibration approval.",
                            "An approximate TCP release is scoped offline use, not verified physical TCP semantics; empirical offsets are relative stream alignment estimates.",
                            "A documented opening unit does not establish pose units or measurement accuracy.",
                            "sensor_fault labels identify unusable opening data, not a diagnosed hardware cause."],
            "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = summarize(args.run)
    atomic_json(args.out, report)
    import json
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
