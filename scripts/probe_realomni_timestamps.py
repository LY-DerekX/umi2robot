"""Read every selected image/pose/opening message without decoding video pixels.

Usage: python scripts/probe_realomni_timestamps.py --run RUN --out REPORT.json
Header/log agreement is an encoding observation, not a physical synchronization test.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from umi2robot.configuration import atomic_json, read_json
from umi2robot.io.mcap_stream import field, iter_messages, timestamp_ns


def probe(run_dir):
    root = Path(run_dir).resolve()
    suffixes = {"image": "sensor/camera0/compressed", "pose": "vio/eef_pose",
                "opening": "sensor/magnetic_encoder"}
    topics = {f"/robot{i}/{suffix}": f"{kind}.{hand}"
              for i, hand in enumerate(("left", "right")) for kind, suffix in suffixes.items()}
    records = []
    for selected in read_json(root / "recordings.json"):
        path = Path(selected["source_file"])
        arrays = {topic: {"header": [], "log": [], "missing_or_invalid": 0, "messages": 0,
                          "schemas": set()} for topic in topics}
        for msg in iter_messages(str(path), list(topics)):
            row = arrays[msg.topic]
            row["messages"] += 1
            row["schemas"].add(msg.schema_name)
            try:
                header = timestamp_ns(field(msg.msg, "header.timestamp"), "ns")
            except (TypeError, ValueError, ArithmeticError):
                row["missing_or_invalid"] += 1
                continue
            row["header"].append(header)
            row["log"].append(msg.log_time_ns)
        streams = {}
        for topic, row in arrays.items():
            h, log = np.asarray(row["header"], np.int64), np.asarray(row["log"], np.int64)
            delta = h - log
            dt = np.diff(h)
            streams[topics[topic]] = {"topic": topic, "messages": row["messages"],
                "valid_headers": len(h), "missing_or_invalid_headers": row["missing_or_invalid"],
                "schema_names": sorted(row["schemas"]),
                "first_header": int(h[0]) if len(h) else None,
                "last_header": int(h[-1]) if len(h) else None,
                "header_not_equal_log": int(np.count_nonzero(delta)),
                "header_minus_log_min_ns": int(delta.min()) if len(delta) else None,
                "header_minus_log_max_ns": int(delta.max()) if len(delta) else None,
                "backward_steps": int(np.count_nonzero(dt < 0)),
                "duplicate_steps": int(np.count_nonzero(dt == 0)),
                "interval_ms": dict(zip(("min", "median", "p95", "max"),
                    [float(x) for x in np.percentile(dt, [0, 50, 95, 100]) / 1e6])) if len(dt) else None}
        st = path.stat()
        records.append({"recording_id": selected["recording_id"], "source_file": str(path),
                        "size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "streams": streams})
    streams = [s for r in records for s in r["streams"].values()]
    return {"schema_version": "realomni-header-audit-1", "selection_run": str(root),
        "method": "Full storage-order pass over both hands' image, pose and opening messages. Dynamic protobuf decoding only; no video pixel decoding. Header integers are interpreted as ns and compared exactly with MCAP's ns log_time.",
        "limitations": ["Header/log equality cannot establish exposure time, hardware synchronization, clock epoch or acquisition drift.",
                        "This selected project stage is not equivalent to an upstream dataset release stage."],
        "summary": {"recordings": len(records), "streams": len(streams),
            **{k: sum(s[k] for s in streams) for k in ("messages", "valid_headers", "missing_or_invalid_headers",
                                                       "header_not_equal_log", "backward_steps", "duplicate_steps")}},
        "records": records}


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = probe(args.run)
    atomic_json(args.out, report)
    print(json.dumps(report["summary"], indent=2))
