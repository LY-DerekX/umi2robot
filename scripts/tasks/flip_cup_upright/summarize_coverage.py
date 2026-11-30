"""Tie the candidate list to individual gate decisions and final SDK episode indices.

Usage: python scripts/tasks/flip_cup_upright/summarize_coverage.py <task run> [--out-dir DIR]
Writes candidate_outcomes.jsonl and coverage_summary.json into the task run unless --out-dir is given.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from umi2robot.configuration import atomic_json, read_json
from umi2robot.pipeline.release import read_manifest

task = Path(__file__).resolve().parents[3] / "configs/tasks/flip_cup_upright"
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("run", type=Path, help="Task run directory with the branch runs and release_run")
parser.add_argument("--out-dir", type=Path, help="Where to write the ledger and summary (default: the task run)")
args = parser.parse_args()
run = args.run.resolve()
out_dir = (args.out_dir or run).resolve()
out_dir.mkdir(parents=True, exist_ok=True)
final = run / "release_run"
merged = read_json(final / "summary.json")
root = Path(merged["merged_root"])
assert merged["status"] == "released"
info = read_json(root / "meta/info.json")
review = [json.loads(line) for line in (task / "candidates.jsonl").read_text().splitlines()]
assert len(review) == len({r["source_sha256"] for r in review}) == 501
gates = {}
for branch in ("v4", "v3_recovered", "v3_explicit", "unverified"):
    for path in (run / branch / "normalized").glob("*/meta.json"):
        raw = read_json(path)
        rec = raw["meta"]
        rid, sha = raw["recording_id"], rec["sha256"]
        qcfile = run / branch / "qc/L0" / rid / "qc.json"
        q = read_json(qcfile)
        assert sha not in gates, (sha, branch)
        gates[sha] = dict(branch=branch, recording_id=rid, l0=q["verdict"], l0_decision=q["decision"],
                          missing_evidence=q["insufficient"], blocking=q["blocking"], l0_report=str(qcfile.relative_to(run)))
outcomes = {o["recording_id"]: o for o in read_json(final / "release/outcomes.json")["recordings"]}
episodes = defaultdict(list)
by_scene = Counter()
sources_by_scene = defaultdict(set)
sessions = set()
for row in read_manifest(str(final / "release/manifest.parquet")):
    if row.included:
        assert row.task.split("/")[-1] == "flip_cup_upright"
        episodes[row.recording_id].append(row.merged_episode)
        by_scene[row.scene] += 1
        sources_by_scene[row.scene].add(row.recording_id)
        sessions.add(row.session_key)
ledger = []
for r in review:
    sha = r["source_sha256"]
    item = {k:r[k] for k in ["source_path","source_sha256","scene","assessment"]}
    item.update(original_task_copy=r["file"], gripper_range_mm=r["gripper_range_mm"])
    if sha in gates:
        gate = gates[sha]
        rid = gate["recording_id"]
        o = outcomes.get(rid, {})
        indices = sorted(episodes.get(rid, []))
        item.update(**gate, episodes=indices, status="released" if indices else o.get("status",gate["l0_decision"]),
                    conversion_reason=o.get("reason"))
        if gate["branch"] != "unverified":
            assert o, (sha, rid)
        else:
            assert not o and not indices and gate["l0_decision"] in ("hold","reject"), (sha, gate)
    else:
        assert r["assessment"] in ("explicit_stable_v3_existing_recovered_pair","explicit_stable_v3_other_pair")
        reason = ("image_to_pose_residual_over_half_a_frame_at_family_offset"
                  if r["assessment"] == "explicit_stable_v3_existing_recovered_pair"
                  else "right_wrist_calibration_missing")
        item.update(status="hold", branch="v3_evidence_review", reason=reason, episodes=[])
    ledger.append(item)
assert len(gates) + sum(x["branch"] == "v3_evidence_review" for x in ledger) == len(ledger)
assert sorted(i for x in ledger for i in x["episodes"]) == list(range(info["total_episodes"]))
(out_dir / "candidate_outcomes.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in ledger))
grouped = defaultdict(Counter)
for x in ledger:
    grouped[x["branch"]][x["status"]] += 1
summary = dict(task="flip_cup_upright", merged_version=merged["merged_version"], dataset_root=str(root),
               inputs=len(ledger), candidate_outcomes=dict(Counter(x["status"] for x in ledger)),
               candidate_outcomes_by_branch={k:dict(v) for k,v in grouped.items()},
               released_recordings=len(episodes), released_recordings_by_scene={k:len(v) for k,v in sources_by_scene.items()},
               released_episodes_by_scene=dict(by_scene), source_sessions=len(sessions),
               episodes=info["total_episodes"], frames=info["total_frames"], fps=info["fps"],
               duration_seconds=info["total_frames"]/info["fps"],
               dataset_bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
               format=info["codebase_version"], l2=merged["l2"], robot_qc=merged["robot_qc"],
               ledger="candidate_outcomes.jsonl")
atomic_json(out_dir / "coverage_summary.json", summary)
print(json.dumps(summary,ensure_ascii=False,indent=2))
