"""Bind per-episode task review, data release, trainability and robot QC to the delivered copy.

Usage: python scripts/tasks/flip_cup_upright/assemble_task_quality.py <task run> [--out FILE]
The visual task reviews are read from evidence/reviews/flip_cup_upright/. Writes
lerobot_v3_bimanual_qc.json next to the delivered dataset unless --out is given.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from umi2robot.configuration import atomic_json, read_json
from umi2robot.pipeline.release import read_manifest

reviews = Path(__file__).resolve().parents[3] / "evidence/reviews/flip_cup_upright"
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("run", type=Path, help="Task run directory with release_run and coverage_summary.json")
parser.add_argument("--out", type=Path, help="Output JSON (default: <delivery dir>/lerobot_v3_bimanual_qc.json)")
args = parser.parse_args()
run = args.run.resolve()
release = run / "release_run"
coverage = read_json(run / "coverage_summary.json")
delivery = read_json(release / "delivery_readback.json")
destination = Path(delivery["dataset_root"]).parent
manifest = {r.segment_id: r for r in read_manifest(str(release / "release/manifest.parquet")) if r.included}
version = coverage["merged_version"]
assert coverage["episodes"] == delivery["episodes"] == len(manifest)
assert delivery["dataset_digest"] == read_json(release / "summary.json")["merged_digest"]
ticket = read_json(release / "release" / f"train_episodes_{version}.json")["episodes"]
smoke = read_json(release / "smoke.json")
assert smoke["train_episodes"] == ticket and smoke["steps"] == smoke["optimizer_updates"] == 2000
assert smoke["checkpoint_restored"] and smoke["provenance"]["dataset_digest"] == delivery["dataset_digest"]
scores = {r["episode_index"]: r for r in read_json(release / "action_readback.json")["episodes"]}
robot = {r["episode_index"]: r for r in map(json.loads,(Path(coverage["robot_qc"]["output"]) / "episodes.jsonl").read_text().splitlines())}
visual = {}
def add(sid, label, note, file):
    assert sid not in visual and sid in manifest and note and label in ("complete","partial","uncertain"), sid
    visual[sid] = dict(verdict=label, observation=note, evidence_file=os.path.relpath(file,destination))
split_file = reviews / "task_completion_review.json"
split = read_json(split_file)
labels = {"visible_complete":"complete","visible_partial":"partial","uncertain_full_attempt":"uncertain"}
for r in split["recordings"]:
    for s in r["segments"]:
        add(s["segment_id"], labels[s["visual_verdict"]], s["visual_observations_zh"], split_file)
for group in "abc":
    file = reviews / f"task_review_{group}.json"
    for s in read_json(file)["segments"]:
        add(s["segment_id"], s["verdict"], s["observation"], file)
assert set(visual) == set(manifest)
rows = []
for sid, r in sorted(manifest.items(), key=lambda item: item[1].merged_episode):
    i = r.merged_episode
    assert robot[i]["segment_id"] == sid and scores[i]["frames"] == robot[i]["frames"]
    rows.append(dict(episode_index=i, segment_id=sid, recording_id=r.recording_id, scene=r.scene,
                     device_version=r.device_version, frames=scores[i]["frames"], l0=r.l0_verdict,
                     l1=r.l1_verdict, l2=r.l2_verdict, model_screen=robot[i]["model_screen"],
                     **visual[sid]))
assert [r["episode_index"] for r in rows] == ticket
result = dict(task="flip_cup_upright", dataset_directory=Path(delivery["dataset_root"]).name,
              format=delivery["codebase_version"], dataset_digest=delivery["dataset_digest"],
              merged_version=version, dataset_bytes=coverage["dataset_bytes"], fps=coverage["fps"],
              frames=coverage["frames"], duration_seconds=coverage["duration_seconds"],
              selection=coverage["candidate_outcomes"], released_recordings=coverage["released_recordings"],
              released_episodes=len(rows), episode_counts_by_scene=coverage["released_episodes_by_scene"],
              visually_reviewed_episodes=len(rows), visual_review_counts=dict(Counter(r["verdict"] for r in rows)),
              complete_episode_indices=[r["episode_index"] for r in rows if r["verdict"]=="complete"],
              complete_definition_zh="双腕画面可辨同一次尝试从目标杯侧倒、经夹爪操作，到松开撤离后杯子保持直立。遮挡或过程不清楚时记为 uncertain。",
              release_qc=dict(l2=coverage["l2"], frames_read_back=coverage["frames"],
                              checked_adjacent_action_pairs=sum(r["adjacent_pairs"] for r in scores.values()),
                              max_next_state_label_difference=max(max(r["xyz_max_abs_difference_m"],r["rot6d_max_abs_difference"],
                                                                    r["opening_max_abs_difference_m"]) for r in scores.values())),
              train_smoke=dict(policy=smoke["config"]["policy"],training_mode=smoke["mode"],optimizer_steps=smoke["optimizer_updates"],
                               episodes=len(smoke["train_episodes"]),checkpoint_restored=smoke["checkpoint_restored"],
                               loss_decreased=smoke["loss_decreased"],held_out_episodes=len(smoke["val_episodes"])),
              so101_offline_model_screen=coverage["robot_qc"]["model_screen"], hardware_replays_evaluated=0,
              evidence_limits_zh="训练使用近似夹持中心 TCP 和相对时延。任务完整性筛查依据双腕成品画面；SO-101 运动学筛查使用项目假设的起始姿态。",
              reports={k:os.path.relpath(p,destination) for k,p in {
                "candidate_outcomes":run/"candidate_outcomes.jsonl", "release_manifest":release/"release/manifest.parquet",
                "l2":release/"qc/L2"/version/"qc.json", "action_readback":release/"action_readback.json",
                "final_readback":release/"final_readback.json", "delivery_readback":release/"delivery_readback.json",
                "training":release/"smoke.json","robot_qc":Path(coverage["robot_qc"]["output"])/"summary.json"}.items()},
              episodes=rows)
out = (args.out or destination / "lerobot_v3_bimanual_qc.json").resolve()
out.parent.mkdir(parents=True, exist_ok=True)
atomic_json(out,result)
print(out, result["visual_review_counts"], result["train_smoke"])
