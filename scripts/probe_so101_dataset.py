"""探查一份 SO-101 的 LeRobot 数据集：关节是角度还是归一化值、是否用给定的校准文件录制、按机器人配置算出的夹爪姿态和指尖高度。

    python scripts/probe_so101_dataset.py --data "SO101 data/DerekLX__lerobot_tableclean" \\
        --calibration configs/robots/calibration/determ_follower_arm.json --out evidence/sources/so101_tableclean_probe.json

判断单位的依据是读数的最小步长：LeRobot 的角度制是 (刻度 − 中点) × 360/4095，所有关节的步长都是 360/4095°；
归一化（−100..100）时步长是 200/该关节校准范围的刻度数，各关节不同。夹爪恒为 0–100，步长是 100/夹爪范围的刻度数，
可以用来核对数据是不是用这份校准文件录的。
"""
import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from umi2robot.robot.kinematic_check import tip_points
from umi2robot.robot.so101 import load_robot


def step_of(values):
    d = np.diff(np.unique(np.round(values, 4)))
    d = d[d > 1e-3]
    return float(np.median(d[d < np.percentile(d, 60)])) if len(d) else float("nan")


def roll_from_upright(R):
    """Roll of the TCP z axis about the approach axis from the most upward direction; None when the approach is vertical."""
    x, z = R[:, 0], R[:, 2]
    u = np.array([0.0, 0.0, 1.0]) - x * x[2]
    n = np.linalg.norm(u)
    return None if n < 0.2 else float(np.degrees(np.arctan2(np.cross(u / n, z) @ x, (u / n) @ z)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--robot", default="configs/robots/so101.yaml")
    ap.add_argument("--calibration", required=True, help="LeRobot calibration JSON the dataset is thought to be recorded with")
    ap.add_argument("--base-bottom-z-mm", type=float, default=-2.4, help="lowest point of the base in base_link (official base mesh)")
    ap.add_argument("--stride", type=int, default=10, help="use every n-th frame for the pose statistics")
    ap.add_argument("--base-on-table", action="store_true",
                    help="the base stood directly on the table: also report the smallest single-joint zero corrections that "
                         "keep the fingertip above it")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.data)
    info = json.loads((root / "meta/info.json").read_text())
    cal = json.loads(Path(args.calibration).read_text())
    robot = load_robot(args.robot)
    names = [n.removesuffix(".pos") for n in info["features"]["observation.state"]["names"]]
    arm = robot.chain.names
    if names[:len(arm)] != arm:
        raise SystemExit(f"State columns {names} do not start with the arm joints {arm}")
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "data/*/*.parquet")))])
    S = np.stack(df["observation.state"].values).astype(float)
    A = np.stack(df["action"].values).astype(float)
    units = {}
    for k, n in enumerate(names):
        ticks = cal[n]["range_max"] - cal[n]["range_min"]
        gripper = n == robot.cfg["gripper"].get("joint", "gripper")
        units[n] = {"state_step": round(step_of(S[:, k]), 4), "action_step": round(step_of(A[:, k]), 4),
                    "degree_step": round(360 / 4095, 4), "normalized_step_with_this_calibration": round((100 if gripper else 200) / ticks, 4),
                    "state_min_max": [round(float(S[:, k].min()), 2), round(float(S[:, k].max()), 2)],
                    "action_at_100_percent": round(float(np.mean(np.abs(A[:, k]) >= 99.999) * 100), 3)}
    close = lambda a, b: abs(a - b) < 0.002
    arm_degrees = all(close(units[n]["state_step"], 360 / 4095) for n in arm)
    arm_normalized = all(close(units[n]["state_step"], units[n]["normalized_step_with_this_calibration"]) for n in arm)
    g = units[names[len(arm)]]
    sub = S[::max(1, args.stride)]
    widths = robot.gripper.to_width(sub[:, len(arm)])
    rolls, pitches = [], []
    for q, w in zip(sub[:, :len(arm)], widths):
        R = robot.fk(q, width_m=float(w))[:3, :3]
        r = roll_from_upright(R)
        if r is not None:
            rolls.append(r)
            pitches.append(float(np.degrees(np.arcsin(np.clip(R[2, 0], -1, 1)))))
    tip = tip_points(robot, sub[:, :len(arm)], np.asarray(robot.cfg["gripper"]["geometry"]["fixed_tip_centre_tip_m"]))
    height = (tip[:, 2] * 1000) - args.base_bottom_z_mm
    pan = robot.chain.active[0].origin[:3, 3]
    reach = np.hypot(tip[:, 0] - pan[0], tip[:, 1] - pan[1]) * 1000
    envelope = []
    for lo in range(100, 420, 40):
        m = (reach >= lo) & (reach < lo + 40)
        if m.sum() >= 50:
            envelope.append({"distance_from_pan_axis_mm": [lo, lo + 40], "frames": int(m.sum()),
                             "lowest_fingertip_height_mm": round(float(np.percentile(height[m], 0.5)), 1)})
    pct = lambda v, ps: [round(float(x), 1) for x in np.percentile(v, ps)]
    corrections = None
    if args.base_on_table:
        # The fingertip cannot be under the table. For each pitch joint on its own, the smallest zero correction (on top of
        # the configured ones) that lifts the lowest 0.2% of fingertip heights to the table. Combinations of joints do it
        # too, so this shows the size of the error, not which joint carries it.
        coarse = sub[::4, :len(arm)]
        point = np.asarray(robot.cfg["gripper"]["geometry"]["fixed_tip_centre_tip_m"])
        low = lambda offsets: float(np.percentile(tip_points(robot, coarse, point, offsets)[:, 2] * 1000 - args.base_bottom_z_mm, 0.2))
        corrections = {"lowest_0.2_percent_height_mm_now": round(low({}), 1), "single_joint_deg": {}}
        for joint in ("shoulder_lift", "elbow_flex", "wrist_flex"):
            found = next((d for k in range(1, 26) for d in (-float(k), float(k)) if low({joint: d}) >= 0), None)
            corrections["single_joint_deg"][joint] = found
    record = {
        "record": "so101_dataset_probe", "dataset": {"root": str(args.data), "robot_type": info.get("robot_type"),
                                                     "codebase_version": info.get("codebase_version"), "fps": info.get("fps"),
                                                     "episodes": info.get("total_episodes"), "frames": info.get("total_frames"),
                                                     "info_sha256": hashlib.sha256((root / "meta/info.json").read_bytes()).hexdigest()},
        "calibration": {"file": args.calibration, "sha256": hashlib.sha256(Path(args.calibration).read_bytes()).hexdigest()},
        "units": {"per_column": units,
                  "arm_joints": "degrees" if arm_degrees else "normalized_-100_100" if arm_normalized else "undetermined",
                  "gripper_ticks_from_step": round(100 / g["state_step"], 1), "gripper_ticks_in_calibration": cal[names[len(arm)]]["range_max"] - cal[names[len(arm)]]["range_min"],
                  "recorded_with_this_calibration": bool(close(g["state_step"], g["normalized_step_with_this_calibration"])),
                  "note": "Arm joint columns at exactly +-100 in the action are the leader arm's range limit sent as a degree target; the follower stops at its own limit."},
        "pose_statistics": {"robot_config": args.robot, "joint_zero_offsets": robot.cfg.get("joint_zero_offsets") or {},
                            "wrist_roll_reading_p1_p50_p99": pct(S[:, arm.index("wrist_roll")], [1, 50, 99]) if "wrist_roll" in arm else None,
                            "roll_of_camera_side_from_upright_deg_p5_p50_p95": pct(rolls, [5, 50, 95]),
                            "approach_pitch_deg_p5_p50_p95": pct(pitches, [5, 50, 95]),
                            "opening_mm_min_max": [round(float(widths.min()) * 1000, 1), round(float(widths.max()) * 1000, 1)]},
        "fingertip_height": {"reference": f"base bottom at z = {args.base_bottom_z_mm} mm in base_link (the table if the base stands on it)",
                             "min_mm": round(float(height.min()), 1), "by_distance": envelope,
                             "base_on_table": bool(args.base_on_table), "zero_corrections_that_clear_the_table": corrections,
                             "note": "Negative heights mean the model puts the fingertip below the base's own bottom. With the base "
                                     "standing on the table that is impossible, so at least one pitch joint's zero is off; the "
                                     "recordings show the size of the error but not how it is split between the joints."},
    }
    Path(args.out).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("units", "pose_statistics", "fingertip_height")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
