"""SO-101 真机核对：夹爪标定、关节零位（指尖碰标记点）。读数通过 LeRobot 读取，只读不发指令，过程中力矩是断开的。

    # 1) 生成一张带 9 个标记点的 A4 纸，按实际大小（100%）打印，用尺子量一下纸上的 100 mm 标尺
    python scripts/so101_hardware_check.py sheet --out so101_touch_sheet.pdf --marks-out so101_touch_marks.csv

    # 2) 实时看读数：关节角、夹爪读数对应的开口和指尖间距、指尖位置。用卡尺量指尖间距，和屏幕上的数比
    python scripts/so101_hardware_check.py watch --port /dev/ttyACM0

    # 3) 把纸平放在底座前方的同一个台面上，按提示用固定夹指的指尖依次碰每个点
    python scripts/so101_hardware_check.py touch --port /dev/ttyACM0 --marks so101_touch_marks.csv --out touch_samples.csv

    # 4) 以后可以对保存的读数重新算
    python scripts/so101_hardware_check.py check touch_samples.csv

在项目目录下运行。端口用 `lerobot-find-port` 查。校准文件默认取 configs/robots/calibration/<id>.json，必须是机械臂上
正在用的那一份。连真机需要舵机驱动包：pip install 'feetech-servo-sdk>=1.0.0,<2.0.0' 'pyserial>=3.5,<4.0' deepdiff
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from umi2robot.robot.kinematic_check import PITCH_JOINTS, check_touch_points, describe_reading
from umi2robot.robot.so101 import load_robot

MARK_COLUMNS = ("name", "x_mm", "y_mm", "z_mm")
# 只装驱动包本身：pip install 'lerobot[feetech]' 可能把固定版本的 LeRobot 换掉。
DRIVER_INSTALL = "pip install 'feetech-servo-sdk>=1.0.0,<2.0.0' 'pyserial>=3.5,<4.0' deepdiff"
A4_MM, DPI = (297.0, 210.0), 300
SHEET_MARKS = [(f"P{3 * r + c + 1}", x, y) for r, y in enumerate((70.0, 0.0, -70.0)) for c, x in enumerate((-110.0, 0.0, 110.0))]


def write_sheet(out, marks_out):
    """A4 横向，9 个十字标记（坐标原点在纸中心，x 向右，y 向远离自己的一边），底部一条 100 mm 标尺。"""
    from PIL import Image, ImageDraw, ImageFont
    px = lambda mm: int(round(mm / 25.4 * DPI))
    W, H = px(A4_MM[0]), px(A4_MM[1])
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    font, small = ImageFont.load_default(size=px(5)), ImageFont.load_default(size=px(3.5))
    at = lambda x, y: (W / 2 + px(x), H / 2 - px(y))
    for name, x, y in SHEET_MARKS:
        cx, cy = at(x, y)
        d.line([cx - px(8), cy, cx + px(8), cy], fill=0, width=3)
        d.line([cx, cy - px(8), cx, cy + px(8)], fill=0, width=3)
        d.ellipse([cx - px(2), cy - px(2), cx + px(2), cy + px(2)], outline=0, width=3)
        d.text((cx + px(4), cy - px(11)), f"{name} ({x:g}, {y:g})", fill=0, font=font)
    x0, y0 = at(-50, -95)
    d.line([x0, y0, x0 + px(100), y0], fill=0, width=4)
    for k in range(11):
        d.line([x0 + px(10 * k), y0 - px(3 if k % 5 else 5), x0 + px(10 * k), y0], fill=0, width=3)
    d.text((x0 + px(104), y0 - px(4)), "100 mm  (print at 100%, check with a ruler)", fill=0, font=small)
    d.text((px(8), px(6)), "SO-101 touch check. Lay flat on the surface the arm's base stands on, in front of the arm.", fill=0, font=small)
    d.text((px(8), px(11)), "Touch the centre of each mark with the tip of the fixed jaw. Coordinates in mm from the sheet centre.", fill=0, font=small)
    im.save(out, resolution=DPI)
    with open(marks_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(MARK_COLUMNS)
        w.writerows([name, x, y, 0.0] for name, x, y in SHEET_MARKS)
    print(f"已写出 {out}（A4 横向）和 {marks_out}。按 100% 打印后量一下标尺，应为 100 mm。")


def read_marks(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(c not in rows[0] for c in MARK_COLUMNS):
        raise SystemExit(f"{path}: 需要列 {', '.join(MARK_COLUMNS)}")
    return [(r["name"], float(r["x_mm"]), float(r["y_mm"]), float(r["z_mm"])) for r in rows]


def connect(port, arm_id, calibration_dir):
    """连上从臂，只为读数：不改标定，不使能力矩。"""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    try:
        arm = SO101Follower(SO101FollowerConfig(port=port, id=arm_id, calibration_dir=Path(calibration_dir)))
    except ImportError as e:
        raise SystemExit(f"这个环境里没有装舵机驱动包（{e.name or 'feetech-servo-sdk'}）。先运行：\n  {DRIVER_INSTALL}") from e
    if not arm.calibration:
        raise SystemExit(f"没有找到校准文件 {arm.calibration_fpath}")
    input("接下来会断开力矩，机械臂会垂下来。请先用手扶住，然后按回车。")
    arm.bus.connect()
    if not arm.is_calibrated:
        print("注意：电机里保存的标定和这份校准文件不一致，读数的含义可能和文件不符。先确认用的是哪一份标定。")
    arm.bus.disable_torque()
    return arm


class Reader:
    def __init__(self, arm, joint_names, gripper="gripper", repeats=5, pause_s=0.03):
        self.arm, self.names, self.gripper, self.repeats, self.pause_s = arm, list(joint_names), gripper, repeats, pause_s

    def __call__(self):
        """(关节读数, 夹爪读数)：连续读几次取平均。"""
        rows = []
        for _ in range(self.repeats):
            v = self.arm.bus.sync_read("Present_Position")
            rows.append([float(v[n]) for n in self.names] + [float(v[self.gripper])])
            time.sleep(self.pause_s)
        mean = np.mean(rows, axis=0)
        return mean[:-1], float(mean[-1])

    def close(self):
        self.arm.bus.disconnect(True)


def touch_point(robot):
    point = robot.cfg["gripper"].get("geometry", {}).get("fixed_tip_centre_tip_m")
    if point is None:
        raise SystemExit("机器人配置的 gripper.geometry 里没有 fixed_tip_centre_tip_m")
    return np.asarray(point, float)


def watch(robot, reader, interval_s=0.2, out=sys.stdout, iterations=None):
    """连续显示读数，Ctrl-C 结束。"""
    point = touch_point(robot)
    print("关节角（度）｜夹爪读数 → 夹指转角、开口、指尖间距（mm）｜固定指尖在基座系的位置 x 前 y 左 z 上（mm）", file=out)
    k = 0
    try:
        while iterations is None or k < iterations:
            q, g = reader()
            info = describe_reading(robot, q, g, point)
            joints = " ".join(f"{v:7.1f}" for v in q)
            tip = " ".join(f"{v:7.1f}" for v in info["fingertip_mm"])
            print(f"\r{joints} | {g:5.1f} → {info.get('jaw_angle_deg', float('nan')):6.1f}° 开口 {info['opening_mm']:6.1f} "
                  f"指尖间距 {info.get('tip_distance_mm', float('nan')):6.1f} | {tip}   ", end="", file=out, flush=True)
            k += 1
            time.sleep(interval_s)
    except KeyboardInterrupt:
        pass
    print(file=out)


def capture(robot, reader, marks, out_csv, repeat=1, ask=input):
    """逐点提示、记录读数，写成 CSV。返回 (名称, 关节读数, 标记点坐标)。"""
    names = robot.chain.names
    rows = []
    for round_index in range(repeat):
        if round_index:
            print(f"\n第 {round_index + 1} 遍：同样的点再碰一次，这次换一个手腕俯仰角（夹爪更竖直或更平）。")
        for name, x, y, z in marks:
            answer = ask(f"指尖放到 {name}（x={x:g}, y={y:g}, 高 {z:g} mm）上，扶稳后按回车；输入 s 跳过：")
            if answer.strip().lower() == "s":
                continue
            q, g = reader()
            rows.append([name, x, y, z, *np.round(q, 3).tolist(), round(g, 2)])
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([*MARK_COLUMNS, *names, "gripper"])
        w.writerows(rows)
    print(f"已保存 {len(rows)} 组读数到 {out_csv}")
    return rows


def load_samples(path, joint_names):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    need = [*MARK_COLUMNS, *joint_names]
    if not rows or any(c not in rows[0] for c in need):
        raise SystemExit(f"{path}: 需要列 {', '.join(need)}")
    labels = [r["name"] for r in rows]
    marks = np.array([[float(r["x_mm"]), float(r["y_mm"]), float(r["z_mm"])] for r in rows]) / 1000.0
    joints = np.array([[float(r[n]) for n in joint_names] for r in rows])
    return labels, joints, marks


def report(robot, labels, joints, marks, fit_offsets=True, as_json=False):
    point = touch_point(robot)
    fit = PITCH_JOINTS if fit_offsets and len(labels) >= 6 else ()
    try:
        result = check_touch_points(robot, joints, marks, point, fit_joints=fit)
    except ValueError as e:
        raise SystemExit(f"无法核对：{e}")
    result["labels"] = labels
    if as_json:
        print(json.dumps(result, indent=1, ensure_ascii=False))
        return result
    p = result["placement"]
    print(f"\n共 {result['samples']} 个点。纸相对底座：转角 {p['yaw_deg']:.1f}°")
    print("按现在的配置（关节零位不加修正）算出的指尖位置与标记点的偏差：")
    print("  点        水平mm   高度mm   合计mm")
    for name, row in zip(labels, result["points"]):
        print(f"  {name:8s} {row['horizontal_mm']:7.1f} {row['height_mm']:+8.1f} {row['error_mm']:8.1f}")
    print(f"  均方根 {result['rms_mm']:.1f} mm，最大 {result['max_mm']:.1f} mm")
    print("  参考：这类舵机机械臂 3–5 mm 以内属于正常；超过 10 mm 说明关节零位、校准文件或摆放有问题。")
    extra = result.get("with_offsets")
    if extra:
        print("\n如果给三个俯仰关节的读数各加一个零位修正（度，括号里是估计的不确定度）：")
        for n, v in extra["offsets_deg"].items():
            s = extra["offsets_sigma_deg"][n]
            print(f"  {n:14s} {v:+6.2f}  (±{s:.2f})" if s is not None else f"  {n:14s} {v:+6.2f}  (定不准)")
        print(f"  修正后均方根 {extra['rms_mm']:.1f} mm，最大 {extra['max_mm']:.1f} mm")
        if not extra["well_determined"]:
            print("  注意：这组点定不出这三个修正量。点的远近、方向和手腕俯仰要更分散。")
        elif result["rms_mm"] <= 5.0:
            print("  偏差本来就在正常范围内：按官方约定的关节零位可以用，上面的修正量仅供参考。")
        elif extra["rms_mm"] <= 0.6 * result["rms_mm"] and max(abs(v) for v in extra["offsets_deg"].values()) >= 1.0:
            print("  加修正后明显变好：这条臂的关节零位和官方约定有偏差。把这组结果发给我，再决定是重新校准还是在配置里加修正。")
        else:
            print("  加修正也没有明显变好：偏差多半不是关节零位造成的。检查纸是否放平、指尖是否碰准、校准文件是否对应这条臂。")
    elif fit_offsets:
        print("\n点数不到 6 个，没有估计关节零位修正。")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sheet = sub.add_parser("sheet", help="生成标记纸和标记点坐标")
    sheet.add_argument("--out", default="so101_touch_sheet.pdf")
    sheet.add_argument("--marks-out", default="so101_touch_marks.csv")
    for name in ("watch", "touch"):
        c = sub.add_parser(name)
        c.add_argument("--port", required=True)
        c.add_argument("--id", default="determ_follower_arm", help="LeRobot 里这条臂的 id，也是校准文件名")
        c.add_argument("--calibration-dir", default="configs/robots/calibration")
        c.add_argument("--robot", default="configs/robots/so101.yaml")
        if name == "touch":
            c.add_argument("--marks", required=True)
            c.add_argument("--out", required=True)
            c.add_argument("--repeat", type=int, default=2, help="每个点碰几遍（第 2 遍换手腕俯仰角），默认 2")
    check = sub.add_parser("check", help="对保存的读数重新核对")
    check.add_argument("samples")
    check.add_argument("--robot", default="configs/robots/so101.yaml")
    check.add_argument("--no-offsets", action="store_true", help="不估计关节零位修正")
    check.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "sheet":
        write_sheet(args.out, args.marks_out)
        return
    robot = load_robot(args.robot)
    if not robot.deg:
        raise SystemExit("这个脚本按 LeRobot 的角度制读数工作，机器人配置的 joint_units 要是 degrees")
    if args.cmd == "check":
        labels, joints, marks = load_samples(args.samples, robot.chain.names)
        report(robot, labels, joints, marks, fit_offsets=not args.no_offsets, as_json=args.json)
        return
    reader = Reader(connect(args.port, args.id, args.calibration_dir), robot.chain.names, robot.cfg["gripper"].get("joint", "gripper"))
    try:
        if args.cmd == "watch":
            watch(robot, reader)
        else:
            capture(robot, reader, read_marks(args.marks), args.out, repeat=args.repeat)
            labels, joints, marks = load_samples(args.out, robot.chain.names)
            report(robot, labels, joints, marks)
    finally:
        reader.close()


if __name__ == "__main__":
    main()
