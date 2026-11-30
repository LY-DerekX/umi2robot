"""标定一条 SO-101 的夹爪：由实测值算出 angle_closed_deg、angle_open_deg、pad_thickness_m。

读数指 LeRobot 的夹爪读数（0–100）。长度单位是毫米。每条臂单独做一次，把输出填进
configs/robots/bi_so101.yaml 对应那条臂的 gripper 下（单臂填 configs/robots/so101.yaml）。

最准的做法（每条臂 4 个数）：
  1. 慢慢合上夹爪，两片防滑垫刚好碰到时记下读数            --touch 2.0
  2. 夹住两个已知宽度的物体（夹在指垫靠指尖处），各记下读数   --object 12.5:20 --object 38.0:50
  3. 开到最大（读数 100），量两个指尖内侧棱之间的直线距离     --tip 100:131

    python scripts/calibrate_so101_gripper.py --touch 2.0 --object 12.5:20 --object 38.0:50 --tip 100:131

也可以用 LeRobot 的标定文件代替第 3 步：--lerobot-calibration ~/.cache/huggingface/lerobot/calibration/robots/<型号>/<id>.json
已经用卡尺量过防滑垫厚度时加 --pad-mm，可以少量一个数。测量比未知数多时会给出残差，用来发现量错的数。
"""
import argparse
import json

import yaml

from umi2robot.robot.jaw_calibration import fit_jaw_calibration, prediction_table, travel_from_lerobot_calibration


def pair(text):
    try:
        reading, mm = text.split(":")
        return float(reading), float(mm) / 1000.0
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected READING:MILLIMETRES, got {text!r}") from None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="configs/robots/so101.yaml", help="arm config holding gripper.geometry")
    ap.add_argument("--object", action="append", type=pair, default=[], metavar="READING:MM",
                    help="reading while gripping an object of this width near the fingertips")
    ap.add_argument("--tip", action="append", type=pair, default=[], metavar="READING:MM",
                    help="straight distance between the two inner fingertip edges at this reading")
    ap.add_argument("--touch", type=float, metavar="READING", help="reading at which the two pads just touch")
    ap.add_argument("--pad-mm", type=float, help="thickness of one pad if measured; fitted otherwise")
    ap.add_argument("--lerobot-calibration", help="LeRobot calibration JSON of this arm (gives the jaw travel)")
    ap.add_argument("--motor", default="gripper")
    ap.add_argument("--ticks-per-turn", type=int, default=4096)
    ap.add_argument("--travel-deg", type=float, help="jaw travel between the two reading ends, if known")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args()
    if args.lerobot_calibration and args.travel_deg is not None:
        ap.error("give either --lerobot-calibration or --travel-deg")
    g = yaml.safe_load(open(args.robot, encoding="utf-8"))["gripper"]
    travel = args.travel_deg
    if args.lerobot_calibration:
        travel = travel_from_lerobot_calibration(args.lerobot_calibration, args.motor, args.ticks_per_turn)
    try:
        fit = fit_jaw_calibration(g["geometry"], g.get("raw_closed", 0.0), g.get("raw_open", 100.0), objects=args.object,
                                  tips=args.tip, touch=args.touch, travel_deg=travel,
                                  pad_m=None if args.pad_mm is None else args.pad_mm / 1000.0)
    except ValueError as e:
        raise SystemExit(f"标定失败：{e}")
    gripper = fit.pop("gripper")
    fit["check_table"] = prediction_table(gripper)
    if travel is not None:
        fit["travel_deg"] = round(travel, 3)
    if args.json:
        print(json.dumps(fit, indent=1, ensure_ascii=False))
        return
    print("# 填进这条臂的 gripper 下")
    print(f"angle_closed_deg: {fit['angle_closed_deg']}")
    print(f"angle_open_deg: {fit['angle_open_deg']}")
    print(f"pad_thickness_m: {fit['pad_thickness_m']}")
    print(f"\n开口范围 {fit['width_closed_m'] * 1000:.1f}–{fit['width_open_m'] * 1000:.1f} mm；"
          f"拟合了 {len(fit['fitted'])} 个量，用了 {fit['measurements']} 条测量")
    print("各条测量的残差（模型 − 实测，mm）：")
    for r in fit["residuals_mm"]:
        print(f"  {r['model_minus_measured_mm']:+7.2f}  {r['measurement']}")
    if fit["redundant_measurements"] == 0:
        print("注意：测量数刚好等于未知数，残差必然为 0，看不出量错的数。建议再量一条。")
    elif fit["max_abs_mm"] > 1.0:
        print("注意：有残差超过 1 mm，先复查读数和尺寸，再用这组结果。")
    if fit["at_bound"]:
        print(f"注意：{', '.join(fit['at_bound'])} 落在允许范围的边界上，测量之间多半有矛盾。")
    if fit["saturates_above_reading"] is not None:
        print(f"注意：读数超过 {fit['saturates_above_reading']} 以后活动指尖已转过最远点，开口按最大值算。")
    print("\n抽查用（按这组标定算出的值，可以拿尺子对一下）：")
    print("  读数   转角°   开口mm   指尖间距mm")
    for row in fit["check_table"]:
        print(f"  {row['reading']:5.1f}  {row['angle_deg']:6.1f}  {row['opening_mm']:7.1f}  {row.get('tip_distance_mm', float('nan')):9.1f}")


if __name__ == "__main__":
    main()
