"""每条 SO-101 的夹爪标定：由少量实测值算出 angle_closed_deg、angle_open_deg、pad_thickness_m。

夹指的几何（configs/robots/so101.yaml 的 gripper.geometry）来自官方 CAD，每条臂相同；每条臂不同的只有三个量：
读数两端对应的夹指转角（取决于这条臂做 LeRobot 标定时合到哪、开到哪）和防滑垫的厚度。可以用的测量：

- object：夹住一个已知宽度的物体（夹在指垫靠指尖处）时的读数。量的就是数据里“开口”的含义，指垫的实际厚度和
  压缩量都包含在内，最准。
- touch：两片指垫刚好碰到时的读数，相当于宽度为 0 的 object。
- tip：某个读数下，两个指尖内侧棱之间的直线距离。开得很大时没法夹物体，用它定张开的一端。
- travel：读数从 raw_closed 到 raw_open 夹指转过的角度，取自 LeRobot 的标定文件（range_max − range_min 个刻度）。
- pad：已知每片指垫的厚度时直接给定，不再拟合。

未知数有几个就至少要几条测量；多出来的测量用来看残差。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .so101 import JawGripperMap

MAX_PAD_M = 0.006


def travel_from_lerobot_calibration(path, motor: str = "gripper", ticks_per_turn: int = 4096) -> float:
    """LeRobot 标定文件里夹爪的行程（度）：读数 0 到 100 对应 range_min 到 range_max 个刻度。"""
    cal = json.loads(Path(path).read_text(encoding="utf-8"))
    if motor not in cal or any(k not in cal[motor] for k in ("range_min", "range_max")):
        raise ValueError(f"{path}: no range_min/range_max for motor {motor!r}")
    ticks = float(cal[motor]["range_max"]) - float(cal[motor]["range_min"])
    if not np.isfinite(ticks) or ticks <= 0 or ticks_per_turn <= 0:
        raise ValueError(f"{path}: the {motor} range must be positive")
    return ticks / ticks_per_turn * 360.0


def _pairs(values, what):
    out = [(float(r), float(v)) for r, v in (values or [])]
    if any(not np.isfinite(r) or not np.isfinite(v) or v < 0 for r, v in out):
        raise ValueError(f"{what} measurements must be finite (reading, metres >= 0) pairs")
    return out


def fit_jaw_calibration(geometry: dict, raw_closed: float = 0.0, raw_open: float = 100.0, *, objects=None, tips=None,
                        touch=None, pad_m: float | None = None, travel_deg: float | None = None) -> dict:
    """最小二乘求每条臂的三个量。objects/tips 是 (读数, 米) 的列表，touch 是读数，travel_deg 是度。"""
    from scipy.optimize import least_squares

    objects, tips = _pairs(objects, "object"), _pairs(tips, "tip")
    if touch is not None:
        objects.append((float(touch), 0.0))
    if pad_m is not None and not 0 <= pad_m <= MAX_PAD_M:
        raise ValueError(f"pad thickness must be within 0..{MAX_PAD_M} m")
    if travel_deg is not None and not 10 <= travel_deg <= 200:
        raise ValueError("travel must be within 10..200 degrees")
    if raw_closed == raw_open:
        raise ValueError("raw_closed and raw_open must differ")
    unknowns = ["angle_closed_deg"] + ([] if travel_deg is not None else ["angle_open_deg"]) + ([] if pad_m is not None else ["pad_thickness_m"])
    if len(objects) + len(tips) < len(unknowns):
        raise ValueError(f"{len(unknowns)} unknowns ({', '.join(unknowns)}) need at least as many measurements; "
                         f"got {len(objects) + len(tips)}. Add object/touch/tip measurements, a travel or the pad thickness")

    def unpack(x):
        closed = x[0]
        opened = closed + travel_deg if travel_deg is not None else x[1]
        pad = pad_m if pad_m is not None else x[-1] / 1000.0            # solved in millimetres for conditioning
        return closed, opened, pad

    def model(x):
        closed, opened, pad = unpack(x)
        g = JawGripperMap.__new__(JawGripperMap)                        # geometry only: no table, no range checks
        g.geometry, g.pad_thickness_m = geometry, pad
        angle = lambda r: np.deg2rad(closed + (r - raw_closed) / (raw_open - raw_closed) * (opened - closed))
        return g, angle

    def residuals(x):
        g, angle = model(x)
        out = [float(g.width_at_angle(angle(r))) - w for r, w in objects]
        out += [float(g.tip_distance_at_angle(angle(r))) - d for r, d in tips]
        return np.asarray(out) * 1000.0                                 # millimetres

    lower = [-30.0] + ([] if travel_deg is not None else [0.0]) + ([] if pad_m is not None else [0.0])
    upper = [30.0] + ([] if travel_deg is not None else [175.0]) + ([] if pad_m is not None else [MAX_PAD_M * 1000])
    best = None
    for closed0 in (-12.0, -8.0, -3.0, 5.0):
        for open0 in ((None,) if travel_deg is not None else (60.0, 90.0, 110.0, 135.0)):
            for pad0 in ((None,) if pad_m is not None else (0.2, 1.5, 3.0)):
                x0 = [closed0] + ([] if open0 is None else [open0]) + ([] if pad0 is None else [pad0])
                fit = least_squares(residuals, x0, bounds=(lower, upper), x_scale=[1.0] * len(x0))
                if best is None or fit.cost < best.cost:
                    best = fit
    closed, opened, pad = unpack(best.x)
    if opened - closed < 10:
        raise ValueError("The fitted travel is under 10 degrees; check the readings")
    res = residuals(best.x)
    gripper = JawGripperMap(raw_closed, raw_open, float(closed), float(opened), float(pad), dict(geometry))
    labels = [f"object {w * 1000:g} mm at reading {r:g}" if w else f"touch at reading {r:g}" for r, w in objects] \
        + [f"tip distance {d * 1000:g} mm at reading {r:g}" for r, d in tips]
    at_bound = [n for n, v, lo, hi in zip(unknowns, best.x, lower, upper) if min(v - lo, hi - v) < 1e-6]
    return {"angle_closed_deg": round(float(closed), 3), "angle_open_deg": round(float(opened), 3),
            "pad_thickness_m": round(float(pad), 5), "fitted": unknowns, "measurements": len(res),
            "redundant_measurements": len(res) - len(unknowns), "at_bound": at_bound,
            "residuals_mm": [{"measurement": n, "model_minus_measured_mm": round(float(v), 3)} for n, v in zip(labels, res)],
            "rms_mm": round(float(np.sqrt(np.mean(res ** 2))), 3), "max_abs_mm": round(float(np.abs(res).max()), 3),
            "width_closed_m": round(gripper.width_closed_m, 5), "width_open_m": round(gripper.width_open_m, 5),
            "saturates_above_reading": _saturation(gripper), "gripper": gripper}


def _saturation(gripper: JawGripperMap):
    """读数超过它以后开口不再增大（活动指尖已转过离固定面最远的位置）；没有则为 None。"""
    top = np.rad2deg(gripper._angles[-1])
    if top >= gripper.angle_open_deg - 1e-9:
        return None
    a = (top - gripper.angle_closed_deg) / (gripper.angle_open_deg - gripper.angle_closed_deg)
    return round(float(gripper.raw_closed + a * (gripper.raw_open - gripper.raw_closed)), 2)


def prediction_table(gripper: JawGripperMap, readings=(0, 10, 25, 50, 75, 100)) -> list[dict]:
    """标定后各读数下的转角、开口和指尖间距，拿尺子抽查用。"""
    rows = []
    for r in readings:
        raw = gripper.raw_closed + r / 100.0 * (gripper.raw_open - gripper.raw_closed)
        q = float(gripper.angle_at(raw))
        row = {"reading": round(float(raw), 3), "angle_deg": round(float(np.rad2deg(q)), 2),
               "opening_mm": round(float(gripper.to_width(raw)) * 1000, 2)}
        if gripper.geometry.get("fixed_tip_beyond_station_m") is not None:
            row["tip_distance_mm"] = round(float(gripper.tip_distance_at_angle(q)) * 1000, 2)
        rows.append(row)
    return rows
