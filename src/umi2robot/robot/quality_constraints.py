"""Offline aperture and sampled-geometry checks for a specified SO-101 setup."""

from __future__ import annotations

import numpy as np

from .bimanual import arm_points, polyline_distance
from .kinematic_check import tip_points


def _widths(values):
    widths = np.asarray(values, dtype=float)
    if widths.ndim != 1 or not len(widths) or not np.isfinite(widths).all():
        raise ValueError("Expected a nonempty vector of finite requested openings in metres")
    return widths


def _violations(mask):
    indices = np.flatnonzero(mask)
    return {"violation_frames": len(indices),
            "first_violation_frame": int(indices[0]) if len(indices) else None}


def width_check(robot, widths_m):
    """Compare the source requests directly to calibrated/modelled pad opening limits."""
    widths = _widths(widths_m)
    low, high = float(robot.gripper.width_closed_m), float(robot.gripper.width_open_m)
    below = np.maximum(low - widths, 0)
    above = np.maximum(widths - high, 0)
    violation = (below > 0) | (above > 0)
    return {"status": "fail" if violation.any() else "pass", **_violations(violation),
            "frames_checked": len(widths), "calibrated_range_m": [low, high],
            "requested_range_m": [float(widths.min()), float(widths.max())],
            "max_below_m": float(below.max()), "max_above_m": float(above.max())}


def _pending(reason, n, status="pending"):
    return {"status": status, "reason": reason, "frames_checked": 0, "frames_unchecked": n,
            "first_violation_frame": None, "violation_frames": 0}


def _distance_check(distance, threshold):
    checked = np.isfinite(distance)
    violation = checked & (distance < threshold)
    result = {"status": "fail" if violation.any() else "pass" if checked.all() else "pending",
              "frames_checked": int(checked.sum()), "frames_unchecked": int((~checked).sum()),
              **_violations(violation), "clearance_m": threshold,
              "min_distance_m": float(distance[checked].min()) if checked.any() else None,
              "min_distance_frame": int(np.nanargmin(distance)) if checked.any() else None}
    if not checked.all():
        result["incomplete_reason"] = "one_or_more_frames_lack_a_feasible_configuration"
    return result


def _table_check(arm, q, widths, valid, plane):
    tip = arm.cfg.get("gripper", {}).get("geometry", {}).get("fixed_tip_centre_tip_m")
    scope = {"geometry": "gripper_points_at_sampled_frames",
             "points_in_scope": ["tcp", "fixed_fingertip_centre"] if tip is not None else ["tcp"]}
    if plane is None:
        return {**scope, **_pending("missing_measured_table_plane_in_arm_base", len(widths))}
    normal = np.asarray(plane.get("normal"), dtype=float)
    if normal.shape != (3,) or not np.isfinite(normal).all() or not np.isclose(np.linalg.norm(normal), 1, atol=1e-6, rtol=0):
        raise ValueError("Table normal must be a unit 3-vector pointing from the table toward free space")
    offset, margin = plane.get("offset_m"), plane.get("clearance_m", 0.0)
    if offset is None or not np.isfinite(offset) or not np.isfinite(margin) or margin < 0:
        raise ValueError("Table plane requires a finite offset_m and nonnegative clearance_m")
    distance = np.full(len(widths), np.nan)
    ids = np.flatnonzero(valid)
    if ids.size:
        tcp_xyz, _ = arm.joints_to_tcp(q[ids], widths[ids])
        height = tcp_xyz @ normal - offset
        if tip is not None:
            fixed_height = tip_points(arm, q[ids], tip) @ normal - offset
            height = np.minimum(height, fixed_height)
        if not np.isfinite(height).all():
            raise ValueError("Non-finite table clearance at a valid configuration")
        distance[ids] = height
    return {**_distance_check(distance, float(margin)), **scope, "normal_in_base": normal.tolist(),
            "plane_offset_m": float(offset)}


def environment_checks(arms, joint_paths, widths_m, *, valid=None, table_planes=None,
                       base_calibration=None, clearance_m=None):
    """Check each sampled configuration in metres, using joint readings in each arm's configured units.

    Table planes are indexed by hand and satisfy n.p = offset_m in that hand's base frame.
    Each optional clearance_m is a signed-height margin, default zero (plane penetration).
    base_calibration is the result of bimanual.load_base_calibration for this setup.
    The inter-arm margin includes the link radii; distances are between FK polylines.
    Missing geometry or incomplete IK coverage stays pending unless a violation is observed.
    """
    if len(arms) not in (1, 2) or set(arms) != set(joint_paths) or set(arms) != set(widths_m):
        raise ValueError("Expected matching streams for one or two arms")
    if valid is not None and set(valid) != set(arms):
        raise ValueError("Expected a per-frame feasibility mask for each arm")
    if table_planes is not None and set(table_planes) - set(arms):
        raise ValueError("Table plane names do not match the arms being checked")
    q, widths, masks, table = {}, {}, {}, {}
    n = None
    for hand, arm in arms.items():
        w = widths[hand] = _widths(widths_m[hand])
        if n is not None and len(w) != n:
            raise ValueError("All arms must use the same frame grid")
        n = len(w)
        path = q[hand] = np.asarray(joint_paths[hand], dtype=float)
        if path.shape != (n, len(arm.chain.names)):
            raise ValueError(f"{hand}: expected one joint vector per frame in model joint order")
        mask = np.asarray(valid[hand]) if valid is not None else np.ones(n, dtype=bool)
        if mask.shape != (n,) or mask.dtype != np.bool_:
            raise ValueError(f"{hand}: invalid feasibility mask")
        masks[hand] = (mask & np.isfinite(path).all(axis=1)
                       & (w >= arm.gripper.width_closed_m) & (w <= arm.gripper.width_open_m))
        table[hand] = _table_check(arm, path, w, masks[hand], (table_planes or {}).get(hand))

    if len(arms) == 1:
        inter = _pending("single_arm_trajectory", n, "not_applicable")
    elif base_calibration is None:
        inter = _pending("missing_session_base_calibration", n)
    elif clearance_m is None:
        inter = _pending("missing_inter_arm_clearance", n)
    else:
        if not np.isfinite(clearance_m) or clearance_m <= 0:
            raise ValueError("Inter-arm clearance_m must be positive and include link radii")
        transforms = base_calibration["transforms"]
        if set(arms) - set(transforms):
            raise ValueError("Session base calibration must cover both arms")
        distance = np.full(n, np.nan)
        for i in np.flatnonzero(np.logical_and.reduce(list(masks.values()))):
            polylines = []
            for hand, arm in arms.items():
                points = arm_points(arm, q[hand][i], widths[hand][i])
                transform = transforms[hand]
                polylines.append(points @ transform[:3, :3].T + transform[:3, 3])
            distance[i] = polyline_distance(*polylines)
        inter = {**_distance_check(distance, float(clearance_m)),
                 "base_calibration_sha256": base_calibration.get("sha256")}
    inter["geometry"] = "base_joint_origins_and_tcp_polylines_at_sampled_frames"
    return {"table": table, "inter_arm": inter}
