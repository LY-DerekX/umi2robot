"""Offline, sequential SO-101 feasibility screening under one supplied start pose.

Each target is expressed relative to the first demonstrated TCP, then anchored
at the model FK of the supplied robot readings and initial opening. Residuals
describe a bounded local fit; a failed fit does not prove global impossibility.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..convert.prepare import tcp_transforms
from ..geometry.frames import make_T
from ..geometry.rotations import rot6d_to_rotmat
from .so101 import MOVABLE, SO101


@dataclass
class HandScreen:
    summary: dict
    q: np.ndarray                    # motor readings in the configured unit, NaN for untested rows
    width_m: np.ndarray              # requested, never clipped
    valid_width: np.ndarray
    ik_evaluated: np.ndarray
    target_T: np.ndarray
    achieved_T: np.ndarray
    position_error_m: np.ndarray
    orientation_error_rad: np.ndarray
    failed: np.ndarray


class _RevoluteModel:
    """URDF geometric Jacobian for repeated bounded fits at moving pad midpoints."""

    def __init__(self, robot):
        axes, origins = [], []
        mount = np.eye(4)
        for j in robot.chain.joints:
            mount = mount @ j.origin
            if j.type in MOVABLE:
                if j.type not in ('revolute', 'continuous'):
                    raise ValueError("SO-101 screening requires revolute arm joints")
                axes.append(j.axis)
                origins.append(mount)
                mount = np.eye(4)
        self.axes = np.asarray(axes)
        self.origins = origins
        self.tip_mount = mount
        self.low = np.array([j.lower for j in robot.chain.active])
        self.high = np.array([j.upper for j in robot.chain.active])

    def evaluate(self, q, tool):
        rotations = Rotation.from_rotvec(q[:, None] * self.axes).as_matrix()
        base = np.eye(4)
        origins, axes = [], []
        for origin, axis, motion in zip(self.origins, self.axes, rotations, strict=True):
            base = base @ origin
            origins.append(base[:3, 3].copy())
            axes.append(base[:3, :3] @ axis)
            base[:3, :3] = base[:3, :3] @ motion
        tcp = base @ self.tip_mount @ tool
        axes = np.asarray(axes)
        linear = np.cross(axes, tcp[:3, 3] - origins)
        return tcp, linear.T, axes.T


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _pose_fit(model, target, tool, seed, rot_weight, max_evals, tol_pos, tol_rot):
    # Derivative of log(R_measured R_target^T) under a spatial joint rotation
    # uses the inverse SO(3) left Jacobian. The position block is in metres.
    last_q = None
    def evaluate(q):
        nonlocal last_q, pose, residual, jac
        if last_q is None or not np.array_equal(last_q, q):
            pose, linear, angular = model.evaluate(q, tool)
            dp = pose[:3, 3] - target[:3, 3]
            rv = Rotation.from_matrix(pose[:3, :3] @ target[:3, :3].T).as_rotvec()
            angle = np.linalg.norm(rv)
            skew = _skew(rv)
            factor = 1/12 if angle < 1e-4 else (1 - 0.5*angle / np.tan(0.5*angle)) / angle**2
            jinv = np.eye(3) - 0.5*skew + factor*(skew @ skew)
            jac = np.vstack((linear, rot_weight * jinv @ angular))
            residual = np.r_[dp, rot_weight * rv]
            last_q = q.copy()
        return residual, jac
    pose = residual = jac = None
    err, _ = evaluate(seed)
    # An unchanged (or numerically identical) target should keep the seed.
    if np.linalg.norm(err[:3]) < 1e-10 and np.linalg.norm(err[3:]) < 1e-10:
        return seed.copy(), pose, False
    result = least_squares(lambda q: evaluate(q)[0], seed, jac=lambda q: evaluate(q)[1],
                           bounds=(model.low, model.high), max_nfev=max_evals,
                           ftol=1e-7, xtol=1e-7, gtol=1e-7)
    err, _ = evaluate(result.x)
    # Hitting the iteration cap matters only when the returned geometry also misses a bound.
    budget_exhausted = result.status == 0 and (
        np.linalg.norm(err[:3]) > tol_pos or np.linalg.norm(err[3:]) > rot_weight * tol_rot)
    return result.x, pose, bool(budget_exhausted)


def _optional_limit(value, n, name):
    if value is None:
        return None
    values = np.broadcast_to(np.asarray(value, dtype=float), (n,))
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(f"{name} must contain positive finite limits")
    return values


def _peak(values):
    finite = np.isfinite(values)
    return float(np.max(values[finite])) if finite.any() else None


def _first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def _input_pose(block):
    # Reject a malformed basis before the rot6d decoder orthonormalizes it.
    cols = block[..., 3:9].reshape((*block.shape[:-1], 2, 3))
    if np.max(np.abs(cols @ cols.swapaxes(-1, -2) - np.eye(2))) > 1e-4:
        raise ValueError("Input rotation columns are not orthonormal")
    return make_T(rot6d_to_rotmat(block[..., 3:9]), block[..., :3])


def screen_hand(robot: SO101, initial_state, targets, timestamps_s, *, start_q,
                initial_time_s, max_joint_step=None, max_joint_velocity=None,
                event_rate_min_mps=0.05) -> HandScreen:
    """Test every 10-D future action, including the first and final target.

    Timestamps are target times in seconds, preferably relative to episode start.
    Width-rate events are motion proxies. Joint step/velocity bounds, when given,
    are scalar or per-joint limits in robot reading units (per second for speed).
    Unreachable-width rows get no joint candidate. If the initial width is outside
    calibration, the entire sequence lacks a physically defined start TCP.
    """
    initial = np.asarray(initial_state, float)
    goals = np.asarray(targets, float)
    times = np.asarray(timestamps_s, float)
    if initial.shape != (10,) or goals.ndim != 2 or goals.shape[1] != 10 or len(goals) == 0:
        raise ValueError("Expected an initial 10-D observation and a nonempty (N,10) action array")
    if not np.all(np.isfinite(initial)) or not np.all(np.isfinite(goals)):
        raise ValueError("State and action values must be finite")
    if times.shape != (len(goals),):
        raise ValueError("Expected one target timestamp per action")
    dt = np.diff(np.r_[initial_time_s, times])
    if not np.all(np.isfinite(dt)) or np.any(dt <= 0):
        raise ValueError("All target times must strictly increase from the initial observation")
    if not np.isfinite(event_rate_min_mps) or event_rate_min_mps <= 0:
        raise ValueError("event_rate_min_mps must be positive")
    cfg = robot.ik_cfg
    tol_pos, tol_rot = float(cfg.get('tol_pos', 0.002)), float(cfg.get('tol_rot', 0.05))
    rot_weight, max_evals = float(cfg.get('rot_weight', 0.3)), int(cfg.get('max_iters', 200))
    if not np.all(np.isfinite([rot_weight, tol_pos, tol_rot])) or min(rot_weight, tol_pos, tol_rot) <= 0 or max_evals < 1:
        raise ValueError("The pose screen needs positive IK position/rotation tolerances, weight and evaluation budget")
    model = _RevoluteModel(robot)
    nq, n = len(model.axes), len(goals)
    start_q = np.asarray(start_q, float)
    if start_q.shape != (nq,) or not np.all(np.isfinite(start_q)):
        raise ValueError("start_q must be a finite joint reading per active joint")
    seed = robot._rad(start_q)
    if np.any(seed < model.low) or np.any(seed > model.high):
        raise ValueError("start_q lies outside the configured URDF joint bounds")
    step_limit = _optional_limit(max_joint_step, nq, 'max_joint_step')
    speed_limit = _optional_limit(max_joint_velocity, nq, 'max_joint_velocity')
    source_initial, source_targets = _input_pose(initial), _input_pose(goals)
    low, high = robot.gripper.width_closed_m, robot.gripper.width_open_m
    width = goals[:, 9].copy()
    valid_width = (width >= low) & (width <= high)
    start_valid = bool(low <= initial[9] <= high)
    evaluated = valid_width & start_valid
    target_T, achieved = np.full((n, 4, 4), np.nan), np.full((n, 4, 4), np.nan)
    q = np.full((n, nq), np.nan)
    exhausted = np.zeros(n, bool)
    if start_valid:
        anchor = robot.fk(start_q, width_m=initial[9]) @ np.linalg.inv(source_initial)
        target_T = anchor @ source_targets
    if evaluated.any():
        tools = tcp_transforms(robot.tcp_model, width[evaluated])
        for row, tool in zip(np.flatnonzero(evaluated), tools, strict=True):
            seed, achieved[row], exhausted[row] = _pose_fit(
                model, target_T[row], tool, seed, rot_weight, max_evals, tol_pos, tol_rot)
            q[row] = robot._readings(seed)
    pos = np.linalg.norm(achieved[:, :3, 3] - target_T[:, :3, 3], axis=1)
    ang = np.full(n, np.nan)
    if evaluated.any():
        error_rotation = achieved[evaluated, :3, :3] @ target_T[evaluated, :3, :3].transpose(0, 2, 1)
        ang[evaluated] = Rotation.from_matrix(error_rotation).magnitude()
    readings = np.vstack([start_q, q])
    step = np.abs(np.diff(readings, axis=0))
    speed = step / dt[:, None]
    adjacent = np.isfinite(step).all(axis=1)
    urdf_q = robot._rad(q)
    outside = ((urdf_q < model.low-1e-10) | (urdf_q > model.high+1e-10)).any(axis=1)
    at_bound = (np.isclose(urdf_q, model.low, atol=1e-6, rtol=0) |
                np.isclose(urdf_q, model.high, atol=1e-6, rtol=0)).any(axis=1)
    all_rows = np.ones(n, bool)
    failures = {'initial_width': (all_rows, all_rows & ~np.bool_(start_valid)),
                'target_width': (all_rows, ~valid_width),
                'position_residual': (evaluated, pos > tol_pos),
                'orientation_residual': (evaluated, ang > tol_rot),
                'joint_bounds': (evaluated, outside)}
    for name, values, limit in [('joint_step', step, step_limit), ('joint_velocity', speed, speed_limit)]:
        tested = adjacent & (limit is not None)
        over = (values > limit).any(axis=1) if limit is not None else np.zeros(n, bool)
        failures[name] = (tested, tested & over)
    checks = {name: {'evaluated_frames': int(np.sum(tested)), 'failures': int(np.sum(mask)),
                     'first_frame': _first(mask)} for name, (tested, mask) in failures.items()}
    failed = np.logical_or.reduce([mask for _, mask in failures.values()])
    rate = np.diff(np.r_[initial[9], width]) / dt
    closing, opening = rate <= -event_rate_min_mps, rate >= event_rate_min_mps
    events = {}
    for name, mask in [('closing', closing), ('opening', opening), ('steady', ~(closing | opening))]:
        events[name] = {'frames': int(mask.sum()), 'failed_frames': int((failed & mask).sum()),
                        'first_failed_frame': _first(failed & mask),
                        'max_position_error_m': _peak(pos[mask]), 'max_orientation_error_rad': _peak(ang[mask])}
    first = _first(failed)
    summary = dict(frames=n, initial_width_valid=start_valid, initial_width_m=float(initial[9]),
                   width_bounds_m=[float(low), float(high)], requested_width_range_m=[float(width.min()), float(width.max())],
                   start_q=start_q.tolist(), ik_evaluated_frames=int(evaluated.sum()),
                   ik_budget_exhausted_with_residual_frames=int(exhausted.sum()),
                   position_tolerance_m=tol_pos, orientation_tolerance_rad=tol_rot,
                   failed_frames=int(failed.sum()), first_failed_frame=first,
                   first_failed_time_s=None if first is None else float(times[first]),
                   first_failed_reasons=[] if first is None else [k for k, (_, m) in failures.items() if m[first]],
                   frames_at_joint_bound=int(at_bound.sum()), first_frame_at_joint_bound=_first(at_bound),
                   max_position_error_m=_peak(pos), max_orientation_error_rad=_peak(ang),
                   max_joint_step=_peak(step), max_joint_velocity=_peak(speed),
                   joint_step_limit=None if step_limit is None else step_limit.tolist(),
                   joint_velocity_limit=None if speed_limit is None else speed_limit.tolist(),
                   event_rate_min_mps=float(event_rate_min_mps), checks=checks, events=events)
    return HandScreen(summary, q, width, valid_width, evaluated, target_T, achieved, pos, ang, failed)
