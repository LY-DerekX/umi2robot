"""Auditable TCP-to-joint planning. Hardware I/O requires explicit execution.

Bounds are task/device configuration, not universal robot safety thresholds.
A successful numerical plan is not a certificate of collision-free hardware.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
import time
import numpy as np

from ..geometry.frames import make_T
from ..geometry.rotations import rot6d_to_rotmat


@dataclass
class ExecutionPlan:
    accepted: bool
    reasons: list[str]
    q_command: list[float] = field(default_factory=list)
    gripper_raw: float | None = None
    pos_err_m: float | None = None
    rot_err_rad: float | None = None
    velocities: list[float] = field(default_factory=list)
    dt_s: float = 0.0
    joint_names: list[str] = field(default_factory=list)
    gripper_joint: str = 'gripper'
    created_monotonic_s: float = field(default_factory=time.monotonic)
    max_age_s: float = 0.0
    checks: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def plan_action(robot, current_q, current_width_m, target_state10, dt_s, *, previous_velocity=None,
                limits=None, collision_checker=None) -> ExecutionPlan:
    """Plan an already unnormalized, absolute TCP target; never send commands.

    Joint velocities/accelerations use robot.cfg joint_units per second.
    target_state10 uses metres + first-two-column rot6d + opening in metres.
    Required execution limits must be calibrated/frozen by the caller.
    """
    cfg = limits if limits is not None else robot.cfg.get('execution', {})
    needed = ('min_dt_s', 'max_dt_s', 'max_joint_velocity', 'max_position_error_m',
              'max_orientation_error_rad', 'max_gripper_speed_mps')
    reasons = [f'missing_limit:{k}' for k in needed if k not in cfg]
    plan = ExecutionPlan(False, reasons, dt_s=float(dt_s) if np.isfinite(dt_s) else 0., joint_names=robot.chain.names,
                         gripper_joint=robot.cfg['gripper'].get('joint','gripper'))
    plan.checks['robot_model_fingerprint'] = robot.model_fingerprint
    q, target = np.asarray(current_q,float), np.asarray(target_state10,float)
    if q.shape != (len(robot.chain.active),) or not np.all(np.isfinite(q)):
        plan.reasons.append('invalid_current_joint_state')
    if target.shape != (10,) or not np.all(np.isfinite(target)):
        plan.reasons.append('invalid_target')
    if not np.isfinite(current_width_m) or not np.isfinite(dt_s) or dt_s <= 0:
        plan.reasons.append('invalid_time_or_opening')
    if plan.reasons:
        return plan
    try:
        scalars = [float(cfg[k]) for k in needed if k != 'max_joint_velocity']
        velocity_limit = np.broadcast_to(np.asarray(cfg['max_joint_velocity'],float), q.shape)
        if not np.all(np.isfinite(scalars)) or min(scalars) < 0 or not np.all(np.isfinite(velocity_limit)) or np.any(velocity_limit <= 0):
            raise ValueError('Nonfinite/negative bounds')
        if cfg['min_dt_s'] > cfg['max_dt_s'] or cfg['max_dt_s'] <= 0:
            raise ValueError('Reversed time bounds')
    except (TypeError, ValueError) as e:
        plan.reasons.append(f'invalid_execution_limits:{e}')
        return plan
    plan.max_age_s = float(cfg.get('max_plan_age_s', cfg['max_dt_s']))
    if not np.isfinite(plan.max_age_s) or plan.max_age_s <= 0:
        plan.reasons.append('invalid_plan_age_limit')
    if not cfg['min_dt_s'] <= dt_s <= cfg['max_dt_s']:
        plan.reasons.append('control_period_out_of_range')
    if not robot.gripper.width_closed_m <= target[9] <= robot.gripper.width_open_m:
        plan.reasons.append('gripper_target_out_of_calibration')
    if not robot.gripper.width_closed_m <= current_width_m <= robot.gripper.width_open_m:
        plan.reasons.append('current_gripper_out_of_calibration')
    if abs(target[9]-current_width_m)/dt_s > cfg['max_gripper_speed_mps']:
        plan.reasons.append('gripper_speed_limit')
    try:
        R = rot6d_to_rotmat(target[3:9])
    except ValueError:
        plan.reasons.append('degenerate_rotation')
        return plan
    qr = robot._rad(q)
    low = np.array([j.lower for j in robot.chain.active])
    high = np.array([j.upper for j in robot.chain.active])
    if np.any(qr < low) or np.any(qr > high):
        plan.reasons.append('current_joint_out_of_limits')
    if plan.reasons:
        return plan
    result = robot.ik(make_T(R,target[:3]), q, width_m=float(target[9]))
    plan.q_command = result.q.tolist()
    plan.pos_err_m, plan.rot_err_rad = result.pos_err_m, result.rot_err_rad
    plan.checks['solver_converged'] = result.ok
    # Acceptance uses frozen task bounds, independently of the optimizer stop tolerances.
    if not np.isfinite(result.pos_err_m) or result.pos_err_m > cfg['max_position_error_m']:
        plan.reasons.append('position_residual')
    if not np.isfinite(result.rot_err_rad) or result.rot_err_rad > cfg['max_orientation_error_rad']:
        plan.reasons.append('orientation_residual')
    command_rad = robot._rad(result.q)
    if np.any(~np.isfinite(command_rad)) or np.any(command_rad < low-1e-10) or np.any(command_rad > high+1e-10):
        plan.reasons.append('command_joint_out_of_limits')
    # IK stops within its residual tolerance: the TCP the command actually reaches is what
    # spatial bounds constrain, not only the requested target.
    reached = robot.fk(result.q, width_m=float(target[9]))[:3, 3] if np.all(np.isfinite(command_rad)) else None
    plan.checks['commanded_tcp_m'] = None if reached is None else reached.tolist()
    velocity = (result.q-q)/dt_s
    plan.velocities = velocity.tolist()
    if np.any(np.abs(velocity)>velocity_limit):
        plan.reasons.append('joint_velocity_limit')
    if 'max_joint_acceleration' in cfg:
        if previous_velocity is None:
            plan.reasons.append('missing_previous_velocity')
        else:
            prev = np.asarray(previous_velocity,float)
            acc = np.asarray(cfg['max_joint_acceleration'],float)
            if prev.shape != q.shape or not np.all(np.isfinite(prev)) or not np.all(np.isfinite(acc)) or np.any(acc <= 0):
                plan.reasons.append('invalid_acceleration_contract')
            elif np.any(np.abs(velocity-prev)/dt_s > acc):
                plan.reasons.append('joint_acceleration_limit')
    if 'workspace_m' in cfg:
        box = np.asarray(cfg['workspace_m'],float)
        if box.shape != (2,3) or not np.all(np.isfinite(box)) or np.any(box[0]>box[1]):
            plan.reasons.append('invalid_workspace')
        elif reached is None or any(np.any(x<box[0]) or np.any(x>box[1]) for x in (target[:3], reached)):
            plan.reasons.append('workspace_limit')
    if collision_checker is not None:
        if not collision_checker(q.copy(),result.q.copy()):
            plan.reasons.append('collision_check')
        plan.checks['collision'] = 'checked'
    else:
        plan.checks['collision'] = 'not_evaluated'
        if cfg.get('require_collision_check',False):
            plan.reasons.append('missing_collision_check')
    plan.gripper_raw = float(robot.gripper.to_raw(target[9]))
    plan.accepted = not plan.reasons
    return plan


def execute_plan(plan: ExecutionPlan, transport=None, *, execute=False) -> dict:
    """Call transport.send_action only with execute=True and an accepted fresh plan."""
    audit = {'plan': plan.to_dict(), 'executed':False, 'status':'rejected' if not plan.accepted else 'dry_run',
             'failure_type':plan.reasons[0] if plan.reasons else None}
    if not execute or not plan.accepted:
        return audit
    if time.monotonic()-plan.created_monotonic_s > plan.max_age_s:
        return {**audit,'status':'rejected','failure_type':'stale_plan'}
    if transport is None or not callable(getattr(transport,'send_action',None)):
        raise ValueError('Explicit execution requires a connected send_action transport')
    command = {name+'.pos': value for name,value in zip(plan.joint_names,plan.q_command,strict=True)}
    command[plan.gripper_joint+'.pos'] = plan.gripper_raw
    try:
        sent = transport.send_action(command)
        return {**audit,'executed':True,'status':'executed','sent_action':sent,'requested_action':command}
    except Exception as e:
        return {**audit,'status':'transport_error','failure_type':'transport_error','error':f'{type(e).__name__}: {e}',
                'requested_action':command}
