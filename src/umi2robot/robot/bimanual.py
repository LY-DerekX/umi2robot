"""Two SO-101 arms (LeRobot ``bi_so_follower``): per-session base calibration, paired planning, one command.

Base placement is not fixed. It is measured at the start of every session and recorded with the
run, never written into the model or a config constant:

- Calibration: both arms touch the same marked points (at least three, not collinear) with their
  TCP. ``solve_base_transform`` fits the rigid transform between the two base frames (Kabsch)
  and reports the residuals. The file binds its own sha256 into every plan that uses it.
- Planning: each arm plans its own target in its own base frame with ``plan_action``; the
  policy's targets are relative to each arm's current TCP, so the base placement never enters
  them. The calibration is used only to check the distance between the two arms.
- Clearance: each arm is a polyline through its joint origins and TCP. The minimum distance
  between the two polylines, at the current, intermediate and commanded configurations, must
  be at least ``clearance_m``. Thin polylines are not link geometry: the clearance has to
  include the link radii, and passing it is not a certificate of collision-free hardware.
- Command: one action with LeRobot's ``left_``/``right_`` key prefixes. ``bi_so_follower`` still
  sends the two arms one after the other over their own buses; that is not hardware-synchronous.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ..geometry.frames import make_T
from ..geometry.rotations import rot6d_to_rotmat, rotmat_to_rot6d
from ..schema.hands import PER_HAND, normalize_hands
from ..training.views import apply_relative
from .execution import ExecutionPlan, plan_action
from .so101 import MOVABLE, _T

CALIBRATION_SCHEMA = "base-calibration-1"


# ---------------------------------------------------------------- per-session base calibration
def solve_base_transform(points_reference, points_other):
    """Rigid ``T_reference_other`` (4x4) mapping the other arm's base coordinates onto the reference arm's.

    Both inputs are (N, 3) TCP positions of the same physical points, each measured in its own
    arm's base frame. Returns (T, rms_m, residuals_m).
    """
    A, B = np.asarray(points_reference, float), np.asarray(points_other, float)
    if A.ndim != 2 or A.shape[1] != 3 or A.shape != B.shape or len(A) < 3 or not np.all(np.isfinite(A)) \
            or not np.all(np.isfinite(B)):
        raise ValueError("Base calibration needs at least three finite (N, 3) point pairs")
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    U, S, Vt = np.linalg.svd((B - cb).T @ (A - ca))
    if S[1] <= 1e-6 * max(S[0], 1e-12):
        raise ValueError("Calibration points are (nearly) collinear; the rotation is not determined")
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = ca - R @ cb
    residuals = np.linalg.norm(B @ R.T + t - A, axis=1)
    return make_T(R, t), float(np.sqrt(np.mean(residuals ** 2))), residuals


def save_base_calibration(path, *, reference: str, other: str, points_reference, points_other,
                          measured_at: str, method: str = "shared_touch_points", notes: str = "") -> dict:
    """Solve and write one session's calibration; the caller decides whether its residuals are acceptable."""
    T, rms, residuals = solve_base_transform(points_reference, points_other)
    record = {"schema": CALIBRATION_SCHEMA, "reference": reference, "method": method, "measured_at": measured_at,
              "points": int(len(residuals)), "rms_m": rms, "max_residual_m": float(residuals.max()),
              "T_reference_base": {reference: np.eye(4).tolist(), other: T.tolist()},
              "points_reference_m": np.asarray(points_reference, float).tolist(),
              "points_other_m": np.asarray(points_other, float).tolist(), "notes": notes}
    Path(path).write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return record


def load_base_calibration(path, hands, *, max_rms_m: float | None = None) -> dict:
    """Read and check a session calibration: every hand present, proper rigid transforms, residual bound."""
    raw = Path(path).read_bytes()
    cal = json.loads(raw.decode("utf-8"))
    if cal.get("schema") != CALIBRATION_SCHEMA:
        raise ValueError(f"Base calibration schema must be {CALIBRATION_SCHEMA}")
    hands = normalize_hands(hands)
    Ts = cal.get("T_reference_base") or {}
    if set(hands) - set(Ts):
        raise ValueError(f"Base calibration lacks hands {sorted(set(hands) - set(Ts))}")
    out = {}
    for h in hands:
        T = np.asarray(Ts[h], float)
        R = T[:3, :3] if T.shape == (4, 4) else None
        if R is None or not np.all(np.isfinite(T)) or not np.allclose(T[3], [0, 0, 0, 1]) \
                or not np.allclose(R @ R.T, np.eye(3), atol=1e-6) or np.linalg.det(R) < 0:
            raise ValueError(f"Base calibration for {h} is not a proper rigid transform")
        out[h] = T
    if not np.allclose(out.get(cal.get("reference"), np.eye(4)), np.eye(4)):
        raise ValueError("The reference arm's own transform must be the identity")
    rms = cal.get("rms_m")
    if max_rms_m is not None and (not isinstance(rms, (int, float)) or not np.isfinite(rms) or rms > max_rms_m):
        raise ValueError(f"Base calibration residual {rms!r} m exceeds {max_rms_m} m; recalibrate this session")
    return {"transforms": out, "reference": cal.get("reference"), "rms_m": rms,
            "measured_at": cal.get("measured_at"), "sha256": hashlib.sha256(raw).hexdigest()}


# ---------------------------------------------------------------- clearance
def arm_points(robot, q, width_m=None) -> np.ndarray:
    """Base origin, every joint origin and the TCP of one arm, in its base frame: a polyline of the arm."""
    chain = robot._chain_at_width(width_m)
    qr = robot._rad(q)
    T, k, pts = np.eye(4), 0, [np.zeros(3)]
    for j in chain.joints:
        T = T @ j.origin
        pts.append(T[:3, 3].copy())
        if j.type in MOVABLE:
            T = T @ j.motion(qr[k])
            k += 1
    pts.append((T @ _T(chain.tcp_rotation, chain.tcp_offset))[:3, 3])
    return np.asarray(pts)


def segment_distance(p1, q1, p2, q2) -> float:
    """Minimum distance between segments p1q1 and p2q2 (closest points, clamped to the segments)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a <= 1e-15 and e <= 1e-15:
        return float(np.linalg.norm(r))
    if a <= 1e-15:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e <= 1e-15:
            s, t = np.clip(-c / a, 0, 1), 0.0
        else:
            b = d1 @ d2
            denom = a * e - b * b
            s = np.clip((b * f - c * e) / denom, 0, 1) if denom > 1e-15 else 0.0
            t = (b * s + f) / e
            if t < 0:
                s, t = np.clip(-c / a, 0, 1), 0.0
            elif t > 1:
                s, t = np.clip((b - c) / a, 0, 1), 1.0
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def polyline_distance(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return min(segment_distance(a[i], a[i + 1], b[j], b[j + 1]) for i in range(len(a) - 1) for j in range(len(b) - 1))


def _to(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


# ---------------------------------------------------------------- planning and command
@dataclass
class BimanualPlan:
    accepted: bool
    reasons: list[str]
    hands: list[str]
    arms: dict = field(default_factory=dict)          # hand -> ExecutionPlan
    checks: dict = field(default_factory=dict)
    max_age_s: float = 0.0
    created_monotonic_s: float = field(default_factory=time.monotonic)

    def to_dict(self):
        out = asdict(self)
        out["arms"] = {h: p.to_dict() for h, p in self.arms.items()}
        return out


def targets_from_relative(arms: dict, current_q: dict, current_width_m: dict, rel, hands) -> np.ndarray:
    """Policy output relative to each arm's current TCP (rel-tcp-v1, one 10-d block per hand) -> absolute targets."""
    hands = normalize_hands(hands)
    rel = np.asarray(rel, float)
    if rel.shape != (PER_HAND * len(hands),):
        raise ValueError(f"Expected {PER_HAND * len(hands)} relative target values, got {rel.shape}")
    out = []
    for k, h in enumerate(hands):
        T = arms[h].fk(current_q[h], width_m=current_width_m[h])
        p, R, w = apply_relative(T[:3, 3], T[:3, :3], rel[PER_HAND * k:PER_HAND * (k + 1)])
        out.append(np.r_[p, rotmat_to_rot6d(R), w])
    return np.concatenate(out)


def plan_bimanual(arms: dict, calibration: dict | None, current_q: dict, current_width_m: dict, target_state, dt_s, *,
                  hands=("left", "right"), clearance_m: float | None = None, previous_velocity: dict | None = None,
                  limits=None, collision_checker=None, steps: int = 4) -> BimanualPlan:
    """Plan both arms toward absolute targets in their own base frames; never sends commands.

    ``target_state`` concatenates one 10-d block per hand in ``hands`` order. Accepted only if
    every arm's plan is accepted and the arms keep ``clearance_m`` apart along the move.
    """
    hands = normalize_hands(hands)
    plan = BimanualPlan(False, [], hands)
    target = np.asarray(target_state, float)
    if target.shape != (PER_HAND * len(hands),):
        plan.reasons.append("invalid_target")
    missing = [h for h in hands if h not in arms or h not in current_q or h not in current_width_m]
    if missing:
        plan.reasons.append(f"missing_arm:{','.join(missing)}")
    if plan.reasons:
        return plan
    for k, h in enumerate(hands):
        p = plan_action(arms[h], current_q[h], current_width_m[h], target[PER_HAND * k:PER_HAND * (k + 1)], dt_s,
                        previous_velocity=(previous_velocity or {}).get(h), limits=limits,
                        collision_checker=collision_checker)
        plan.arms[h] = p
        plan.reasons += [f"{h}:{r}" for r in p.reasons]
    plan.max_age_s = min((p.max_age_s for p in plan.arms.values() if p.max_age_s), default=0.0)
    if calibration is None:
        plan.reasons.append("missing_base_calibration")
    else:
        plan.checks["base_calibration_sha256"] = calibration.get("sha256")
    if clearance_m is None or not np.isfinite(clearance_m) or clearance_m <= 0:
        plan.reasons.append("missing_clearance_limit")
    if calibration is not None and clearance_m and all(p.q_command for p in plan.arms.values()) and len(hands) == 2:
        Ts = calibration["transforms"]
        widths = {h: float(target[PER_HAND * k + 9]) for k, h in enumerate(hands)}
        distances = []
        for a in np.linspace(0.0, 1.0, max(int(steps), 1) + 1):    # current -> command, linear in joint space
            pts = []
            for h in hands:
                q = (1 - a) * np.asarray(current_q[h], float) + a * np.asarray(plan.arms[h].q_command, float)
                w = (1 - a) * float(current_width_m[h]) + a * widths[h]
                pts.append(_to(Ts[h], arm_points(arms[h], q, w)))
            distances.append(polyline_distance(*pts))
        plan.checks["min_arm_distance_m"] = float(min(distances))
        plan.checks["clearance_m"] = float(clearance_m)
        if min(distances) < clearance_m:
            plan.reasons.append("inter_arm_clearance")
    plan.accepted = not plan.reasons
    return plan


def execute_bimanual(plan: BimanualPlan, transport=None, *, execute=False) -> dict:
    """Send both arms' commands as one LeRobot bi_so_follower action, only with execute=True and a fresh accepted plan."""
    audit = {"plan": plan.to_dict(), "executed": False, "status": "rejected" if not plan.accepted else "dry_run",
             "failure_type": plan.reasons[0] if plan.reasons else None}
    if not execute or not plan.accepted:
        return audit
    if time.monotonic() - plan.created_monotonic_s > plan.max_age_s:
        return {**audit, "status": "rejected", "failure_type": "stale_plan"}
    if transport is None or not callable(getattr(transport, "send_action", None)):
        raise ValueError("Explicit execution requires a connected send_action transport")
    command = {}
    for h in plan.hands:
        p: ExecutionPlan = plan.arms[h]
        command.update({f"{h}_{name}.pos": value for name, value in zip(p.joint_names, p.q_command, strict=True)})
        command[f"{h}_{p.gripper_joint}.pos"] = p.gripper_raw
    try:
        sent = transport.send_action(command)
        return {**audit, "executed": True, "status": "executed", "sent_action": sent, "requested_action": command}
    except Exception as e:
        return {**audit, "status": "transport_error", "failure_type": "transport_error",
                "error": f"{type(e).__name__}: {e}", "requested_action": command}


def load_bimanual(cfg_path: str) -> tuple[dict, dict]:
    """configs/robots/bi_so101.yaml -> ({hand: SO101}, config). Each arm is the shared arm config plus its overrides."""
    import copy
    import yaml
    from .so101 import SO101

    cfg_path = Path(cfg_path).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    base_cfg_path = (cfg_path.parent / cfg["arm_config"]).resolve()
    base = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
    if not base.get("urdf"):
        raise ValueError(f"{base_cfg_path.name}: urdf is not set")
    urdf = Path(base["urdf"]).expanduser()
    urdf = urdf if urdf.is_absolute() else base_cfg_path.parent / urdf
    text = urdf.read_text(encoding="utf-8")
    if base.get("urdf_sha256") and hashlib.sha256(text.encode()).hexdigest() != base["urdf_sha256"]:
        raise ValueError("URDF content differs from the configured sha256")

    def merge(a, b):
        out = copy.deepcopy(a)
        for k, v in (b or {}).items():
            out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
        return out

    hands = normalize_hands(cfg.get("hands", ["left", "right"]))
    arms = {h: SO101(merge(base, (cfg.get("arms") or {}).get(h)), text) for h in hands}
    return arms, cfg
