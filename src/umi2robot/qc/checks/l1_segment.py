"""Validate the exact aligned values and source references consumed by the writer."""
from __future__ import annotations
import numpy as np
from ..core import CheckResult, PASS, WARN, FAIL, INFO
from ..limits import opening_limits
from ...schema.hands import blocks

GATE = ['l1_grid', 'l1_values', 'l1_image_refs', 'l1_interp_span', 'l1_min_length', 'l1_provenance', 'l1_motion', 'l1_gripper']


def limits_from_config(ctx=None):
    ctx = ctx or {}
    cfg = ctx.get('thresholds', {}).get('L1', ctx.get('thresholds', {}))
    age = cfg.get('interp_span', {}).get('command_max_age_ms')
    return dict(max_image_offset_ns=int(cfg.get('image_refs', {}).get('max_offset_ms', 16.7)*1e6),
                max_pose_span_ns=int(cfg.get('interp_span', {}).get('pose_max_ms', 50)*1e6),
                max_width_span_ns=int(cfg.get('interp_span', {}).get('width_max_ms', 30)*1e6),
                min_length_s=cfg.get('min_length', {}).get('seconds', 2.0),
                rot_tol=cfg.get('rotation', {}).get('tol', 1e-4),
                max_command_age_ns=None if age is None else int(age*1e6))


def run(seg, ctx=None):
    ctx = ctx or {}
    cfg = ctx.get('thresholds', {}).get('L1', ctx.get('thresholds', {}))
    errors = seg.validate(**limits_from_config(ctx))
    grouped = {cid: [] for cid in GATE}
    for error in errors:
        cid = error.split('：', 1)[0]
        grouped[cid if cid in grouped else 'l1_values'].append(error)
    rec = ctx.get('recording')
    if rec is not None and not grouped['l1_provenance']:
        refs = seg.frames('image_ref')
        for j, (hand, name) in enumerate(seg.image_streams().items()):
            s = rec.streams.get(name)
            if s is None or not np.all(np.isin(refs[:, j], s.frame_index[s.valid])):
                grouped['l1_image_refs'].append(f'A source frame of {name} is missing or invalid')
    out = [CheckResult(cid, FAIL if grouped[cid] else PASS, '; '.join(grouped[cid]) or 'Passed') for cid in GATE[:6]]
    if grouped['l1_values'] or grouped['l1_grid'] or len(seg.t_ns) < 2:
        out.extend([CheckResult('l1_motion', WARN, 'Motion unavailable because structural checks failed'),
                    CheckResult('l1_gripper', WARN, 'Opening unavailable because structural checks failed')])
        return out
    dt = np.diff(seg.t_ns).astype(float)/1e9
    hands = seg.hands
    state, action = blocks(seg.state, len(hands)), blocks(seg.action, len(hands))
    per_hand = {h: float(np.quantile(np.linalg.norm(np.diff(state[:, j, :3], axis=0), axis=1)/dt, .99))
                for j, h in enumerate(hands)}
    p99 = max(per_hand.values())
    maximum = cfg.get('motion', {}).get('speed_p99_max_mps', 1.5)
    out.append(CheckResult('l1_motion', WARN if p99 > maximum else PASS, 'Position speed diagnostic',
                           facts={'p99_mps': p99, 'limit_mps': maximum, 'p99_mps_by_hand': per_hand}))
    opening = opening_limits(ctx.get('thresholds'))          # one definition, shared with L0 and prepare
    lo, hi = opening.bounds
    w = np.r_[state[:, :, 9].ravel(), action[:, :, 9].ravel()]   # every hand's opening
    bad = bool(np.any(w < lo) or np.any(w > hi))
    nominal = int(np.sum((w < opening.low) | (w > opening.high)))
    out.append(CheckResult('l1_gripper', WARN if bad else PASS, 'Opening range',
                           facts={'min_m': float(w.min()), 'max_m': float(w.max()), 'outside_nominal': nominal,
                                  **opening.as_dict()}))
    out.append(CheckResult('l1_retention', INFO, 'Final segment contains only usable observations and targets', facts={'frames': len(seg.t_ns), 'duration_s': (len(seg.t_ns)-1)/seg.fps}))
    return out
