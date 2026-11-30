"""Post-release robot suitability reports. A report is scoped to one dataset, model and setup."""
from __future__ import annotations

import csv
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path

import numpy as np

from ..configuration import atomic_json, code_fingerprint, jsonable, read_json, read_yaml, sha256_file
from ..pipeline.state import fingerprint, publish, staging, write_provenance
from .bimanual import load_base_calibration, load_bimanual
from .so101 import load_robot
from .quality_constraints import environment_checks, width_check
from .quality_input import load_released_trajectories
from .trajectory_qc import screen_hand


def _load_setup(path, hands):
    path = Path(path).resolve()
    cfg = read_yaml(path)
    robot_path = path.parent / cfg['robot_config']
    if read_yaml(robot_path).get('arm_config'):
        arms, bi = load_bimanual(robot_path)
    elif len(hands) == 1:
        arms, bi = {hands[0]: load_robot(robot_path)}, {}
    else:
        raise ValueError('A two-hand dataset requires a two-arm robot config')
    if set(hands) != set(cfg['start_q']) or list(hands) != list(arms):
        raise ValueError('Source hand order must match the target robot, with one start_q per hand')
    if not cfg.get('anchor_basis'):
        raise ValueError('Document the origin of the starting joint readings in anchor_basis')
    for hand, arm in arms.items():
        if cfg.get('joint_order') != arm.chain.names or cfg.get('joint_units') != arm.cfg['joint_units']:
            raise ValueError(f'{hand}: anchor units or joint order differ from robot')
    unknown_keys = set(cfg) - {'robot_config', 'anchor_basis', 'anchor_source_parquet_sha256', 'joint_order',
                               'joint_units', 'start_q', 'tcp_comparison', 'event_rate_min_mps', 'joint_limits',
                               'table_planes', 'base_calibration_file', 'max_base_rms_m', 'clearance_m'}
    if unknown_keys:
        raise ValueError(f'Unknown robot QC setup fields: {sorted(unknown_keys)}')
    bounds = cfg.get('joint_limits') or {}
    if set(bounds) - set(hands):
        raise ValueError('joint_limits contains unrecognised hands')
    for limits in bounds.values():
        if set(limits) - {'max_joint_step', 'max_joint_velocity'}:
            raise ValueError('Unknown joint limit key')
    comparison = cfg.get('tcp_comparison') or {}
    evidence = comparison.get('basis_file')
    basis_digest = sha256_file(path.parent / evidence) if evidence else None
    calibration = None
    max_rms = cfg.get('max_base_rms_m')
    if max_rms is None:
        max_rms = (bi.get('base_calibration') or {}).get('max_rms_m')
    base_file = cfg.get('base_calibration_file')
    if base_file:
        if max_rms is None or not np.isfinite(max_rms) or max_rms < 0:
            raise ValueError('A supplied base calibration requires its measured setup RMS acceptance limit')
        calibration = load_base_calibration(path.parent / base_file, hands, max_rms_m=max_rms)
        if calibration['reference'] not in hands or calibration['rms_m'] < 0:
            raise ValueError('Invalid base calibration reference or RMS residual')
    clearance = cfg.get('clearance_m')
    if clearance is None:
        clearance = bi.get('clearance_m')
    identity = dict(config=cfg, config_sha256=sha256_file(path), tcp_basis_sha256=basis_digest,
                    base_calibration=calibration, inter_arm_clearance_m=clearance,
                    arm_model_sha256={h: arm.model_fingerprint for h, arm in arms.items()})
    return arms, identity


def _episode(ep, *, arms, setup):
    cfg = setup['config']
    comparisons = cfg.get('tcp_comparison') or {}
    starts, rate = cfg['start_q'], cfg['event_rate_min_mps']
    seconds = (ep.t_ns - ep.t_ns[0]) / 1e9
    results, joints, widths, feasible = {}, {}, {}, {}
    pending = []
    violations = []
    failing_hands = np.zeros(ep.frames, dtype=np.uint8)
    for col, hand in enumerate(ep.hands):
        arm = arms[hand]
        states = ep.values[:, col]
        limits = dict(arm.cfg.get('execution') or {})
        limits.update((cfg.get('joint_limits') or {}).get(hand, {}))
        screen = screen_hand(arm, states[0], states[1:], seconds[1:], start_q=starts[hand],
                             initial_time_s=0., max_joint_step=limits.get('max_joint_step'),
                             max_joint_velocity=limits.get('max_joint_velocity'), event_rate_min_mps=rate)
        k = screen.summary
        width = width_check(arm, states[:, 9])
        matches = bool(setup['tcp_basis_sha256'] and ep.tcp_model.get('content_fingerprint') and
                       ep.tcp_model['content_fingerprint'] == comparisons.get('source_model_fingerprint') and
                       arm.model_fingerprint in comparisons.get('target_model_fingerprints', []))
        details = dict(kinematics=k, width=width, tcp_convention='nominal_match' if matches else 'pending')
        for field, errors in [('peak_position_point', screen.position_error_m),
                              ('peak_orientation_point', screen.orientation_error_rad)]:
            details[field] = 1 + int(np.nanargmax(errors)) if np.isfinite(errors).any() else None
        results[hand] = details
        if ep.tcp_model.get('physically_calibrated') is not True:
            pending.append(f'{hand}:source_tcp_physical_calibration')
        if not matches:
            pending.append(f'{hand}:tcp_convention')
        for limit in ('joint_step', 'joint_velocity'):
            if k[limit + '_limit'] is None:
                pending.append(f'{hand}:{limit}')
        if k['first_failed_frame'] is not None:
            violations.append((1 + k['first_failed_frame'], hand + ':' + '+'.join(k['first_failed_reasons'])))
        if width['status'] == 'fail':
            violations.append((width['first_violation_frame'], hand + ':width'))
        failing_hands += screen.failed
        joints[hand] = np.vstack((starts[hand], screen.q))
        widths[hand] = states[:, 9]
        feasible[hand] = np.r_[k['initial_width_valid'], screen.ik_evaluated & ~screen.failed]

    env = environment_checks(arms, joints, widths, valid=feasible, table_planes=cfg.get('table_planes'),
                             base_calibration=setup['base_calibration'], clearance_m=setup['inter_arm_clearance_m'])
    for key, check in [(h+':table', v) for h, v in env['table'].items()] + [('inter_arm', env['inter_arm'])]:
        if check['status'] == 'fail':
            violations.append((check['first_violation_frame'], key))
        if check['status'] == 'pending' or check.get('frames_unchecked', 0):
            pending.append(key)
    first = min((point for point, _ in violations), default=None)
    nominal = 'outside_tolerance' if violations else 'within_checked_tolerances'
    return dict(episode_index=ep.episode_index, recording_id=ep.recording_id, segment_id=ep.segment_id,
                task=ep.task, frames=ep.frames, points=ep.frames+1, model_screen=nominal,
                replay_review='model_mismatch_at_this_anchor' if violations else
                              'pending_setup' if pending else 'candidate_for_physical_review',
                first_violation_point=first, first_violation_time_s=None if first is None else float(seconds[first]),
                first_violation_reasons=[reason for point, reason in violations if point == first],
                actions_failing_kinematics_either_hand=int(np.count_nonzero(failing_hands)),
                actions_within_kinematic_checks_all_hands=int(np.count_nonzero(failing_hands == 0)),
                pending_checks=pending,
                source_tcp_model=ep.tcp_model, hands=results, environment=env)


def _rows(episodes, function, workers):
    if workers == 1:
        yield from map(function, episodes)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        while batch := list(islice(episodes, 2 * workers)):
            yield from pool.map(function, batch)


def _csv_row(result):
    keys = ('episode_index', 'segment_id', 'recording_id', 'task', 'frames', 'model_screen',
            'replay_review', 'first_violation_point', 'first_violation_time_s', 'actions_failing_kinematics_either_hand',
            'actions_within_kinematic_checks_all_hands')
    row = {key: result[key] for key in keys}
    for key in ('pending_checks','first_violation_reasons'):
        row[key] = '|'.join(result[key])
    row['inter_arm'] = result['environment']['inter_arm']['status']
    for h, res in result['hands'].items():
        k = res['kinematics']
        row[h+'_tcp'] = res['tcp_convention']
        row[h+'_width'] = res['width']['status']
        row[h+'_table'] = result['environment']['table'][h]['status']
        for key in ('ik_evaluated_frames','failed_frames','max_position_error_m','max_orientation_error_rad',
                    'max_joint_step','max_joint_velocity','frames_at_joint_bound'):
            row[h+'_'+key] = k[key]
        for event in ('closing','opening'):
            row[h+'_'+event+'_failed_actions'] = k['events'][event]['failed_frames']
    return row


def run_robot_qc(run_dir, config, *, out_dir=None, workers=1):
    from ..pipeline.jobs import run_lock
    run_dir = Path(run_dir).resolve()
    if not (run_dir / 'merged.json').is_file():
        raise ValueError('Expected a released run directory with merged.json')
    with run_lock(run_dir):
        return _run_robot_qc_locked(run_dir, config, out_dir=out_dir, workers=workers)


def _run_robot_qc_locked(run_dir, config, *, out_dir=None, workers=1):
    """Screen the current release while the caller holds its publication lock."""
    if not isinstance(workers, int) or workers < 1:
        raise ValueError('workers must be a positive integer')
    meta, episodes = load_released_trajectories(run_dir)
    arms, setup = _load_setup(config, meta['hands'])
    code = code_fingerprint()
    key = fingerprint(meta, jsonable(setup), code)
    out = (Path(out_dir) if out_dir else run_dir/'robot_qc'/key).resolve()
    if out.is_relative_to(run_dir) and not out.is_relative_to(run_dir/'robot_qc'):
        raise ValueError('Reports inside a release run belong under robot_qc/')
    if out.exists():
        old = read_json(out/'summary.json') if (out/'summary.json').is_file() else {}
        prior = read_json(out/'_provenance.json') if (out/'_provenance.json').is_file() else {}
        if (old.get('screen_id') == key and prior.get('input_fp') == key and
            prior.get('config_fp') == sha256_file(out/'summary.json') and
            all(sha256_file(out/name) == old['file_sha256'][name] for name in ('episodes.csv','episodes.jsonl'))):
            return dict(output=str(out), **old['outcome'])
        raise ValueError(f'Report exists with different inputs or changed content: {out}')
    counts, replay = Counter(), Counter()
    totals = dict(episodes=0, actions=0, kinematically_flagged_actions=0)
    review = []
    with staging(str(out)) as directory:
        directory = Path(directory)
        fn = partial(_episode, arms=arms, setup=setup)
        with (directory/'episodes.jsonl').open('w', encoding='utf8') as detail, (directory/'episodes.csv').open(
                'w', encoding='utf-8-sig', newline='') as table:
            writer = None
            for result in _rows(iter(episodes), fn, workers):
                row = _csv_row(result)
                if writer is None:
                    writer = csv.DictWriter(table, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                detail.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
                counts[result['model_screen']] += 1
                replay[result['replay_review']] += 1
                totals['episodes'] += 1
                totals['actions'] += result['frames']
                totals['kinematically_flagged_actions'] += result['actions_failing_kinematics_either_hand']
                if result['replay_review'] == 'candidate_for_physical_review':
                    review.append(result['episode_index'])
        if not totals['episodes'] or totals['episodes'] != len(meta['episodes']):
            raise ValueError('Screen did not cover every released episode')
        outcome = dict(**totals, model_screen=dict(counts), replay_review=dict(replay))
        summary = dict(schema='robot-qc-v1', screen_id=key, outcome=outcome, dataset=meta, setup=setup,
                       code_fingerprint=code, physical_review_candidates=review,
                       frame_convention='point 0 = initial observation; point i+1 = action row i. '
                       'Hand kinematics and event first_frame index action rows; width and geometry index points.',
                       anchor_convention='For each hand, target = FK(start_q, initial_width) @ '
                       'inverse(source_initial_TCP) @ source_target_TCP.',
                       scope='Offline bounded local IK, nominal TCP and per-arm independent start frames. '
                       'Physical TCP, shared object placement, contact and swept-volume safety require separate verification.',
                       file_sha256={f: sha256_file(directory/f) for f in ('episodes.csv','episodes.jsonl')})
        atomic_json(directory/'summary.json', summary)
        write_provenance(str(directory), 'robot-qc', 'screen', key, sha256_file(directory/'summary.json'), code)
        publish(str(directory), str(out))
    return dict(output=str(out), **outcome)
