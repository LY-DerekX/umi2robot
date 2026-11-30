"""L0 checks normalized source facts; no missing evidence is promoted to pass."""
from __future__ import annotations
import numpy as np
from ..core import CheckResult, PASS, WARN, FAIL, INSUFFICIENT, INFO
from ..limits import opening_limits, range_facts
from ...schema.hands import selected_hands
from ...convert.prepare import map_clock, tcp_transforms, unverified_clocks
from ...geometry.tcp_contract import is_approximate_tcp, validate_tcp_usage

GATE = ['l0_readable', 'l0_topics', 'l0_time_semantics', 'l0_units', 'l0_width_range', 'l0_width_constant',
        'l0_device_version', 'l0_calibration']
# Reviewer verdicts for an opening that never changes: the gripper really stayed put, or the encoder failed.
REVIEW_LABELS = ('unused_gripper', 'sensor_fault', 'unconfirmed')


def review_label(review) -> dict | None:
    """Normalize a review; reject unknown labels.

    Accepted: a label for every hand (``'unused_gripper'`` or ``{'label': ..., 'source', 'sha256'}``), or per hand
    (``{'left': ..., 'right': ...}`` as written in the labels file, or ``{'by_hand': {...}, 'source', 'sha256'}``).
    """
    if review is None:
        return None
    review = {'label': review} if isinstance(review, str) else dict(review)
    if 'label' in review:
        if review['label'] not in REVIEW_LABELS:
            raise ValueError(f'Opening review label must be one of {REVIEW_LABELS}, got {review.get("label")!r}')
        return review
    by_hand = review.pop('by_hand', None)
    if by_hand is None:                     # the labels-file form: hand -> label
        meta = {k: review.pop(k) for k in ('source', 'sha256') if k in review}
        by_hand, review = review, meta
    if not isinstance(by_hand, dict) or not by_hand or any(not isinstance(h, str) or not h for h in by_hand):
        raise ValueError(f'Per-hand opening review must map hand names to labels, got {by_hand!r}')
    bad = {h: l for h, l in by_hand.items() if l not in REVIEW_LABELS}
    if bad:
        raise ValueError(f'Opening review label must be one of {REVIEW_LABELS}, got {bad!r}')
    return {**review, 'by_hand': dict(by_hand)}


def _label_for(review, stream: str):
    if not review:
        return None
    return review['by_hand'].get(stream.split('.', 1)[-1]) if 'by_hand' in review else review.get('label')


def _constancy(s) -> dict:
    """Constancy facts of one opening stream over its valid, finite samples."""
    v = np.asarray(s.value, float)
    v = v.reshape(len(v), -1)
    ok = np.asarray(s.valid, bool) & np.all(np.isfinite(v), axis=1)
    x, t = v[ok], np.asarray(s.axis.t_ns)[ok]
    out = {'valid_samples': int(ok.sum())}
    if len(x) < 2:
        return out
    change = np.flatnonzero(np.any(np.diff(x, axis=0) != 0, axis=1))
    starts, ends = np.r_[0, change + 1], np.r_[change, len(x) - 1]
    k = int(np.argmax(ends - starts))
    out.update(constant=not len(change), value_m=float(x[0, 0]) if not len(change) else None,
               duration_s=float((t[-1] - t[0]) / 1e9), at_max_fraction=float(np.mean(x[:, 0] == x[:, 0].max())),
               longest_constant_run={'samples': int(ends[k] - starts[k] + 1), 'value_m': float(x[starts[k], 0]),
                                     'seconds': float((t[ends[k]] - t[starts[k]]) / 1e9)})
    return out


def _opening_constant(rec, names: list, review: dict | None) -> CheckResult:
    """One opening value for the whole recording is held until reviewed; saturation is only reported."""
    streams = {n: _constancy(rec.streams[n]) for n in names if 'width' in n and n in rec.streams}
    facts = {'streams': streams, 'review': review}
    if not streams or any('constant' not in f for f in streams.values()):
        return CheckResult('l0_width_constant', INSUFFICIENT, 'Too few valid opening samples to judge constancy',
                           facts=facts)
    stuck = {n: f for n, f in streams.items() if f['constant']}
    if not stuck:
        return CheckResult('l0_width_constant', PASS, 'Opening changes during the recording', facts=facts)
    # Each hand is reviewed on its own: one gripper can sit still while the other works.
    labels = {n: _label_for(review, n) for n in stuck}
    what = '; '.join(f"{n} is {f['value_m']} m for all {f['valid_samples']} valid samples ({f['duration_s']:.1f} s)"
                     f" [{labels[n] or 'not reviewed'}]" for n, f in stuck.items())
    if any(label == 'sensor_fault' for label in labels.values()):
        return CheckResult('l0_width_constant', FAIL, f'{what}; reviewed: opening feedback is unusable (root cause not diagnosed)', facts=facts)
    if all(label == 'unused_gripper' for label in labels.values()):
        return CheckResult('l0_width_constant', PASS, f'{what}; reviewed: the gripper was not used', facts=facts)
    return CheckResult('l0_width_constant', INSUFFICIENT, f'{what}; a stuck encoder or an unused gripper needs a '
                       'review label (reviews.opening_constant, per hand if needed)', facts=facts)


def _opening_range(ranges: dict, unknown: list, opening) -> CheckResult:
    """Whole-recording rejection without a registered tolerance; local cuts with one, unless a required
    opening stream is mostly beyond it. That bulk rule is a conservative backstop, not unit verification."""
    facts = {'limits': opening.as_dict(), 'reject_fraction': opening.reject_fraction, 'streams': ranges}
    if unknown or not ranges:
        return CheckResult('l0_width_range', INSUFFICIENT, '; '.join(unknown) or 'No opening stream to evaluate',
                           facts=facts)
    beyond = sum(f['beyond_tolerance'] for f in ranges.values())
    within = sum(f['within_tolerance'] for f in ranges.values())
    nominal = f'[{opening.low}, {opening.high}] m'
    if not opening.local:
        if beyond:
            return CheckResult('l0_width_range', FAIL, f'{beyond} valid opening samples outside {nominal}; '
                               'no tolerance is registered, so the whole recording is rejected', facts=facts)
        return CheckResult('l0_width_range', PASS, f'Opening within {nominal}', facts=facts)
    accepted = f'{nominal} ± {opening.tolerance} m'
    # Judged per stream, so a normal stream cannot dilute an abnormal one.
    bulk = {n: f for n, f in ranges.items()
            if f['beyond_fraction'] is not None and f['beyond_fraction'] >= opening.reject_fraction}
    if bulk:
        what = '; '.join(f"{n}: {f['beyond_tolerance']} of {f['valid_samples']} valid samples "
                         f"({f['beyond_fraction']:.1%}) beyond {accepted}" for n, f in bulk.items())
        return CheckResult('l0_width_range', FAIL, f'{what}. At least {opening.reject_fraction:.0%} of a required '
                           'opening stream beyond the tolerance is treated as systematic (for example a unit or '
                           'scale error, or a sensor fault): the whole recording is rejected, not cut locally. '
                           'This rule does not verify units; wrong values inside the range pass it', facts=facts)
    kept = f'{within} samples within the tolerance keep their raw values' if within else ''
    if beyond:
        return CheckResult('l0_width_range', WARN, f'{beyond} samples beyond {accepted} are cut locally during '
                           'preparation' + (f'; {kept}' if kept else ''), facts=facts)
    return CheckResult('l0_width_range', PASS, f'Opening within {accepted}' + (f'; {kept}' if kept else ''),
                       facts=facts)


def run(rec, ctx=None):
    ctx = ctx or {}
    cfg = ctx.get('thresholds', {}).get('L0', ctx.get('thresholds', {}))
    # Every hand this recording is used with; each hand's streams are required.
    hands = selected_hands({k: ctx.get(k) for k in ('hands', 'hand')}, rec.meta,
                           {'use_hands': (ctx.get('source_config') or {}).get('use_hands')})
    kinds = ('pose', 'width', 'image')
    if rec.meta.get('action_type') in ('command_target', 'target'):
        kinds += ('target_pose', 'target_width')
    names = [f'{k}.{h}' for h in hands for k in kinds]
    problems = rec.validate()
    out = [CheckResult('l0_readable', FAIL if problems else PASS, '; '.join(problems) or 'Schema and valid samples are readable')]
    if problems:
        return out + [CheckResult(cid, INSUFFICIENT, 'Cannot inspect malformed normalized arrays') for cid in GATE[1:]]
    missing = [n for n in names if n not in rec.streams or not len(rec.streams[n].axis.t_ns)]
    unknown_action = rec.meta.get('source') == 'so101' and rec.meta.get('action_type') != 'command_target'
    out.append(CheckResult('l0_topics', FAIL if missing else INSUFFICIENT if unknown_action else PASS,
                           f'Missing streams: {missing}' if missing else 'SO101 command-target semantics are unverified' if unknown_action else 'Required streams are present'))
    streams = [rec.streams[n] for n in names if n in rec.streams]
    clocks = {s.axis.clock for s in streams}
    ref = ctx.get('reference_clock') or rec.meta.get('reference_clock') or (next(iter(clocks)) if len(clocks) == 1 else None)
    time_errors = []
    unresolved = rec.meta.get('unresolved', [])
    if isinstance(unresolved, str):
        unresolved = [unresolved]
    time_errors.extend(str(x) for x in unresolved if any(k in str(x).lower() for k in ('timestamp', 'clock', '时间戳', '时钟')))
    for s in streams:
        try:
            if not ref or ref == 'unknown' or s.axis.semantics == 'unknown':
                raise ValueError('Timestamp meaning or reference clock is unknown')
            if ref not in rec.clocks:
                raise ValueError(f'Reference clock {ref!r} is not declared')
            if getattr(s.axis, 'source', {}).get('verified') is False:
                raise ValueError('Timestamp/clock source specification is explicitly unverified')
            # Every clock on the way to the reference, and the reference itself, not only the stream's own clock.
            unverified = unverified_clocks(s.axis.clock, ref, rec.clocks)
            if unverified:
                raise ValueError('Timestamp/clock source specification is explicitly unverified: ' + '; '.join(unverified))
            map_clock(s.axis.t_ns, s.axis.clock, ref, rec.clocks)
        except (ValueError, TypeError) as e:
            time_errors.append(str(e))
    derived = any(s.axis.semantics in ('frame_grid', 'derived') for s in streams)
    out.append(CheckResult('l0_time_semantics', INSUFFICIENT if time_errors else WARN if derived else PASS,
                           '; '.join(time_errors) or ('Nominal dataset frame grid; exposure/command synchronization is not measured' if derived else 'Declared clock mappings are usable')))
    unit_errors = []
    unit_unknown = [str(x) for x in unresolved if any(k in str(x).lower() for k in ('unit', '单位', 'scale'))]
    unknown_units = {'', 'unknown', 'unconfirmed', 'unspecified', 'none'}
    opening = opening_limits(ctx.get('thresholds'))
    ranges, range_unknown = {}, []
    for n in names:
        if n not in rec.streams:
            continue
        s = rec.streams[n]
        if 'width' in n:
            if str(s.unit).strip().lower() in unknown_units:
                unit_unknown.append(f'{n}: opening unit is unknown; metre range cannot be evaluated')
                range_unknown.append(f'{n}: opening unit is unknown')
                continue
            if s.unit != 'm':
                unit_errors.append(f'{n}: opening must be normalized metres, not {s.unit!r}')
                range_unknown.append(f'{n}: opening is not in metres')
                continue
            x = np.asarray(s.value)[s.valid]
            if np.any(~np.isfinite(x)):
                unit_errors.append(f'{n}: {int(np.sum(~np.isfinite(x)))} valid opening samples are not finite')
            ranges[n] = range_facts(s.value, s.valid, opening)
        if s.kind == 'pose':
            unit = getattr(s, 'unit', 'unknown')
            if str(unit).strip().lower() in unknown_units:
                unit_unknown.append(f'{n}: position unit is unknown')
            elif unit != 'm':
                unit_errors.append(f'{n}: pose position must be normalized metres')
    out.append(CheckResult('l0_units', FAIL if unit_errors else INSUFFICIENT if unit_unknown else PASS,
                           '; '.join(unit_errors + unit_unknown) or 'Normalized numeric units pass'))
    out.append(_opening_range(ranges, range_unknown, opening))
    out.append(_opening_constant(rec, names, review_label(ctx.get('opening_review') or rec.meta.get('opening_review'))))
    device = rec.meta.get('device_version')
    tcp_errors = []
    tcp_errors.extend(str(x) for x in unresolved if any(k in str(x).lower() for k in ('reference point', 'tcp_model', 'device_version')))
    if not device or str(device).lower() in ('unknown', 'unconfirmed', 'none'):
        tcp_errors.append('Device version is unknown')
    approximate_tcp = is_approximate_tcp(rec.tcp_model)
    if rec.tcp_model:
        try:
            allow_approximate = ((ctx.get('thresholds') or {}).get('L0', {}).get('tcp') or {}).get('allow_approximate', False)
            validate_tcp_usage(rec.tcp_model, rec.recording_id, device, allow_approximate,
                               hands=hands, source_sha256=rec.meta.get('tcp_source_sha256'))
        except (ValueError, TypeError, KeyError) as e:
            tcp_errors.append(str(e))
    for hand in hands:
        if any(s.kind == 'pose' and s.reference != 'tcp' for n, s in rec.streams.items()
               if n in names and n.endswith(f'.{hand}')):
            try:
                w = rec.streams.get(f'width.{hand}')
                widths = np.asarray(w.value)[w.valid] if w is not None else np.array([0.0])
                tcp_transforms(rec.tcp_model, widths, hand)
            except (ValueError, TypeError, KeyError) as e:
                tcp_errors.append(f'{hand}: {e}' if len(hands) > 1 else str(e))
    source_metadata = rec.meta.get('source_metadata') or {}
    out.append(CheckResult('l0_device_version', INSUFFICIENT if tcp_errors else WARN if approximate_tcp else PASS,
                           '; '.join(tcp_errors) or ('Scoped approximate TCP accepted for offline use; physical origin/calibration remains unverified'
                               if approximate_tcp else 'Device and reference-to-TCP model are specified'),
                           facts={'device_version': device, 'source_observation': source_metadata.get('device_version', {}),
                                  'approximate_tcp': approximate_tcp, 'tcp_model_status': rec.tcp_model.get('status'),
                                  'physical_accuracy_bound_mm': rec.tcp_model.get('physical_accuracy_bound_mm')}))
    camera = rec.camera
    # Existence is not calibration accuracy; absent or explicitly unresolved parameters remain on hold.
    def camera_ok(hand):
        """(declared, valid) for this hand's wrist camera."""
        c = camera.get(hand,camera.get(f'image.{hand}',camera))
        K = c.get('K',c.get('camera_matrix'))
        intr = c.get('intrinsics',c)
        if K is None and isinstance(intr,dict) and all(k in intr for k in ('fx','fy','cx','cy')):
            K = [[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1]]
        declared = K is not None and not camera.get('unresolved') and not c.get('unresolved')
        if declared:
            try:
                a=np.asarray(K,float).reshape(3,3)
                return True, bool(np.all(np.isfinite(a)) and a[0,0]>0 and a[1,1]>0 and np.allclose(a[2],[0,0,1]))
            except (TypeError,ValueError):
                pass
        return declared, False
    per_camera = {h: camera_ok(h) for h in hands}
    camera_errors = [str(x) for x in unresolved if str(x).startswith('camera.')]
    camera_facts = {}
    for h, (declared, valid) in per_camera.items():
        c = camera.get(h, camera.get(f'image.{h}', camera))
        im = rec.streams.get(f'image.{h}')
        observed = (source_metadata.get('hands', {}).get(h) or {}).get('camera', {})
        camera_facts[h] = {'declared': declared, 'valid': valid,
                           'decoded_size': [im.width, im.height] if im is not None else None,
                           'source_observation': observed}
    calibrated = all(d for d, _ in per_camera.values())
    valid_calib = all(v for _, v in per_camera.values()) and not camera_errors
    # A malformed declaration is no more usable than a missing one: both hold, neither releases.
    out.append(CheckResult('l0_calibration', PASS if valid_calib else INSUFFICIENT,
                           'Finite camera intrinsics are present (accuracy not certified)' if valid_calib else
                           '; '.join(camera_errors) if camera_errors else
                           'Camera calibration is malformed; it is not calibration evidence' if calibrated else
                           'Camera calibration is missing/unresolved', facts={'hands': camera_facts}))
    gap_ms = float(cfg.get('gaps', {}).get('invalid_if_over_ms', 50))
    gaps = {}
    for n, s in rec.streams.items():
        dt = np.diff(s.axis.t_ns)
        gaps[n] = {'invalid_samples': int((~s.valid).sum()), 'max_gap_ms': float(dt.max()/1e6) if len(dt) else 0.0,
                   'median_interval_ms': float(np.median(dt)/1e6) if len(dt) else 0.0,
                   'p99_interval_ms': float(np.quantile(dt, .99)/1e6) if len(dt) else 0.0,
                   'intervals_over_gap': int((dt > gap_ms*1e6).sum()), 'gap_ms': gap_ms}
    out.append(CheckResult('l0_gaps', INFO, 'Local discontinuities are cut during preparation, not a whole-recording rejection', facts=gaps))
    return out
