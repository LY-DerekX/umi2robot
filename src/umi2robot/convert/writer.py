"""Official pinned LeRobot writer, full readback, and atomic local publication.

No emulated LeRobot serialization. Sidecars contain lineage and expected numeric
values; data/video files are exclusively created by the official SDK.
"""
from __future__ import annotations

import copy
from contextlib import ExitStack, suppress
from importlib.metadata import distribution
import json
from pathlib import Path
import re

import numpy as np

from ..pipeline.state import fingerprint, publish, staging, write_provenance
from ..schema.hands import PER_HAND, normalize_hands
from ..schema.segment import read_segment, write_segment
from ..qc.checks.l1_segment import limits_from_config

LEROBOT_COMMIT = 'b9cb121cb7d4e3e26ec5c906d08dda68d151ba52'
MANIFEST = '_umi2robot.json'
STATE_NAMES = ['tcp.x', 'tcp.y', 'tcp.z', 'tcp.r00', 'tcp.r10', 'tcp.r20', 'tcp.r01', 'tcp.r11', 'tcp.r21', 'gripper.width']
FEATURES = {
    'observation.state': {'dtype': 'float32', 'shape': (10,), 'names': STATE_NAMES},
    'action': {'dtype': 'float32', 'shape': (10,), 'names': STATE_NAMES},
    'observation.images.wrist': {'dtype': 'video', 'shape': (324, 400, 3), 'names': ['height', 'width', 'channels']},
    'source.frame_index': {'dtype': 'int64', 'shape': (1,), 'names': ['frame_index']},
    'source.timestamp_ns': {'dtype': 'int64', 'shape': (1,), 'names': ['timestamp_ns']},
}


def require_lerobot():
    try:
        dist = distribution('lerobot')
        direct = json.loads(dist.read_text('direct_url.json') or '{}')
        commit = direct.get('vcs_info', {}).get('commit_id')
        if commit != LEROBOT_COMMIT:
            raise RuntimeError(f'LeRobot must be installed from pinned commit {LEROBOT_COMMIT}; installed origin: {commit!r}')
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        return LeRobotDataset
    except ImportError as e:
        raise RuntimeError('Official LeRobot dataset dependency is unavailable. Install this project with .[lerobot] under Python >=3.12.') from e


def _array(x):
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                                   default=lambda x: x.tolist() if isinstance(x, np.ndarray) else int(x) if isinstance(x, np.integer) else str(x)), encoding='utf-8')


def _close_writer(dataset):
    # Release background workers/handles before staging deletes an interrupted shard.
    with suppress(Exception):
        dataset.writer.cancel_pending_videos()
    with suppress(Exception):
        dataset.writer.finalize()
    with suppress(Exception):
        dataset.writer.stop_image_writer()
    with suppress(Exception):
        dataset.writer.close_writer()


def read_dataset_manifest(root) -> dict:
    m = json.loads((Path(root) / MANIFEST).read_text(encoding='utf-8'))
    m['root'] = str(Path(root).resolve())
    return m


def features_for(config=None, hands=('right',)):
    """Feature contract, hand -> image key, and image size.

    One hand keeps the original single-camera contract. Several hands concatenate their
    10-d state/action blocks in hand order and add one wrist camera per hand
    (``observation.images.<hand>_wrist`` unless ``lerobot.image_keys`` names them).
    """
    cfg = config or {}
    hands = normalize_hands(hands)
    size = cfg.get('image', {}).get('size', [400, 324])
    features = copy.deepcopy(FEATURES)
    image = features.pop('observation.images.wrist')
    image['shape'] = (int(size[1]), int(size[0]), 3)
    if len(hands) == 1:
        keys = {hands[0]: cfg.get('lerobot', {}).get('image_key', 'observation.images.wrist')}
    else:
        named = cfg.get('lerobot', {}).get('image_keys') or {}
        keys = {h: named.get(h, f'observation.images.{h}_wrist') for h in hands}
        # Training finds each hand's camera only by this suffix (training/data.py:dataset_hands). Any other name
        # was written and then failed at split; swapped suffixes passed silently with each hand on the other camera.
        wrong = {h: k for h, k in keys.items() if not str(k).endswith(f'.{h}_wrist')}
        if wrong:
            raise ValueError(f"Two-hand image keys must end with '.<hand>_wrist' so training pairs each hand "
                             f"with its own camera; got {wrong}")
        names = [f'{h}.{n}' for h in hands for n in STATE_NAMES]
        for k in ('observation.state', 'action'):
            features[k] = {'dtype': 'float32', 'shape': (PER_HAND * len(hands),), 'names': names}
        features['source.frame_index'] = {'dtype': 'int64', 'shape': (len(hands),), 'names': [f'{h}.frame_index' for h in hands]}
    if len(set(keys.values())) != len(keys):
        raise ValueError(f'Each hand needs its own image feature, got {keys}')
    for key in keys.values():
        features[key] = copy.deepcopy(image)
    return features, keys, (int(size[0]), int(size[1]))


def _provenance(config, item, step, input_fp):
    p = (config or {}).get('provenance')
    return p or dict(item=item, step=step, input_fp=input_fp, config_fp=fingerprint(config or {}), code_version='convert-0.4')


def recompute_stats(dataset, *, skip_images=False):
    """Global streaming histogram statistics, never aggregated episode quantiles."""
    from lerobot.scripts.augment_dataset_quantile_stats import compute_quantile_stats_for_dataset
    from lerobot.datasets.io_utils import write_stats
    stats = compute_quantile_stats_for_dataset(dataset, use_sampling=True, skip_images=skip_images)
    if skip_images:
        for key, values in (dataset.meta.stats or {}).items():
            stats.setdefault(key, values)
    for key, values in stats.items():
        if any(not np.all(np.isfinite(np.asarray(v))) for v in values.values()):
            raise ValueError(f'Nonfinite dataset statistics: {key}')
    dataset.meta.stats = stats
    write_stats(stats, dataset.meta.root)
    return {'scope': 'all_episodes', 'method': 'global_running_histogram', 'numeric_rows': 'all',
            'images': 'existing_stats' if skip_images else 'sampled_per_episode',
            'episodes': list(range(dataset.num_episodes)), 'frames': len(dataset),
            'stats_fingerprint': fingerprint({k: {n: np.asarray(v).tolist() for n,v in vals.items()} for k,vals in stats.items()})}


def _episode_video_frames(path, start_s, n, fps, threads=1):
    """Yield (k, rgb) for the n frames of one episode, decoded in order from start_s.

    Each frame must sit at start_s + k/fps (half-frame tolerance), so a missing,
    duplicated or shifted frame fails instead of being skipped.
    """
    import av
    tol = 0.5 / fps
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = max(1, int(threads))
        tb = stream.time_base
        container.seek(max(0, int(start_s / tb)), stream=stream, backward=True, any_frame=False)
        k = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError('Decoded video frame has no timestamp')
            t = float(frame.pts * tb)
            if t < start_s - tol:
                continue
            if k == n:
                return
            if abs(t - (start_s + k / fps)) > tol:
                raise ValueError(f'frame {k} decoded at {t:.4f} s, expected {start_s + k / fps:.4f} s')
            yield k, frame.to_ndarray(format='rgb24')
            k += 1


def validate_dataset(root, *, manifest=None, tolerances=None, decode_images=True, decode_threads=1):
    """Fully read the official dataset and compare every numeric row to sidecars.

    Every video frame is decoded once, in order, per episode and camera (count,
    timestamp and shape checked). The official reader (`dataset[i]`, timestamp
    lookup) is exercised on the first, middle and last frame of each episode and
    must return exactly the sequentially decoded pixels. Numeric rows come from
    the same parquet rows the official reader uses.

    Returns independent L2 facts, not a precomputed pass token. Expected sidecars
    are included in immutable artifact provenance by the pipeline.
    """
    Dataset = require_lerobot()
    root = Path(root)
    m = manifest or read_dataset_manifest(root)
    # The pinned reader globs */*.parquet, so '._' files (AppleDouble companions copied from an exFAT/FAT volume,
    # or anything else with that name) would be read as data. Content digests skip genuine companions.
    stray = sorted(str(p.relative_to(root)) for p in root.rglob('._*') if p.is_file())
    if stray:
        return {'ok': False, 'errors': {'readable': [f"'._' files inside the dataset (copied from an exFAT/FAT volume?), "
                                                     f"which the SDK reader would take for data: {stray[:3]}"]},
                'frames_checked': 0, 'episodes': 0, 'frames': 0, 'images_decoded': False}
    ds = Dataset(repo_id=m['repo_id'], root=root, video_backend='pyav')
    errors = {k: [] for k in ('finalized', 'readable', 'features', 'stats', 'roundtrip', 'manifest')}
    eps = m.get('episodes', [])
    if not m.get('finalized'):
        errors['finalized'].append('Missing explicit finalized record')
    if len(eps) != ds.num_episodes or [e['episode_index'] for e in eps] != list(range(ds.num_episodes)):
        errors['manifest'].append('Episode lineage is incomplete or reordered')
    if len({e['segment_id'] for e in eps}) != len(eps):
        errors['manifest'].append('Duplicate segment IDs')
    if m.get('lerobot_commit') != LEROBOT_COMMIT:
        errors['manifest'].append('SDK commit differs from the pinned interface')
    if sum(e['length'] for e in eps) != len(ds):
        errors['readable'].append('Frame count differs from manifest')
    expected = m.get('features', {})
    for key, f in expected.items():
        actual = ds.features.get(key)
        if actual is None or actual.get('dtype') != f['dtype'] or list(actual['shape']) != list(f['shape']) or actual.get('names') != f.get('names'):
            errors['features'].append(f'Feature contract differs: {key}')
    if ds.fps != m.get('fps'):
        errors['features'].append('FPS differs from manifest')
    stats = ds.meta.stats or {}
    for key in ('observation.state', 'action'):
        ss = stats.get(key, {})
        if not all(k in ss for k in ('mean', 'std', 'min', 'max', 'q01', 'q99')):
            errors['stats'].append(f'Missing global statistics: {key}')
        elif any(not np.all(np.isfinite(v)) for v in ss.values()):
            errors['stats'].append(f'Nonfinite statistics: {key}')
        elif int(np.asarray(ss['count']).reshape(-1)[0]) != len(ds):
            errors['stats'].append(f'Statistics count differs: {key}')
    scope = m.get('statistics', {})
    if scope.get('scope') != 'all_episodes' or scope.get('episodes') != list(range(ds.num_episodes)) or scope.get('frames') != len(ds):
        errors['stats'].append('Statistics scope is not this complete artifact')
    if scope.get('stats_fingerprint') != fingerprint({k: {n: np.asarray(v).tolist() for n,v in vals.items()} for k,vals in stats.items()}):
        errors['stats'].append('Statistics changed since the global computation')
    tol = tolerances or {'position_m': 1e-4, 'rot6d': 1e-4, 'gripper_m': 1e-4}
    atol_hand = np.array([tol['position_m']]*3 + [tol['rot6d']]*6 + [tol['gripper_m']])
    cursor, checked, decoded, sampled_rows = 0, 0, 0, 0
    image_keys = [k for k, f in expected.items() if f['dtype'] in ('video', 'image')]
    video_keys = [k for k in image_keys if expected[k]['dtype'] == 'video']
    still_keys = [k for k in image_keys if expected[k]['dtype'] == 'image']
    for ep in eps:
        if ep.get('l1_verdict') not in ('pass', 'warn') or not ep.get('l1_rule_version'):
            errors['manifest'].append(f"Missing L1 release evidence: {ep['segment_id']}")
        try:
            candidate = (root / ep['segment_path']).resolve()
            if not candidate.is_relative_to(root.resolve()):
                raise ValueError('Sidecar path leaves the dataset')
            seg = read_segment(root / ep['segment_path'])
            if seg.segment_id != ep['segment_id'] or len(seg.t_ns) != ep['length']:
                raise ValueError('Sidecar identity/length differs')
        except Exception as e:
            errors['roundtrip'].append(str(e))
            cursor += ep['length']
            continue
        atol = np.tile(atol_hand, len(seg.hands))
        refs = seg.frames('image_ref')
        n = len(seg.t_ns)
        sample_ks = sorted({0, n // 2, n - 1}) if n else []
        sequential = {}
        if decode_images and video_keys:
            try:
                meta_ep = ds.meta.episodes[ep['episode_index']]
                if int(meta_ep['dataset_from_index']) != cursor or int(meta_ep['length']) != n:
                    raise ValueError('episode index range differs from the manifest')
                for key in video_keys:
                    h, w, c = expected[key]['shape']
                    got = 0
                    for k, frame in _episode_video_frames(root / ds.meta.get_video_file_path(ep['episode_index'], key),
                                                          float(meta_ep[f'videos/{key}/from_timestamp']), n, ds.fps,
                                                          decode_threads):
                        if frame.shape != (h, w, c):
                            raise ValueError(f'invalid decoded image {key}: {frame.shape}')
                        if k in sample_ks:
                            sequential[key, k] = frame
                        got += 1
                    if got != n:
                        raise ValueError(f'{key}: decoded {got} of {n} frames')
                    decoded += got
            except Exception as e:
                errors['readable'].append(f'{ep["segment_id"]}: video decode: {e}')
        for k in range(n):
            try:
                row = ds.hf_dataset[cursor + k] if (video_keys or not decode_images) else ds[cursor + k]
                if int(_array(row['episode_index']).reshape(-1)[0]) != ep['episode_index']:
                    raise ValueError('Episode ordering differs')
                if int(_array(row['frame_index']).reshape(-1)[0]) != k:
                    raise ValueError('Frame ordering differs')
                if abs(float(_array(row['timestamp']).reshape(-1)[0]) - k/seg.fps) > 1e-4:
                    raise ValueError('Dataset frame timestamp differs')
                for key, exp in (('observation.state', seg.state[k]), ('action', seg.action[k])):
                    val = _array(row[key])
                    if val.shape != atol.shape or not np.all(np.isfinite(val)) or np.any(np.abs(val-exp) > atol):
                        errors['roundtrip'].append(f'{ep["segment_id"]}:{k}:{key} differs')
                if not np.array_equal(_array(row['source.frame_index']).reshape(-1).astype(np.int64), refs[k]):
                    errors['roundtrip'].append(f'{ep["segment_id"]}:{k}:source.frame_index differs')
                if int(_array(row['source.timestamp_ns']).reshape(-1)[0]) != int(seg.t_ns[k]):
                    errors['roundtrip'].append(f'{ep["segment_id"]}:{k}:source.timestamp_ns differs')
                if decode_images and still_keys:
                    for key in still_keys:
                        a = _array(row[key])
                        h, w, c = expected[key]['shape']
                        if a.shape not in ((c, h, w), (h, w, c)) or not np.all(np.isfinite(a)):
                            raise ValueError(f'Invalid decoded image {key}: {a.shape}')
                checked += 1
            except Exception as e:
                errors['readable'].append(f'{cursor+k}: {e}')
            # Bound error output without skipping the rest of the readback.
            for key in errors:
                if len(errors[key]) > 20:
                    errors[key] = errors[key][:20]
        if decode_images and video_keys:
            for k in sample_ks:
                try:
                    row = ds[cursor + k]  # official reader: timestamp lookup and decode
                    for key in image_keys:
                        a = _array(row[key])
                        h, w, c = expected[key]['shape']
                        if a.shape not in ((c, h, w), (h, w, c)) or not np.all(np.isfinite(a)):
                            raise ValueError(f'Invalid decoded image {key}: {a.shape}')
                        if key in video_keys:
                            ref = sequential.get((key, k))
                            if ref is None:
                                raise ValueError(f'{key}: no sequentially decoded frame to compare')
                            ref = np.transpose(ref, (2, 0, 1)) if a.shape == (c, h, w) else ref
                            if not np.array_equal(a.astype(np.float32), ref.astype(np.float32) / 255):
                                raise ValueError(f'{key}: official reader frame differs from the sequential decode')
                    sampled_rows += 1
                except Exception as e:
                    errors['readable'].append(f'{ep["segment_id"]}:{k}: official reader: {e}')
            for key in errors:
                if len(errors[key]) > 20:
                    errors[key] = errors[key][:20]
        cursor += n
    return {'ok': not any(errors.values()), 'errors': errors, 'frames_checked': checked,
            'episodes': ds.num_episodes, 'frames': len(ds), 'images_decoded': bool(decode_images),
            'video_frames_decoded': decoded, 'official_reader_rows': sampled_rows,
            'image_method': ('sequential decode of every frame per episode and camera; official reader on first/middle/last '
                             'frames must match exactly' if decode_images and video_keys else
                             'official reader on every row' if decode_images else 'not decoded')}


def write_shard(segments, frame_sources, out_dir, *, repo_id, config=None, l1_verdicts=None):
    """Write a finalized shard and return its persisted lineage manifest.

    frame_sources is a segment_id -> FrameSource mapping or callable(segment). With several hands
    each value is a hand -> FrameSource mapping (one wrist camera per hand).
    config.provenance accepts the pipeline's exact five provenance fields.
    """
    Dataset = require_lerobot()
    cfg = config or {}
    segments = list(segments)
    if not segments or len({s.segment_id for s in segments}) != len(segments):
        raise ValueError('A shard needs nonempty, unique segments')
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+', s.segment_id) for s in segments):
        raise ValueError('Segment IDs may contain only letters, digits, underscores and hyphens')
    fps = segments[0].fps
    if not float(fps).is_integer() or any(s.fps != fps for s in segments):
        raise ValueError('Pinned writer requires one integer FPS for all segments')
    from ..qc.runner import evaluate_object
    qc_cfg = cfg.get('qc_config')
    verdicts = {}
    for seg in segments:
        v = evaluate_object(seg, 'L1', qc_cfg)
        if l1_verdicts is not None:
            supplied = l1_verdicts.get(seg.segment_id, {})
            if supplied.get('verdict') not in ('pass', 'warn') or supplied.get('rule_version') != v['rule_version']:
                raise ValueError(f'L1 release is missing or uses stale rules for {seg.segment_id}')
        if not isinstance(v, dict) or v.get('verdict') not in ('pass', 'warn') or not v.get('rule_version'):
            raise ValueError(f'L1 has not released {seg.segment_id}')
        verdicts[seg.segment_id] = v
    # Serialize only after checking the exact same limits used by the supplied QC.
    from ..qc.core import load_thresholds
    qc = load_thresholds(qc_cfg) if qc_cfg is None or isinstance(qc_cfg, (str, Path)) else qc_cfg
    limits = limits_from_config(qc)
    hands = segments[0].hands
    if any(s.hands != hands for s in segments):
        raise ValueError('All segments of a shard must use the same hands in the same order')
    features, image_keys, size = features_for(cfg, hands)
    out_dir = Path(out_dir).resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    p = _provenance(cfg, repo_id, 'write', fingerprint([(s.segment_id, s.versions) for s in segments]))
    with staging(str(out_dir)) as tmp, ExitStack() as resources:
        # SDK create requires a nonexisting root; staging owns the parent.
        work = Path(tmp) / 'dataset'
        options = cfg.get('lerobot', {})
        kwargs = {k: options[k] for k in ('image_writer_threads', 'image_writer_processes', 'encoder_threads', 'streaming_encoding') if k in options}
        if options.get('rgb_encoder'):
            from lerobot.configs import RGBEncoderConfig
            kwargs['rgb_encoder'] = RGBEncoderConfig(**options['rgb_encoder'])
        ds = Dataset.create(repo_id=repo_id, fps=int(fps), features=features, root=work,
                            robot_type=options.get('robot_type', 'umi_tcp'), use_videos=True, video_backend='pyav', **kwargs)
        resources.callback(_close_writer, ds)
        episodes = []
        for index, seg in enumerate(segments):
            source = frame_sources(seg) if callable(frame_sources) else frame_sources[seg.segment_id]
            if not isinstance(source, dict):
                if len(hands) != 1:
                    raise ValueError(f'{seg.segment_id}: several hands need a hand -> FrameSource mapping')
                source = {hands[0]: source}
            if set(source) != set(hands):
                raise ValueError(f'{seg.segment_id}: frame sources {sorted(source)} do not match hands {hands}')
            refs = seg.frames('image_ref')
            frames = {h: iter(source[h].frames(refs[:, j], size)) for j, h in enumerate(hands)}
            for k in range(len(seg.t_ns)):
                row = {'observation.state': np.asarray(seg.state[k], np.float32),
                       'action': np.asarray(seg.action[k], np.float32),
                       'source.frame_index': np.asarray(refs[k], np.int64),
                       'source.timestamp_ns': np.asarray([seg.t_ns[k]], np.int64), 'task': seg.task}
                for h in hands:
                    try:
                        rgb = np.asarray(next(frames[h]))
                    except StopIteration as e:
                        raise ValueError(f'FrameSource exhausted at {seg.segment_id}:{h}:{k}') from e
                    if rgb.dtype != np.uint8 or rgb.shape != (size[1], size[0], 3):
                        raise ValueError(f'FrameSource must return RGB uint8 HWC, got {rgb.dtype}/{rgb.shape}')
                    row[image_keys[h]] = rgb
                ds.add_frame(row)
            for h in hands:
                try:
                    next(frames[h])
                except StopIteration:
                    pass
                else:
                    raise ValueError(f'FrameSource returned extra frames for {h}')
            ds.save_episode()
            rel = f'_umi/segments/{seg.segment_id}'
            write_segment(seg, str(work / rel), **limits)
            v = verdicts[seg.segment_id]
            episodes.append({'segment_id': seg.segment_id, 'episode_index': index, 'length': len(seg.t_ns),
                             'segment_path': rel, 'source': seg.source, 'versions': seg.versions,
                             'l1_verdict': v['verdict'], 'l1_rule_version': v['rule_version']})
        ds.finalize()
        stats = recompute_stats(Dataset(repo_id=repo_id, root=work, video_backend='pyav'), skip_images=bool(options.get('skip_image_quantiles', False)))
        m = {'schema_version': 'umi-shard-0.4', 'repo_id': repo_id, 'root': str(out_dir), 'fps': fps,
             'lerobot_commit': LEROBOT_COMMIT, 'features': features, 'episodes': episodes, 'statistics': stats, 'finalized': True}
        _json(work / MANIFEST, m)
        m['validation'] = validate_dataset(work, manifest=m)
        if not m['validation']['ok']:
            raise ValueError(f'Shard readback failed: {m["validation"]["errors"]}')
        _json(work / MANIFEST, m)
        write_provenance(str(work), **p)
        publish(str(work), str(out_dir))
    return read_dataset_manifest(out_dir)
