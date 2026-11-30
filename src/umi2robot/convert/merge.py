"""Official SDK merge/subsetting with remapped lineage and recomputed statistics."""
from __future__ import annotations

import copy
from pathlib import Path
import shutil

from ..pipeline.state import digest_path, fingerprint, publish, staging, write_provenance
from .writer import (MANIFEST, _json, _provenance, read_dataset_manifest,
                     recompute_stats, require_lerobot, validate_dataset)


# Merging runs in the parent process after the workers finish, so readback can use several decoder threads.
MERGE_DECODE_THREADS = 8


def _copy_expected(root, episode, dst):
    rel = f'_umi/segments/{episode["segment_id"]}'
    shutil.copytree(Path(root) / episode['segment_path'], Path(dst) / rel)
    return rel


def merge_shards(shards, out_dir, *, repo_id, config=None):
    """Aggregate real SDK shards in supplied order; return episode/segment mapping."""
    Dataset = require_lerobot()
    from lerobot.datasets.aggregate import aggregate_datasets
    cfg = config or {}
    ms = [read_dataset_manifest(s['root'] if isinstance(s, dict) else s) for s in shards]
    if not ms:
        raise ValueError('No shards to merge')
    ids = [e['segment_id'] for m in ms for e in m['episodes']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate segment IDs across shards')
    for m in ms:
        v = validate_dataset(m['root'], decode_threads=MERGE_DECODE_THREADS)
        if not v['ok']:
            raise ValueError(f'Shard is not valid: {m["root"]}: {v["errors"]}')
    out_dir = Path(out_dir).resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    inp = fingerprint([(m['root'], digest_path(m['root'])) for m in ms])
    prov = _provenance(cfg, repo_id, 'merge', inp)
    with staging(str(out_dir)) as tmp:
        work = Path(tmp) / 'dataset'
        aggregate_datasets(repo_ids=[m['repo_id'] for m in ms], aggr_repo_id=repo_id,
                           roots=[Path(m['root']) for m in ms], aggr_root=work,
                           concatenate_videos=cfg.get('concatenate_videos', True),
                           concatenate_data=cfg.get('concatenate_data', True))
        episodes = []
        for m in ms:
            for e in m['episodes']:
                ep = copy.deepcopy(e)
                ep.update(shard_root=m['root'], shard_episode=e['episode_index'], episode_index=len(episodes))
                ep['segment_path'] = _copy_expected(m['root'], e, work)
                episodes.append(ep)
        ds = Dataset(repo_id=repo_id, root=work, video_backend='pyav')
        stats = recompute_stats(ds, skip_images=bool(cfg.get('skip_image_quantiles', False)))
        m = {**copy.deepcopy(ms[0]), 'schema_version': 'umi-merged-0.4', 'root': str(out_dir), 'repo_id': repo_id,
             'episodes': episodes, 'statistics': stats, 'parents': [{'root': x['root'], 'repo_id': x['repo_id']} for x in ms],
             'merged_version': fingerprint(inp, cfg, repo_id), 'finalized': True}
        m.pop('validation', None)
        _json(work / MANIFEST, m)
        m['validation'] = validate_dataset(work, manifest=m, decode_threads=MERGE_DECODE_THREADS)
        if not m['validation']['ok']:
            raise ValueError(f'Merged readback failed: {m["validation"]["errors"]}')
        _json(work / MANIFEST, m)
        write_provenance(str(work), **prov)
        publish(str(work), str(out_dir))
    return read_dataset_manifest(out_dir)


def derive_subset(dataset_root, episodes, out_dir, *, repo_id, config=None, provenance=None):
    """Create a real LeRobot subset. Statistics use exactly the selected episodes.

    For validation/test subsets the training pipeline must apply checkpoint
    statistics; these on-disk descriptive statistics are not fitted on test data
    by the training normalizer.
    """
    Dataset = require_lerobot()
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.aggregate import aggregate_datasets
    cfg = config or {}
    parent = read_dataset_manifest(dataset_root)
    n = len(parent['episodes'])
    keep = sorted(episodes)
    if not keep or len(set(keep)) != len(keep) or any(type(e) is not int or e < 0 or e >= n for e in keep):
        raise ValueError('Subset requires unique, valid episode indices')
    check = validate_dataset(dataset_root, decode_threads=MERGE_DECODE_THREADS)
    if not check['ok']:
        raise ValueError(f'Parent dataset is not valid: {check["errors"]}')
    out_dir = Path(out_dir).resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    prov = provenance or _provenance(cfg, repo_id, 'subset', fingerprint(digest_path(str(dataset_root)), keep))
    with staging(str(out_dir)) as tmp:
        work = Path(tmp) / 'dataset'
        drop = sorted(set(range(n)) - set(keep))
        if drop:
            ds = Dataset(repo_id=parent['repo_id'], root=Path(dataset_root), video_backend='pyav')
            delete_episodes(ds, drop, output_dir=work, repo_id=repo_id)
        else:
            aggregate_datasets([parent['repo_id']], repo_id, roots=[Path(dataset_root)], aggr_root=work)
        mapping = []
        for old in keep:
            e = copy.deepcopy(parent['episodes'][old])
            e.update(parent_episode=old, episode_index=len(mapping))
            e['segment_path'] = _copy_expected(dataset_root, e, work)
            mapping.append(e)
        stats = recompute_stats(Dataset(repo_id=repo_id, root=work, video_backend='pyav'))
        m = {**parent, 'schema_version': 'umi-subset-0.4', 'repo_id': repo_id, 'root': str(out_dir),
             'episodes': mapping, 'statistics': stats, 'parent_episodes': keep,
             'parent_root': str(Path(dataset_root).resolve()), 'subset_provenance': cfg.get('subset_provenance', {}),
             'merged_version': fingerprint(parent.get('merged_version'), keep, cfg), 'finalized': True}
        m.pop('validation', None)
        _json(work / MANIFEST, m)
        m['validation'] = validate_dataset(work, manifest=m, decode_threads=MERGE_DECODE_THREADS)
        if not m['validation']['ok']:
            raise ValueError(f'Subset readback failed: {m["validation"]["errors"]}')
        _json(work / MANIFEST, m)
        write_provenance(str(work), **prov)
        publish(str(work), str(out_dir))
    return read_dataset_manifest(out_dir)
