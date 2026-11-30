"""Run real checks with explicit stage policies; return JSON-ready verdicts."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from .core import StagePolicy, evaluate, load_thresholds


def detect_level(path: str) -> str:
    p = Path(path)
    if (p / 'meta' / 'info.json').exists():
        return 'L2'
    if (p / 'data.parquet').exists() and (p / 'meta.json').exists():
        return 'L1'
    if (p / 'meta.json').exists() or p.suffix.lower() == '.mcap':
        return 'L0'
    raise ValueError(f'Cannot infer QC level for {p}')


def evaluate_object(obj, level: str, config=None, **ctx) -> dict:
    cfg = load_thresholds(config) if isinstance(config, (str, Path)) or config is None else config
    if level not in ('L0', 'L1', 'L2'):
        raise ValueError(f'Unknown stage {level}')
    s = cfg['stages'][level]
    # Match load_policy's raw-file hash when given a file/default path.
    if isinstance(config, (str, Path)) or config is None:
        from .core import load_policy
        policy = load_policy(level, str(config) if config else None)
    else:
        digest = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]
        policy = StagePolicy(level, cfg['purpose'], frozenset(s['required']), frozenset(s.get('critical', [])),
                             frozenset(s.get('na_exempt', [])), frozenset(s.get('diagnostic', [])), f"{cfg['version']}+{digest}")
    if level == 'L0':
        from .checks.l0_raw import run as check
    elif level == 'L1':
        from .checks.l1_segment import run as check
    else:
        from .checks.l2_dataset import run as check
    results = check(obj, {**ctx, 'thresholds': cfg.get('thresholds', {})})
    verdict = evaluate(results, policy)
    return {**asdict(verdict), 'level': level, 'purpose': policy.purpose, 'results': [r.to_dict() for r in results]}


def run(path: str, out_dir: str, level: str | None = None, config=None, **ctx) -> str:
    level = level or detect_level(path)
    if level == 'L0':
        if Path(path).is_file():
            adapter = ctx.pop('adapter', None)
            if adapter is None:
                raise ValueError('Raw MCAP QC requires an explicitly configured adapter; use inspect first')
            from ..adapters.base import RecordingRef
            obj = adapter.normalize(RecordingRef(path, adapter.name))
        else:
            from ..schema.normalized import read_normalized
            obj = read_normalized(path)
    elif level == 'L1':
        from ..schema.segment import read_segment
        obj = read_segment(path)
    else:
        obj = path
    from .report import render
    return render(evaluate_object(obj, level, config, **ctx), out_dir)
