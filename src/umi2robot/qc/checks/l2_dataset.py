"""Run full official SDK readback and lineage/statistics checks."""
from __future__ import annotations
from ..core import CheckResult, PASS, FAIL, INSUFFICIENT, INFO, ERROR

GATE = ['l2_finalized', 'l2_readable', 'l2_features', 'l2_stats', 'l2_roundtrip', 'l2_manifest']


def run(root, ctx=None):
    from ...convert.writer import validate_dataset
    ctx = ctx or {}
    cfg = ctx.get('thresholds', {}).get('L2', ctx.get('thresholds', {}))
    try:
        v = validate_dataset(root['root'] if isinstance(root, dict) else root,
                             tolerances=cfg.get('roundtrip_tol'))
    except (ImportError, RuntimeError) as e:
        return [CheckResult(cid, INSUFFICIENT, str(e)) for cid in GATE]
    except Exception as e:
        return [CheckResult(cid, ERROR, f'{type(e).__name__}: {e}') for cid in GATE]
    results = []
    for cid in GATE:
        errors = v['errors'][cid[3:]]
        results.append(CheckResult(cid, FAIL if errors else PASS, '; '.join(errors) or 'Passed actual readback',
                                   facts={'frames_checked': v['frames_checked'], 'episodes': v['episodes']}))
    results.append(CheckResult('l2_visual', INFO, 'All video rows decoded; physical/image quality still needs scoped visual evidence'))
    return results
