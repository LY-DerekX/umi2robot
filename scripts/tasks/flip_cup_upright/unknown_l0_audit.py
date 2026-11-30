"""Verify the L0 outcome of every flip_cup_upright recording whose device model is not proven.

Usage: python scripts/tasks/flip_cup_upright/unknown_l0_audit.py <task run> [--out-dir DIR]
The task run holds the `unverified` branch run (see configs/tasks/flip_cup_upright/README.md).
Writes l0_recordings.jsonl and input_quality.json into the branch run unless --out-dir is given.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

project = Path(__file__).resolve().parents[3]
task = project / 'configs/tasks/flip_cup_upright'
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument('run', type=Path, help='Task run directory containing the unverified branch run')
parser.add_argument('--out-dir', type=Path, help='Where to write the audit (default: <run>/unverified)')
args = parser.parse_args()
run = args.run.resolve()
root = run / 'unverified'
out_dir = (args.out_dir or root).resolve()
raw_root = project / 'RealOmni UMI data'
precandidates = [json.loads(line) for line in (task / 'candidates.jsonl').read_text().splitlines()]
preflight = {v['source_path']: v for v in precandidates if v['visual_label'] == 'confirmed_multi_only' and v['assessment'].startswith('device_version_unknown_')}
with (task / 'unverified.csv').open() as f:
    manifest = {v['path']: v for v in csv.DictReader(f)}
statuses = json.loads((root / 'recordings.json').read_text())
assert len(statuses) == len(manifest) == len(preflight) == 401 and set(manifest) == set(preflight)
decisions, verdicts, gates, insufficient, failed, scenes, identities, states = (Counter() for _ in range(8))
checks = defaultdict(Counter)
output_rows = []
seen_files = set()
for status in statuses:
    rid = status['recording_id']
    source = Path(status['source_file'])
    rel = str(source.relative_to(raw_root))
    assert rel in manifest and rel not in seen_files
    seen_files.add(rel)
    candidate = preflight[rel]
    size = source.stat().st_size
    assert size == int(manifest[rel]['size_bytes']) == candidate['size_bytes']
    sha = hashlib.sha256()
    pipeline_fp = hashlib.sha256(f'\0{size}\0'.encode())
    with source.open('rb') as f:
        for chunk in iter(lambda:f.read(1 << 20), b''):
            sha.update(chunk)
            pipeline_fp.update(chunk)
    digest = sha.hexdigest()
    assert digest == manifest[rel]['sha256'] == candidate['source_sha256']
    assert pipeline_fp.hexdigest()[:20] == status['source_fp']
    qp = root / 'qc/L0' / rid / 'qc.json'
    normalized_path = root / 'normalized' / rid
    meta = json.loads((normalized_path / 'meta.json').read_text())
    assert meta['recording_id'] == rid
    assert meta['meta']['source_fp'] == status['source_fp']
    assert meta['meta']['relative_path'] == rel
    assert not candidate['manifest_hits'] and not candidate['old_merged_episodes']
    qc = json.loads(qp.read_text())
    assert qc == status['l0']
    states[status['status']] += 1
    decisions[qc['decision']] += 1
    verdicts[qc['verdict']] += 1
    for group in ['missing','insufficient','blocking','fixable']:
        gates.update(qc[group])
    insufficient.update(qc['insufficient'])
    failed.update(qc['blocking'])
    per_result = {v['id']:v for v in qc['results']}
    for name, value in per_result.items():
        checks[name][value['status']] += 1
    scenes[candidate['scene']] += 1
    identities[candidate['assessment']] += 1
    output_rows.append(dict(recording_id=rid, source_path=rel, raw_bytes=size,
        source_sha256=digest, source_fp=status['source_fp'], visual_label=candidate['visual_label'],
        identity_assessment=candidate['assessment'], device_full_scan=candidate['device_full_scan'],
        ordered_camera_sha256=candidate['ordered_camera_sha256'],
        cameras_explicit_label_sets=candidate['cameras_explicit_label_sets'],
        exact_pair_seen_in_explicit_labels=candidate['exact_pair_seen_in_explicit_labels'],
        known_recovered_v3_pair_witness=candidate['known_recovered_v3_pair_witness'],
        extract_status=status['status'], l0_decision=qc['decision'], l0_verdict=qc['verdict'],
        l0_gate_reasons={group:qc[group] for group in ['missing','insufficient','blocking','fixable'] if qc[group]},
        l0_checks={name:v['status'] for name,v in per_result.items()}, l0_report=str(qp.relative_to(run))))
assert seen_files == set(manifest)
assert sum(decisions.values()) == 401 and decisions['release'] == 0
assert len({x['recording_id'] for x in output_rows}) == 401
summary = dict(
    scope='Visually confirmed bimanual flip_cup_upright recordings without a proven device/profile match',
    raw_recordings=len(output_rows), source_sha256_verified=len(output_rows),
    raw_bytes=sum(x['raw_bytes'] for x in output_rows),
    individual_l0_reports_verified=len(output_rows), by_scene=dict(scenes), device_evidence=dict(identities),
    extraction_status=dict(states), l0_decisions=dict(decisions), l0_verdicts=dict(verdicts),
    gating_reason_counts=dict(gates), insufficient_reason_counts=dict(insufficient), blocking_reason_counts=dict(failed),
    per_check_status_counts={k:dict(v) for k,v in checks.items()},
    downstream_released_episode_count=0,
    scope_note='Generic source profile does not establish the device model, pose unit or clock semantics. Per-check diagnostics, including camera calibration, follow raw RGB L0 policy. Held and rejected recordings do not enter the training dataset.',
    reports='l0_recordings.jsonl', pipeline_summary='summary.json',
)
out_dir.mkdir(parents=True, exist_ok=True)
with (out_dir / 'l0_recordings.jsonl').open('w') as out:
    for item in sorted(output_rows, key=lambda x:x['source_path']):
        out.write(json.dumps(item, ensure_ascii=False) + '\n')
(out_dir / 'input_quality.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(summary, ensure_ascii=False, indent=2))
