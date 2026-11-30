import csv
import json
from pathlib import Path

import pytest
import yaml

from umi2robot.cli import main
from umi2robot.configuration import config_path
from umi2robot.pipeline.jobs import run_experiment
from umi2robot.robot.quality import run_robot_qc
from test_bimanual import experiment


def test_release_and_screen_are_independent_and_report_is_bound(tmp_path, capsys):
    pytest.importorskip('lerobot')
    run = tmp_path / 'run'
    setup = config_path('robot_qc/bi_so101_pilot.yaml')
    rc = main(['run', '--config', str(experiment(tmp_path)), '--run', str(run), '--robot-qc-config', str(setup)])
    assert rc == 0, capsys.readouterr().err
    assert json.loads((run/'config.json').read_text())['robot_qc'] == {'config': str(setup.resolve())}
    report, = (run/'robot_qc').glob('*/summary.json')
    result = json.loads(report.read_text())
    assert json.loads((run/'summary.json').read_text())['status'] == 'released'
    assert result['dataset']['hands'] == ['left', 'right']
    detail, = [json.loads(line) for line in report.with_name('episodes.jsonl').read_text().splitlines()]
    with report.with_name('episodes.csv').open(encoding='utf-8-sig') as f:
        row, = list(csv.DictReader(f))
    assert row['left_table'] == row['right_table'] == row['inter_arm'] == 'pending'
    assert detail['actions_failing_kinematics_either_hand'] + detail['actions_within_kinematic_checks_all_hands'] == detail['frames']
    assert max(h['kinematics']['failed_frames'] for h in detail['hands'].values()) <= detail['actions_failing_kinematics_either_hand']
    assert run_robot_qc(run, setup)['output'] == str(report.parent)
    report.with_name('episodes.csv').write_text('changed')
    with pytest.raises(ValueError, match='changed content'):
        run_robot_qc(run, setup)


def configured_experiment(tmp_path):
    """Use an experiment-relative setup outside the repository config search path."""
    path = experiment(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    base = config_path('robot_qc/bi_so101_pilot.yaml').resolve()
    setup = yaml.safe_load(base.read_text())
    model_path = (base.parent / setup['robot_config']).resolve()
    model = yaml.safe_load(model_path.read_text())
    model['arm_config'] = str((model_path.parent / model['arm_config']).resolve())
    model['clearance_m'] = 0.015
    setup['robot_config'] = 'bi_so101.yaml'
    (tmp_path / 'bi_so101.yaml').write_text(yaml.safe_dump(model))
    comp = setup['tcp_comparison']
    comp['basis_file'] = str((base.parent / comp['basis_file']).resolve())
    # Give this model a deliberately tiny step limit to prove an unsuitable
    # trajectory can pass data QC and still be filtered out for physical replay.
    setup['joint_limits'] = {h: {'max_joint_step': 1e-8} for h in ('left', 'right')}
    (tmp_path / 'robot_setup.yaml').write_text(yaml.safe_dump(setup))
    cfg['robot_qc'] = {'config': 'robot_setup.yaml'}
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_configured_module_runs_from_saved_experiment_and_reuses_report(tmp_path, capsys):
    pytest.importorskip('lerobot')
    run = tmp_path / 'run'
    path = configured_experiment(tmp_path)
    validated = run_experiment(path, run_dir=run, until='validate')
    assert 'robot_qc' not in validated
    assert not list(run.glob('release/train_episodes_*.json'))
    assert not list(run.glob('robot_qc/*/summary.json'))

    result = run_experiment(run_dir=run)
    assert result['status'] == 'released'
    module = result['robot_qc']
    assert module == json.loads((run/'summary.json').read_text())['robot_qc']
    assert module['status'] == 'completed'
    assert module['config'] == str(tmp_path / 'robot_setup.yaml')
    report = run / module['report']
    assert report == Path(module['output']) / 'summary.json'
    record = json.loads(report.read_text())
    assert record['outcome']['kinematically_flagged_actions'] > 0
    assert record['dataset']['hands'] == ['left', 'right']
    assert record['dataset']['action_dim'] == 20
    assert record['dataset']['merged_digest'] == result['merged_digest']
    assert record['physical_review_candidates'] == []
    original_time = report.stat().st_mtime_ns

    assert main(['release', '--run', str(run)]) == 0, capsys.readouterr().err
    latest = json.loads((run/'summary.json').read_text())
    assert latest['robot_qc']['output'] == str(report.parent)
    assert report.stat().st_mtime_ns == original_time
    assert list(run.glob('robot_qc/*/summary.json')) == [report]

    # The setup inherits clearance from the two-arm model, so the effective
    # screening inputs can change while the top-level setup bytes stay the same.
    assert record['setup']['inter_arm_clearance_m'] == 0.015
    model_path = tmp_path / 'bi_so101.yaml'
    model = yaml.safe_load(model_path.read_text())
    model['clearance_m'] = 0.030
    model_path.write_text(yaml.safe_dump(model))
    updated = run_experiment(run_dir=run)
    assert updated['robot_qc']['status'] == 'completed'
    new_report = run / updated['robot_qc']['report']
    assert new_report != report
    revised = json.loads(new_report.read_text())
    assert revised['setup']['config_sha256'] == record['setup']['config_sha256']
    assert revised['setup']['inter_arm_clearance_m'] == 0.030
    assert revised['dataset']['merged_digest'] == updated['merged_digest'] == result['merged_digest']
    assert set(run.glob('robot_qc/*/summary.json')) == {report, new_report}
    assert report.stat().st_mtime_ns == original_time


def test_unreleased_data_does_not_trigger_configured_module(tmp_path):
    pytest.importorskip('lerobot')
    path = configured_experiment(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    l2 = cfg['qc']['stages']['L2']
    l2['required'].append('l2_visual')
    l2['diagnostic'].remove('l2_visual')
    path.write_text(yaml.safe_dump(cfg))
    run = tmp_path / 'blocked'
    result = run_experiment(path, run_dir=run)
    assert result['status'] == 'blocked'
    assert not list(run.glob('release/train_episodes_*.json'))
    assert not list(run.glob('robot_qc/*/summary.json'))
    stage = result['robot_qc']
    assert stage == json.loads((run/'summary.json').read_text())['robot_qc']
    assert stage['status'] == 'skipped'
    assert stage['reason'] == 'dataset_not_released'


def test_failed_robot_screen_retains_data_release_and_can_resume(tmp_path, monkeypatch, capsys):
    pytest.importorskip('lerobot')
    path = configured_experiment(tmp_path)
    run = tmp_path / 'run'

    def fail_screen(*args, **kwargs):
        raise RuntimeError('injected screening failure')

    with monkeypatch.context() as patch:
        patch.setattr('umi2robot.robot.quality._episode', fail_screen)
        assert main(['run', '--config', str(path), '--run', str(run)]) == 3, capsys.readouterr().err

    failed = json.loads((run/'summary.json').read_text())
    assert failed['status'] == 'released'
    assert failed['robot_qc']['status'] == 'failed'
    assert 'injected screening failure' in failed['robot_qc']['error']
    ticket, = run.glob('release/train_episodes_*.json')
    assert len(json.loads(ticket.read_text())['episodes']) == failed['episodes']
    assert not list(run.glob('robot_qc/*/summary.json'))

    assert main(['release', '--run', str(run)]) == 0, capsys.readouterr().err
    retried = json.loads((run/'summary.json').read_text())
    assert retried['merged_digest'] == failed['merged_digest']
    assert retried['robot_qc']['status'] == 'completed'
    report = run / retried['robot_qc']['report']
    assert json.loads(report.read_text())['dataset']['merged_digest'] == retried['merged_digest']
