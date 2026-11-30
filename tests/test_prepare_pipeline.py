import copy
import numpy as np
import pytest

from umi2robot.configuration import config_path, read_yaml
from umi2robot.convert.prepare import prepare, map_clock, tcp_transforms
from umi2robot.convert.segment import usable_intervals
from umi2robot.convert.resample import make_grid, bracket
from umi2robot.schema.normalized import NormalizedRecording, TimeAxis, PoseStream, SignalStream, ImageStream
from umi2robot.qc.runner import evaluate_object


def recording(seconds=4):
    tp, tw = make_grid(0, int(seconds*1e9), 30), make_grid(0, int(seconds*1e9), 100)
    p = np.c_[tp/1e9*.01, np.zeros((len(tp), 2))]
    R = np.tile(np.eye(3), (len(tp), 1, 1))
    streams = {
        'pose.right': PoseStream(TimeAxis(tp, 'header', 'pose'), p, R, np.ones(len(tp), bool), 'camera', 'world'),
        'width.right': SignalStream(TimeAxis(tw+100_000_000, 'header', 'encoder'), .02+tw/1e9*.002, np.ones(len(tw), bool), 'm'),
        'image.right': ImageStream(TimeAxis(tp, 'exposure', 'pose'), np.arange(len(tp), dtype=np.int64), np.ones(len(tp), bool), {'type':'test'})}
    return NormalizedRecording('recording', streams, {'pose': {'description':'reference'}, 'encoder': {'to':'pose', 'offset_ns':-100_000_000, 'method':'measured'}},
        camera={'K':np.eye(3).tolist()}, tcp_model={'version':'tcp1','translation_m':[0,0,.1], 'rotation_xyzw':[0,0,0,1], 'width_coefficient':[.5,0,0]},
        meta={'source':'test','source_file':'test.mcap','device_version':'test1','task':'move','adapter_version':'test1',
              'session_key':'session1','session_method':'chunk','scene':'room','chunk':'chunk1','reference_clock':'pose'})


def config():
    return {'fps':30, 'clock':{'reference':'pose'}, 'segmentation':{'min_segment_s':.2,'reset_jump_m':.05},
            'view':{'action':'future_state','offset_frames':1,'latency_ms':0}}


def test_native_clock_alignment_width_tcp_and_future_target_are_correct():
    rec = recording()
    segs, report = prepare(rec, config())
    assert len(segs) == 1
    s = segs[0]
    assert len(s.t_ns) == 120
    assert np.allclose(s.state[:,0], s.t_ns/1e9*.01 + (.02+s.t_ns/1e9*.002)*.5)
    assert np.allclose(s.state[:,2], .1)
    assert np.allclose(s.action[:-1], s.state[1:])
    assert s.source['t_end_ns'] == 4_000_000_000
    assert np.all(s.width_span_ns <= 10_000_000)
    assert prepare(rec, config())[0][0].segment_id == s.segment_id
    assert report['reference_clock'] == 'pose'


def test_clock_epoch_precision_unknown_mapping_and_cycle():
    t = np.array([1_700_000_000_000_000_001, 1_700_000_000_000_000_002], np.int64)
    mapped = map_clock(t, 'a','b',{'a':{'to':'b','method':'measured','offset_ns':7}})
    assert np.array_equal(mapped,t+7)
    with pytest.raises(ValueError, match='No evidenced'):
        map_clock(t,'a','b',{'a':{}})
    with pytest.raises(ValueError, match='cycle'):
        map_clock(t,'a','z',{'a':{'to':'b','method':'m'},'b':{'to':'a','method':'m'}})


def test_bad_sample_and_explicit_subframe_interval_are_not_bridged():
    rec = recording(10)
    k = 150
    rec.streams['pose.right'].valid[k] = False
    rec.streams['pose.right'].pos[k] = np.nan
    rec.streams['pose.right'].rot[k] = np.nan
    segs, _ = prepare(rec, config())
    assert len(segs) == 2
    assert all(not(s.t_ns[0] < 5e9 < s.source['t_end_ns']) for s in segs)
    assert all(np.all(np.isfinite(s.state)) and np.all(np.isfinite(s.action)) for s in segs)
    rec = recording(10)
    rec.invalid_intervals = [{'stream':'pose.right','t0_ns':5_000_001_000,'t1_ns':5_000_002_000,'reason':'tracking reset'}]
    segs, _ = prepare(rec, config())
    assert len(segs) == 2
    assert segs[0].source['t_end_ns'] <= 5_000_001_000
    assert segs[1].t_ns[0] > 5_000_002_000


def test_command_target_is_not_replaced_by_next_measured_state():
    rec = recording()
    pose = copy.deepcopy(rec.streams['pose.right'])
    pose.reference = 'tcp'
    pose.pos[:,0] += .2
    rec.streams['target_pose.right'] = pose
    rec.streams['target_width.right'] = copy.deepcopy(rec.streams['width.right'])
    cfg = config()
    cfg['view'] = {'action':'command_target','command_offset_frames':0}
    segs, _ = prepare(rec, cfg)
    assert np.allclose(segs[0].action[:,0], pose.pos[:,0])
    assert not np.allclose(segs[0].action[:-1], segs[0].state[1:])
    assert segs[0].source['action_type'] == 'command_target'


def test_tcp_missing_width_rule_and_unknown_clock_fail_closed():
    with pytest.raises(ValueError, match='coefficients'):
        tcp_transforms({'translation_m':[0,0,0],'rotation_xyzw':[0,0,0,1],'width_dependent':True},[.01])
    rec = recording()
    rec.clocks['encoder'] = {'description':'unknown relationship'}
    assert evaluate_object(rec,'L0')['decision'] == 'hold'
    with pytest.raises(ValueError, match='No evidenced'):
        prepare(rec,config())


def test_closed_intervals_and_empty_brackets():
    assert usable_intervals(0,10,[(3,3),(6,8)]) == [(0,2),(4,5),(9,10)]
    assert not bracket(np.array([],np.int64),np.array([],bool),np.array([1],np.int64),10)[-1].any()


def test_l0_unknown_units_hold_without_declaring_source_corrupt():
    rec = recording()
    rec.streams['width.right'].unit = 'unknown'
    rec.streams['width.right'].valid[:] = False
    rec.streams['pose.right'].unit = 'unknown'
    rec.streams['pose.right'].valid[:] = False
    rec.meta['unresolved'] = ['width.right: signal unit unresolved', 'pose.right: position unit unresolved']
    result = evaluate_object(rec, 'L0')
    checks = {r['id']: r for r in result['results']}
    assert result['verdict'] == 'incomplete' and result['decision'] == 'hold'
    assert checks['l0_units']['status'] == 'insufficient'
    # A known non-metre width in a normalized record remains a definite failure.
    rec.streams['width.right'].unit = 'mm'
    assert {r['id']: r for r in evaluate_object(rec, 'L0')['results']}['l0_units']['status'] == 'fail'


@pytest.mark.parametrize('selection', ['metadata', 'source_config'])
def test_l0_selects_left_only_streams_and_camera(selection):
    rec = recording()
    rec.streams = {n.replace('.right','.left'): s for n,s in rec.streams.items()}
    rec.camera = {'left': rec.camera}
    ctx = {}
    if selection == 'metadata':
        rec.meta['hand'] = 'left'
    else:
        ctx['source_config'] = {'use_hands':['left']}
    result = evaluate_object(rec, 'L0', **ctx)
    checks = {r['id']: r for r in result['results']}
    assert checks['l0_topics']['status'] == 'pass'
    assert checks['l0_calibration']['status'] == 'pass'
    assert result['decision'] == 'release'


def test_l0_malformed_calibration_is_held_like_missing_and_reports_interval_distribution():
    # A declared but unusable camera matrix is not calibration evidence; it used to release with a warning.
    for camera, status in (({'K': np.eye(3).tolist()}, 'pass'),
                           ({'K': [[0., 0., 1.], [0., 1., 1.], [0., 0., 1.]]}, 'insufficient'),
                           ({}, 'insufficient')):
        rec = recording()
        rec.camera = camera
        result = evaluate_object(rec, 'L0')
        checks = {r['id']: r for r in result['results']}
        assert checks['l0_calibration']['status'] == status
        assert (result['decision'] == 'release') == (status == 'pass')
    facts = checks['l0_gaps']['facts']['image.right']
    assert facts['intervals_over_gap'] == 0 and facts['gap_ms'] == 50
    assert facts['median_interval_ms'] == pytest.approx(1000 / 30, abs=1e-3)
    assert facts['p99_interval_ms'] >= facts['median_interval_ms']


def jittered_recording(image_hz=30.0, jitter_ms=0.0, seconds=20, intervals_ns=None, drop=(), seed=0):
    """30 Hz pose, 50 Hz opening and an image clock with jitter, rate error or explicit intervals."""
    rng = np.random.default_rng(seed)
    t0 = 1_700_000_000_000_000_000
    tp = t0 + make_grid(0, int(seconds * 1e9), 30)
    tw = t0 + make_grid(0, int(seconds * 1e9), 50)
    if intervals_ns is None:
        n = int(seconds * image_hz)
        ti = t0 + np.rint(np.arange(n) * 1e9 / image_hz + rng.normal(0, jitter_ms * 1e6, n)).astype(np.int64)
    else:
        ti = t0 + np.r_[0, np.cumsum(intervals_ns)].astype(np.int64)
    ti = np.maximum.accumulate(ti)
    ti[1:] = np.maximum(ti[1:], ti[:-1] + 1)
    keep = np.setdiff1d(np.arange(len(ti)), np.asarray(drop, int))
    s = (tp - t0) / 1e9
    clock = lambda t: TimeAxis(np.asarray(t, np.int64), 'exposure', 'clk')
    streams = {
        'pose.right': PoseStream(clock(tp), np.c_[.1 * np.sin(s), .02 * s, np.full(len(s), .2)],
                                 np.tile(np.eye(3), (len(tp), 1, 1)), np.ones(len(tp), bool), 'tcp', 'world'),
        'width.right': SignalStream(clock(tw), .04 + .01 * np.sin((tw - t0) / 1e9), np.ones(len(tw), bool), 'm'),
        'image.right': ImageStream(clock(ti[keep]), keep.astype(np.int64), np.ones(len(keep), bool), {'type': 'test'})}
    meta = {'source': 'test', 'source_file': 'jitter.mcap', 'device_version': 'test1', 'task': 'move',
            'adapter_version': 'test1', 'session_key': 's', 'session_method': 'chunk', 'scene': '', 'chunk': 'c',
            'reference_clock': 'clk'}
    return NormalizedRecording('jitter', streams, {'clk': {'description': 'one declared clock'}}, meta=meta)


def shipped_convert():
    cfg = read_yaml(config_path('convert/default.yaml'))
    cfg['clock']['reference'] = 'clk'
    return cfg


@pytest.mark.parametrize('image_hz,jitter_ms', [(30, .1), (30, 1.), (29.9, 0.)])
def test_image_clock_jitter_or_rate_error_keeps_segments_with_shipped_config(image_hz, jitter_ms):
    # The image gap cut used to be 2 * 16.7 ms = 33.4 ms and ignored segmentation.gap_ms:
    # 0.1 ms timestamp jitter or a 29.9 Hz camera removed every segment.
    segs, _ = prepare(jittered_recording(image_hz, jitter_ms), shipped_convert())
    assert sum(len(s.t_ns) for s in segs) >= .95 * 20 * 30
    assert all(np.all(np.abs(s.image_offset_ns) <= 16_700_000) for s in segs)


def test_probe_image_interval_is_not_a_gap_but_dropped_frames_still_cut():
    # A 33.432 ms camera interval can occur on a nominal 30 Hz RealOmni stream.
    intervals = np.full(599, 33_333_333)
    intervals[::50] = 33_432_000
    segs, report = prepare(jittered_recording(intervals_ns=intervals), shipped_convert())
    assert sum(len(s.t_ns) for s in segs) >= .95 * 600
    assert not [c for c in report['cuts'] if c['stream'] == 'image.right']
    segs, report = prepare(jittered_recording(drop=(300, 301)), shipped_convert())   # a 100 ms hole
    assert [c for c in report['cuts'] if c['stream'] == 'image.right' and c['reason'] == 'sampling_gap']
    assert len(segs) == 2
    assert all(np.all(np.abs(s.image_offset_ns) <= 16_700_000) for s in segs)
