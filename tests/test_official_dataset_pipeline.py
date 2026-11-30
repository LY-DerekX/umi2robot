"""Real pinned-SDK integration, including videos. No fake LeRobot writer."""
import copy
import json
import numpy as np
import pytest

from umi2robot.adapters.base import FrameSource
from umi2robot.schema.segment import AlignedSegment
from umi2robot.convert.writer import write_shard, read_dataset_manifest, validate_dataset, require_lerobot
from umi2robot.convert.merge import merge_shards, derive_subset
from umi2robot.qc.core import load_thresholds
from umi2robot.qc.runner import evaluate_object


def sdk_or_skip():
    try:
        return require_lerobot()
    except RuntimeError as e:
        pytest.skip(str(e))


class Frames(FrameSource):
    def frames(self, frame_index, size):
        for k in frame_index:
            a = np.zeros((size[1],size[0],3),np.uint8)
            a[...,0] = 40 + int(k)*30
            a[...,1] = 20
            yield a


def segment(sid, shift=0):
    n = 4
    s = np.zeros((n,10),np.float64)
    s[:,0] = shift + np.arange(n)*.01
    s[:,3] = s[:,7] = 1
    s[:,-1] = .02
    return AlignedSegment(sid,np.arange(n,dtype=np.int64)*100_000_000,10,s,s.copy(),
                          np.arange(n,dtype=np.int64),np.zeros(n,np.int64),np.zeros(n,np.int64),np.zeros(n,np.int64),'move',
                          {'recording_id':sid,'source_file':sid+'.mcap','hand':'right','t_start_ns':0,'t_end_ns':400_000_000},
                          {k:'test1' for k in ('adapter','prepare','view','tcp_model','correction')})


def cfg():
    q = load_thresholds()
    q['thresholds']['L1']['min_length']['seconds'] = 0
    return {'image':{'size':[64,48]},'qc_config':q,
            'lerobot':{'rgb_encoder':{'vcodec':'h264','crf':18},'encoder_threads':1}}


def test_real_sdk_write_merge_subset_and_corruption(tmp_path):
    sdk_or_skip()
    a,b = segment('a'),segment('b',.5)
    ma = write_shard([a],{'a':Frames()},tmp_path/'a',repo_id='test/a',config=cfg())
    mb = write_shard([b],{'b':Frames()},tmp_path/'b',repo_id='test/b',config=cfg())
    assert ma['validation']['frames_checked'] == 4
    merged = merge_shards([ma,mb],tmp_path/'merged',repo_id='test/merged')
    assert [x['segment_id'] for x in merged['episodes']] == ['a','b']
    assert merged['validation']['frames_checked'] == 8
    assert evaluate_object(merged,'L2')['verdict'] == 'pass'
    subset = derive_subset(tmp_path/'merged',[1],tmp_path/'subset',repo_id='test/subset')
    assert subset['parent_episodes'] == [1]
    assert subset['episodes'][0]['segment_id'] == 'b'
    assert subset['statistics']['frames'] == 4
    Dataset = require_lerobot()
    ds = Dataset(repo_id='test/subset',root=tmp_path/'subset',video_backend='pyav')
    assert float(ds[0]['observation.state'][0]) == pytest.approx(.5)
    red = [float(ds[i]['observation.images.wrist'][0].mean()) for i in range(4)]
    assert np.all(np.diff(red)>0)  # actual decoded video order, not merely sidecar indices
    # Merely retaining an old success token must not pass a new check.
    p = tmp_path/'subset'/'_umi2robot.json'
    m = json.loads(p.read_text()); m['episodes'][0]['segment_id'] = 'wrong'; p.write_text(json.dumps(m))
    assert not validate_dataset(tmp_path/'subset')['ok']


def test_writer_holds_unreleased_or_malformed_segments(tmp_path):
    sdk_or_skip()
    s = segment('x')
    with pytest.raises(ValueError,match='L1'):
        write_shard([s],{'x':Frames()},tmp_path/'no',repo_id='test/no',config=cfg(),l1_verdicts={'x':{'verdict':'incomplete'}})
    assert not (tmp_path/'no').exists()


def test_interrupted_real_writer_never_publishes_partial_video(tmp_path):
    sdk_or_skip()
    s=segment('interrupted')
    class Broken(Frames):
        def frames(self, frame_index, size):
            yield next(super().frames(frame_index,size))
            raise RuntimeError('injected decoder interruption')
    with pytest.raises(RuntimeError,match='injected'):
        write_shard([s],{'interrupted':Broken()},tmp_path/'partial',repo_id='test/partial',config=cfg())
    assert not (tmp_path/'partial').exists()
    assert not list(tmp_path.glob('partial.tmp-*'))


def test_readback_decodes_every_video_frame_and_matches_the_official_reader(tmp_path):
    sdk_or_skip()
    a = segment('a')
    m = write_shard([a], {'a': Frames()}, tmp_path/'a', repo_id='test/a', config=cfg())
    v = m['validation']
    assert v['ok'] and v['video_frames_decoded'] == 4 and v['official_reader_rows'] == 3
    assert v['image_method'].startswith('sequential decode of every frame')
    # A video that loses its tail must fail the readback, not pass on sampled rows.
    video = next((tmp_path/'a').glob('videos/**/*.mp4'))
    data = video.read_bytes()
    video.write_bytes(data[:len(data)//2])
    broken = validate_dataset(tmp_path/'a')
    assert not broken['ok']
    assert any('video decode' in e or 'official reader' in e for e in broken['errors']['readable'])


def test_training_cache_from_sequential_decode_equals_per_row_reads(tmp_path):
    sdk_or_skip()
    import cv2
    from umi2robot.training.data import prepare_cache
    a, b = segment('a'), segment('b', .5)
    ma = write_shard([a], {'a': Frames()}, tmp_path/'a', repo_id='test/a', config=cfg())
    mb = write_shard([b], {'b': Frames()}, tmp_path/'b', repo_id='test/b', config=cfg())
    merge_shards([ma, mb], tmp_path/'merged', repo_id='test/merged')
    cache = prepare_cache(tmp_path/'merged', 'test/merged', tmp_path/'cache', image_size=(16, 12))
    Dataset = require_lerobot()
    ds = Dataset(repo_id='test/merged', root=tmp_path/'merged', video_backend='pyav')
    for r in cache['episodes']:
        images = np.load(r['path'] + '/image.npy'); state = np.load(r['path'] + '/state.npy')
        start = int(ds.meta.episodes[r['episode']]['dataset_from_index'])
        for j in range(r['length']):
            row = ds[start + j]
            assert np.array_equal(state[j], np.asarray(row['observation.state'], np.float32))
            im = np.clip(np.rint(np.asarray(row['observation.images.wrist']).transpose(1, 2, 0) * 255), 0, 255).astype(np.uint8)
            assert np.array_equal(images[j, 0], cv2.resize(im, (16, 12), interpolation=cv2.INTER_AREA))
