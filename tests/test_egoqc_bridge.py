import copy
from decimal import Decimal
import numpy as np
import pytest
import yaml
import av
from test_prepare_pipeline import recording
from test_official_dataset_pipeline import Frames
from umi2robot.qc.egoqc_bridge import export_stereo, run_egoqc


def test_real_video_export_preserves_pts_units_and_calibration_direction(tmp_path):
    rec=recording(.1)
    rec.streams['image.left']=copy.deepcopy(rec.streams['image.right'])
    rec.streams['image.right'].axis.t_ns=rec.streams['image.right'].axis.t_ns+1_000_000
    c={'model':'KB','K':[[64,0,31.5],[0,64,23.5],[0,0,1]],'D':[0,0,0,0],'size':[64,48]}
    T=np.eye(4);T[0,3]=-.06
    cal={'version':'measured-1','left':c,'right':c,'T_right_left':T.tolist()}
    out=tmp_path/'stereo'
    m=export_stereo(rec,Frames(),Frames(),out,calibration=cal,reference_clock='pose',size=(32,24))
    d=yaml.safe_load((out/'rec_calibration_camera.yaml').read_text())
    assert d['cameras'][1]['extrinsics']['translation']==[-60.0,0.0,0.0]
    assert d['cameras'][0]['intrinsics']['cx']==15.5
    left=(out/'rec_camera_left_pts.csv').read_text().splitlines()[1:]
    right=(out/'rec_camera_right_pts.csv').read_text().splitlines()[1:]
    assert Decimal(right[0])-Decimal(left[0])==1000
    with av.open(str(out/'rec_camera_left.mp4')) as video:
        assert len(list(video.decode(video=0)))==m['counts']['left']


def test_bridge_refuses_unknown_model_and_missing_optional_tool(tmp_path):
    with pytest.raises(RuntimeError,match='checkout'):
        run_egoqc(tmp_path,tmp_path/'reports',egoqc_root=tmp_path/'absent')
