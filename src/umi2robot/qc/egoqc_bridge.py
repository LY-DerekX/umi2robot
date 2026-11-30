"""Optional real EgoQC export/CLI bridge, limited to a calibrated stereo pair.

Upstream: https://github.com/KowalskiWang/EgoQC . This bridge preserves native
frame timestamps, exports KB calibration in the upstream millimetre convention,
and does not promote upstream diagnostics into physical-ground-truth evidence.
"""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import yaml

from ..convert.prepare import map_clock, unverified_clocks
from ..geometry.rotations import proper_rotation_mask
from .core import CheckResult, STATUSES, INSUFFICIENT


def _camera(c, size, name, R, t_m):
    if str(c.get('model','')).lower() not in ('kb','kannala-brandt','kannala_brandt','equidistant'):
        raise ValueError('EgoQC bridge requires an explicitly calibrated Kannala-Brandt camera')
    K, D = np.asarray(c['K'],float).copy(), np.asarray(c['D'],float)
    original = np.asarray(c['size'],float)  # width,height of this calibration
    if K.shape!=(3,3) or D.shape!=(4,) or original.shape!=(2,) or np.any(original<=0) or not np.all(np.isfinite(K)) or not np.all(np.isfinite(D)):
        raise ValueError('Invalid KB intrinsics/calibration resolution')
    if abs(K[0,1])>1e-12 or K[0,0]<=0 or K[1,1]<=0:
        raise ValueError('Upstream calibration layout requires positive focal lengths and zero skew')
    sx,sy = np.asarray(size)/original
    K[0,0]*=sx; K[1,1]*=sy
    # Pixel centres under resize: x' = scale*(x+.5)-.5.
    K[0,2]=(K[0,2]+.5)*sx-.5; K[1,2]=(K[1,2]+.5)*sy-.5
    return {'name':name, 'distortion_model':'KB','image_width':int(size[0]),'image_height':int(size[1]),
            'intrinsics':{'fx':float(K[0,0]),'fy':float(K[1,1]),'cx':float(K[0,2]),'cy':float(K[1,2])},
            'distortion':dict(zip(('k1','k2','k3','k4'),D.tolist(),strict=True)),
            'extrinsics':{'rotation':np.asarray(R).tolist(),'translation':(np.asarray(t_m)*1000).tolist()}}


def _export_video(source, indices, size, fps, path):
    try:
        import av
    except ImportError as e:
        raise RuntimeError('Stereo export requires PyAV (project core dependency)') from e
    count=0
    with av.open(str(path),'w') as container:
        stream=container.add_stream('libx264',rate=Fraction(str(fps)).limit_denominator(100000))
        stream.width,stream.height=int(size[0]),int(size[1]); stream.pix_fmt='yuv420p'
        stream.options={'crf':'18'}
        for pixels in source.frames(indices,tuple(size)):
            a=np.asarray(pixels)
            if a.dtype!=np.uint8 or a.shape!=(size[1],size[0],3):
                raise ValueError('FrameSource must emit RGB uint8 at the requested size')
            frame=av.VideoFrame.from_ndarray(a,format='rgb24')
            for packet in stream.encode(frame): container.mux(packet)
            count+=1
        for packet in stream.encode(): container.mux(packet)
    if count!=len(indices):
        raise ValueError('FrameSource output count does not match timestamp count')


def export_stereo(rec, left_source, right_source, out_dir, *, calibration, reference_clock,
                  left_stream='image.left', right_stream='image.right', size=None, fps=30, name='rec') -> dict:
    """Export one pair without resampling. Calibration uses metres, cam1=R*cam0+t.

    calibration={left:{model:'KB',K,D,size:[w,h]}, right:{...}, T_right_left:4x4,
    version:str}. Unknown clock relationships/calibration are rejected.
    """
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
        raise ValueError('Invalid recording name')
    if not calibration.get('version'):
        raise ValueError('Versioned calibration is required')
    T=np.asarray(calibration['T_right_left'],float)
    if T.shape!=(4,4) or not np.all(np.isfinite(T)) or not proper_rotation_mask(T[:3,:3]) or not np.allclose(T[3],[0,0,0,1]):
        raise ValueError('T_right_left must map left-camera coordinates into right-camera coordinates')
    if np.linalg.norm(T[:3,3])<=0:
        raise ValueError('Stereo pair needs a nonzero calibrated baseline in metres')
    streams=[rec.streams[left_stream],rec.streams[right_stream]]
    if any(s.axis.semantics in ('unknown','derived','frame_grid') for s in streams):
        raise ValueError('Stereo synchronization evidence requires known sensor timestamps')
    # Every hop to the reference clock counts, as in L0 and prepare.
    if any(getattr(s.axis,'source',{}).get('verified') is False or unverified_clocks(s.axis.clock,reference_clock,rec.clocks) for s in streams):
        raise ValueError('Stereo source timestamp/clock specification is unverified')
    output=Path(out_dir)
    if output.exists(): raise FileExistsError(output)
    output.mkdir(parents=True)
    cameras=[]; counts={}; origin=None
    try:
        for side,s,source in zip(('left','right'),streams,(left_source,right_source),strict=True):
            valid=np.asarray(s.valid,bool)
            if not valid.any(): raise ValueError(f'No valid {side} frames')
            t=map_clock(s.axis.t_ns,s.axis.clock,reference_clock,rec.clocks)[valid]
            current_size=tuple(size or calibration[side]['size'])
            if any(int(x)<=0 or int(x)%2 for x in current_size): raise ValueError('H264 export size must be positive and even')
            _export_video(source,s.frame_index[valid],current_size,fps,output/f'{name}_camera_{side}.mp4')
            with (output/f'{name}_camera_{side}_pts.csv').open('w',encoding='utf-8') as f:
                f.write('timestamp_us\n')
                for v in t: f.write(str(Decimal(int(v))/Decimal(1000))+'\n')
            cameras.append(_camera(calibration[side],current_size,side,np.eye(3) if side=='left' else T[:3,:3],
                                   np.zeros(3) if side=='left' else T[:3,3]))
            counts[side]=len(t)
        (output/f'{name}_calibration_camera.yaml').write_text(yaml.safe_dump({'cameras':cameras},sort_keys=False),encoding='utf-8')
        manifest={'recording_id':rec.recording_id,'calibration_version':calibration['version'],'reference_clock':reference_clock,
                  'extrinsic_direction':'right = R*left + t','input_translation_unit':'m','export_translation_unit':'mm',
                  'pts_unit':'us','counts':counts,'original_streams':{'left':left_stream,'right':right_stream},
                  'physical_accuracy':'not established by export'}
        (output/f'meta_{name}.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        (output/'_export_complete.json').write_text(json.dumps(manifest,ensure_ascii=False),encoding='utf-8')
        return manifest
    except Exception:
        shutil.rmtree(output)
        raise


def run_egoqc(input_dir, out_dir, *, egoqc_root, python=None, lang='zh', max_seconds=150,
              timeout_s=3600, self_calibration=False) -> dict:
    """Run the actual optional upstream CLI and translate its per-recording checks.

    No downloads/installations or shell interpolation. Caller supplies an installed
    checkout/runtime; errors identify the missing dependency or subprocess output.
    """
    cli=Path(egoqc_root).resolve()/'egoqc_cli.py'
    if not cli.is_file():
        raise RuntimeError('EgoQC checkout is missing egoqc_cli.py; install its documented optional environment and provide egoqc_root')
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('EgoQC requires ffmpeg on PATH')
    if lang not in ('zh','en') or max_seconds<=0 or timeout_s<=0:
        raise ValueError('Invalid EgoQC invocation options')
    out=Path(out_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    command=[str(python or sys.executable),str(cli),str(Path(input_dir).resolve()),'--out',str(out),'--lang',lang,'--max-seconds',str(max_seconds)]
    if not self_calibration: command.append('--no-selfcalib')
    result=subprocess.run(command,cwd=str(cli.parent),text=True,capture_output=True,timeout=timeout_s,check=False)
    (out/'egoqc.stdout.log').write_text(result.stdout,encoding='utf-8')
    (out/'egoqc.stderr.log').write_text(result.stderr,encoding='utf-8')
    if result.returncode:
        raise RuntimeError(f'EgoQC exited {result.returncode}; see {out / "egoqc.stderr.log"}: {result.stderr[-1000:]}')
    report_path=None
    for line in result.stdout.splitlines():
        try:
            event=json.loads(line)
            if event.get('done') and event.get('report'): report_path=Path(event['report'])
        except (ValueError,AttributeError): pass
    if report_path is None: raise RuntimeError('EgoQC produced no completed report event')
    report=report_path.with_name('report.json')
    raw=json.loads(report.read_text(encoding='utf-8'))
    checks=[]
    for i,recording in enumerate(raw.get('recordings',[])):
        for c in recording.get('checks',[]):
            status=c.get('status',INSUFFICIENT)
            if status not in STATUSES: status=INSUFFICIENT
            summary=c.get('summary','')
            if isinstance(summary,dict): summary=summary.get(lang,next(iter(summary.values()),''))
            checks.append(CheckResult(f'egoqc:{i}:{c.get("id","unknown")}',status,str(summary),
                                      facts={'recording':recording.get('id',str(i)),'upstream':c},
                                      correctable=bool(c.get('correctable',False))).to_dict())
    if not checks: raise RuntimeError('Completed EgoQC report contains no checks')
    return {'report_html':str(report_path),'report_json':str(report),'results':checks,
            'upstream_verdict':raw.get('verdict'),'claim':'upstream diagnostics; no automatic evidence-level upgrade'}
