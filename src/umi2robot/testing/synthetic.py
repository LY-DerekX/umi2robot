"""A deterministic synthetic source for fully runnable integration tests."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from ..adapters.base import Adapter, RecordingRef, FrameSource
from ..schema.normalized import NormalizedRecording,TimeAxis,PoseStream,SignalStream,ImageStream
from ..configuration import atomic_json


class SyntheticFrames(FrameSource):
    def __init__(self, specification): self.specification=specification
    def frames(self, frame_index, size):
        import cv2
        seed=int(self.specification["seed"])
        previous=-1
        for index in frame_index:
            index=int(index)
            if index<previous or not 0<=index<int(self.specification["frames"]):
                raise ValueError("Invalid synthetic frame index")
            previous=index
            # Each hand's wrist camera sees its own texture.
            rng=np.random.default_rng(seed+(0 if self.specification.get("hand","right")=="right" else 7919))
            # Unique scene texture allows duplicate detection to be exercised.
            image=rng.integers(0,180,(size[1],size[0],3),dtype=np.uint8)
            x=int((np.sin(index/15+seed)+1)*.35*size[0])
            y=int((np.cos(index/20)+1)*.3*size[1])
            cv2.rectangle(image,(x,y),(min(size[0]-1,x+12),min(size[1]-1,y+12)),(255,40,40),-1)
            yield image


class SyntheticAdapter(Adapter):
    name="synthetic"
    def list_recordings(self,root,manifest=None):
        return [RecordingRef(str(p),"synthetic","move",{"stage":1}) for p in sorted(Path(root).glob("recording_*.json"))]
    def normalize(self,ref):
        spec=json.loads(Path(ref.path).read_text())
        n,fps,seed=int(spec["frames"]),int(spec["fps"]),int(spec["seed"])
        start=1_700_000_000_000_000_000+seed*3_600_000_000_000
        t=start+np.rint(np.arange(n)*1e9/fps).astype(np.int64)
        seconds=np.arange(n)/fps
        pos=np.stack([.1*np.sin(seconds*.5+seed),.02*seconds,np.full(n,.2)],axis=1)
        rot=Rotation.from_rotvec(np.stack([np.zeros(n),np.zeros(n),seconds*.1],axis=1)).as_matrix()
        axis=TimeAxis(t,"exposure","synthetic_clock")
        hands=list(spec.get("hands",["right"]))
        streams={}
        for h in hands:
            # The left hand mirrors the right one 0.3 m to its left, with its own phase.
            left=h=="left"
            p=pos+np.array([-.3,0,0]) if left else pos
            w=.04+.01*np.sin(seconds+(1.3 if left else 0))
            streams.update({f"pose.{h}":PoseStream(axis,p.copy(),rot.copy(),np.ones(n,bool),"tcp","synthetic_world"),
                 f"width.{h}":SignalStream(axis,w,np.ones(n,bool),"m",["gripper.width"],w.copy()),
                 f"image.{h}":ImageStream(axis,np.arange(n,dtype=np.int64),np.ones(n,bool),
                     {"type":"synthetic","specification":{**spec,"hand":h}},t.copy(),64,64,"rgb")})
        meta={"source":"synthetic","source_file":ref.path,"device_version":"synthetic-v1","task":"move",
              "task_family":"move","adapter_version":"synthetic-1","session_key":f"synthetic:{seed}",
              "session_method":"device_time","scene":"synthetic_scene","chunk":str(seed),
              "device_id":"synthetic","clock_domain":"unix","t_start_ns":int(t[0]),"t_end_ns":int(t[-1]),
              "hands":hands,"synthetic":True,
              "units_verified":True,"time_semantics_verified":True,"unresolved":[]}
        return NormalizedRecording(str(seed),streams,{"synthetic_clock":{"description":"Synthetic test clock",
            "to":"synthetic_clock","offset_ns":0,"scale":1.0,"method":"identity","verified":True}},[],
            {"model":"pinhole","K":[[50,0,32],[0,50,32],[0,0,1]],"width":64,"height":64,"version":"synthetic-1"},
            {"type":"fixed","translation_m":[0,0,0],"rotation_quat_xyzw":[0,0,0,1],"version":"synthetic-1","verified":True},meta)
    def open_frames(self,rec,stream): return SyntheticFrames(rec.streams[stream].locator["specification"])


def create_fixture(out_dir,episodes=9,frames=100,fps=30,hands=None):
    """hands=None keeps the single right-hand fixture; ["left","right"] records both hands."""
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    extra={} if hands is None else {"hands":list(hands)}
    for i in range(episodes): atomic_json(out/f"recording_{i:03d}.json",{"seed":i,"frames":frames,"fps":fps,**extra})
    return str(out)
