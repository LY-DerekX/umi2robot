"""Find exact encoder plateaus in the recovered V3 files and screen for wrist-image motion.

Stage 1 records stable intervals, including legitimate open/idle periods. Stage 2 samples video
and reports potential contradictions for independent frame review; proposals alone are not faults.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory

from estimate_v3_aperture_latency import pad_separation

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "RealOmni UMI data"
MANIFEST = ROOT / "configs/manifests/realomni_v3_recovered.csv"
HANDS = ("left", "right")


def encoder_plateaus(row):
    samples = {hand: [] for hand in HANDS}
    with (RAW / row["path"]).open("rb") as f:
        rd = make_reader(f, decoder_factories=[DecoderFactory()])
        topics = {f"/robot{i}/sensor/magnetic_encoder": h for i, h in enumerate(HANDS)}
        for _, channel, _, msg in rd.iter_decoded_messages(topics=list(topics)):
            samples[topics[channel.topic]].append((int(msg.header.timestamp),float(msg.value)))
    result = {}
    for hand, readings in samples.items():
        time, value = zip(*readings)
        time, value = np.array(time,np.int64),np.array(value)
        splits = np.flatnonzero((np.diff(value)!=0) | (np.diff(time)>100_000_000) | (np.diff(time)<=0))+1
        bounds = np.r_[0,splits,len(value)]
        intervals = []
        for i,j in zip(bounds[:-1],bounds[1:]-1):
            duration = (time[j]-time[i])/1e9
            extreme = value[i]<.001 or value[i]>.102
            if duration >= (1.5 if extreme else 3):
                intervals.append({"start_ns":int(time[i]),"end_ns":int(time[j]),"width_m":float(value[i]),"extreme":bool(extreme)})
        result[hand] = dict(range_m=[float(value.min()),float(value.max())], constant=bool(np.ptp(value)==0),
                            recording_interval_ns=[int(time[0]),int(time[-1])], intervals=intervals)
    return {"path": row["path"], "sha256":row["sha256"], "hands":result}


def screen(row, keyframes=True):
    cv2.setNumThreads(1)
    with (RAW / row["path"]).open("rb") as f:
        rd=make_reader(f,decoder_factories=[DecoderFactory()])
        topics = {f"/robot{i}/sensor/camera0/compressed": h for i,h in enumerate(HANDS)
                  if row["hands"][h]["intervals"]}
        decoders = {h:av.CodecContext.create("h264","r") for h in topics.values()}
        for dec in decoders.values():
            if keyframes:
                dec.skip_frame = "NONKEY"
            dec.thread_count=1
        hands = {h: [] for h in topics.values()}
        last={}
        for _,channel,_,m in rd.iter_decoded_messages(topics=list(topics)) if topics else []:
            hand=topics[channel.topic]
            t=int(m.header.timestamp)
            try:
                frames=decoders[hand].decode(av.Packet(bytes(m.data)))
            except av.error.InvalidDataError:
                continue
            if not frames or t-last.get(hand,0)<140_000_000:
                continue
            last[hand]=t
            gap=pad_separation(frames[0])
            if np.isfinite(gap): hands[hand].append((t,float(gap)))
    for hand,data in row["hands"].items():
        points = hands.get(hand,[])
        for v in data["intervals"]:
            core=[p for p in points if v["start_ns"]+150_000_000 <= p[0] <= v["end_ns"]-150_000_000]
            v["detected_frames"]=len(core)
            if len(core)<2:continue
            by_gap=sorted(core,key=lambda p:p[1])
            v["image_gap_range_px"]=[by_gap[0][1], by_gap[-1][1]]
            # Require two independent observations at each extreme when proposing actual exclusions.
            if len(core)>=4 and by_gap[-2][1] - by_gap[1][1] > 22:
                v["witnesses"]= [*by_gap[:2],*by_gap[-2:]]
            elif by_gap[-1][1] - by_gap[0][1] > 22:
                v["review_pair"]=[by_gap[0],by_gap[-1]]
    return row


def run(rows, func, out, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex, out.open("w") as f:
        for i,row in enumerate(ex.map(func,rows,chunksize=1),1):
            f.write(json.dumps(row)+"\n")
            if i%100==0: print(i,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["width","video","dense"])
    parser.add_argument("out",type=Path)
    parser.add_argument("--input",type=Path)
    parser.add_argument("--workers",type=int,default=10)
    args=parser.parse_args()
    if args.mode=="width":
        with MANIFEST.open(newline="") as f:rows=list(csv.DictReader(f))
        func=encoder_plateaus
    else:
        from functools import partial
        rows=[json.loads(line) for line in args.input.read_text().splitlines()]
        func=partial(screen,keyframes=args.mode=="video")
    run(rows,func,args.out,args.workers)


if __name__=="__main__":
    main()
