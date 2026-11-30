#!/usr/bin/env python3
"""Real SDK + training + split + CLI accept integration using synthetic data.

Run from the checkout: PYTHONPATH=src .venv/bin/python scripts/verify_offline.py
No real-data calibration or robot utility is claimed. All CLI output is saved.

The synthetic fixture uses both hands by default, like the acceptance configuration and the RealOmni data
(--hands right runs the one-hand path). The robot configuration is referenced where it lives, so its relative
URDF path stays valid when the acceptance file is frozen. Put --out on APFS: exFAT on macOS breaks SDK writes.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from umi2robot.configuration import config_path,read_json,read_yaml,atomic_json
from umi2robot.acceptance.config import load_acceptance


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="/tmp/umi2robot-offline-integration-final")
    parser.add_argument("--episodes",type=int,default=12)
    parser.add_argument("--frames",type=int,default=100)
    parser.add_argument("--steps",type=int,default=30)
    parser.add_argument("--engineering",action="store_true",help="Also run four recovery checks and a matching 2000-step smoke")
    parser.add_argument("--hands",nargs="+",default=["left","right"],help="Synthetic hands (default: left right)")
    args=parser.parse_args()
    hands=list(args.hands)
    root=Path(args.out).resolve()
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"Use a new empty integration directory: {root}")
    root.mkdir(parents=True,exist_ok=True)
    logs=root/"commands";logs.mkdir()
    def cli(label,*arguments):
        command=[sys.executable,"-m","umi2robot.cli",*map(str,arguments)]
        print(f"Running {label}",flush=True)
        with open(logs/f"{label}.log","w") as f:
            subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True,env=os.environ.copy())
        print(f"Completed {label}",flush=True)
    cli("demo","demo","--out",root,"--episodes",args.episodes,"--frames",args.frames,"--steps",args.steps,"--hands",*hands)
    run=root/"run";run_cfg=read_json(run/"config.json")
    if read_json(run/"summary.json").get("status")!="released":
        raise RuntimeError("Synthetic pipeline did not release; inspect commands/demo.log")
    refs=root/"frozen_inputs";refs.mkdir()
    for key in ("source","convert","qc"):
        (refs/f"{key}.yaml").write_text(yaml.safe_dump(run_cfg[key],allow_unicode=True))
    # Referenced in place: a copy elsewhere broke the robot config's relative URDF path at freeze.
    robot=config_path("robots/bi_so101.yaml" if len(hands)>1 else "robots/so101.yaml")
    train=read_yaml(root/"training.yaml")
    train.update(steps=args.steps,checkpoint_interval=max(1,args.steps//2),state_input=["relative_tcp","gripper_width"])
    training=refs/"training.yaml";training.write_text(yaml.safe_dump(train))
    acceptance=read_yaml(config_path("acceptance/acc-0.1.yaml"))
    acceptance["version"]="synthetic-integration-1"
    acceptance["frozen"]=True
    acceptance["scope"].update(sources=["synthetic"],data="synthetic-software-integration",hands=hands)
    acceptance["processing"].update({key:str(refs/f"{key}.yaml") for key in ("source","convert","qc")})
    acceptance["interfaces"].update(training_config=str(training),robot=str(robot),
        state_input=["relative_tcp","gripper_width"])
    acceptance["split"]["fractions"]={"train":.5,"val":.25,"test":.25}
    acceptance["split"]["scene_holdout"]["enabled"]=False
    acceptance["layer3"]["seeds"]=[0,1,2]
    acceptance["layer3"]["minimum_sessions"]=3
    acceptance["layer3"]["decision"]["delta_L"]=.001
    acceptance["claims"]["scope"]="合成数据的软件集成验证；不代表RealOmni物理语义或真机收益"
    path=root/"acceptance.yaml";path.write_text(yaml.safe_dump(acceptance,allow_unicode=True))
    cli("freeze","freeze",path)
    cli("split","split","--run",run,"--acceptance",path)
    acc=load_acceptance(str(path));folder=run/"acceptance"/acc.version
    split=read_json(folder/"split_summary.json")
    n_test=split["coverage"]["move"]["sessions"].get("test",0)
    if n_test<3:raise AssertionError(f"Need >=3 test sessions; got {n_test}")
    cli("offline","offline","--run",run,"--acceptance",path,"--config",training)
    if args.engineering:
        import shutil
        cli("recovery","verify-recovery","--out",root/"recovery","--hands",*hands)
        shutil.copy2(root/"recovery/resume_checks.json",run/"resume_checks.json")
        # Settings derived from the frozen training config; recorded under acceptance/<version>/smoke.json.
        cli("smoke2000","train-smoke","--run",run,"--acceptance",path,"--steps",2000)
    cli("accept","accept","--run",run,"--acceptance",path)
    reports=read_json(folder/"reports/acceptance.json")
    offline=read_json(folder/"offline_results.json")
    summary={"run":str(run),"acceptance":str(path),"version":acc.version,"hands":hands,"test_sessions":n_test,
        "seeds":offline["seed_ids"],"methods":list(offline["session_errors"]),"training_runs":len(offline["training_runs"]),
        "data_curve_fractions":list(offline["data_fraction_curve_validation"]),
        "reports":str(folder/"reports/index.html"),
        "conclusions":[{"layer":c["layer"],"label":c["label"],"reasons":c["reasons"]} for c in reports],
        "limits":["Synthetic data proves software execution only","No real robot trials"]+([] if args.engineering else ["Short training is not the 2000-step engineering acceptance"])}
    atomic_json(root/"verification.json",summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
