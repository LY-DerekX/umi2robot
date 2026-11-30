"""Executable entry points for conversion, learning and evidence-based acceptance."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

from . import __version__
from .configuration import atomic_json,config_path,read_json,read_yaml,jsonable


def parser():
    p=argparse.ArgumentParser(prog="umi2robot",description="UMI-style gripper and SO-101 data → LeRobot v3 with explicit QC, provenance and four-layer acceptance")
    p.add_argument("--version",action="version",version=f"umi2robot {__version__}")
    sub=p.add_subparsers(dest="command",required=True)
    inspect=sub.add_parser("inspect",help="Read MCAP schemas, topics, timestamps and metadata")
    inspect.add_argument("path"); inspect.add_argument("--out"); inspect.add_argument("--sample-messages",type=int,default=128)
    audit=sub.add_parser("audit-manifest",help="Verify all downloaded files against the download manifest")
    audit.add_argument("root"); audit.add_argument("--manifest",default="realomni_manifest.csv"); audit.add_argument("--sha256",action="store_true"); audit.add_argument("--out")
    def selection(c):
        # Without these flags a call inherits the run directory's saved selection (selection.json).
        c.add_argument("--limit",type=int); c.add_argument("--stages",type=int,nargs="+")
        c.add_argument("--all",dest="select_all",action="store_true",help="Select every recording of the source")
    for name in ("run","extract","prepare","write","merge","validate","release"):
        c=sub.add_parser(name)
        c.add_argument("path",nargs="?",help="Experiment YAML")
        c.add_argument("--config"); c.add_argument("--run",dest="run_dir"); c.add_argument("--workers",type=int)
        selection(c)
        if name in ("run", "release"):
            c.add_argument("--robot-qc-config", help="Override the experiment's robot QC setup YAML for this release and subsequent resumes")
        if name=="run": c.add_argument("--until",choices=("extract","prepare","write","merge","validate","release"),default="release")
    qc=sub.add_parser("qc"); qc.add_argument("path"); qc.add_argument("--level",choices=("L0","L1","L2")); qc.add_argument("--config"); qc.add_argument("--out",required=True)
    freeze=sub.add_parser("freeze"); freeze.add_argument("path")
    sessions=sub.add_parser("sessions"); sessions.add_argument("--run",dest="run_dir",required=True); sessions.add_argument("--workers",type=int)
    selection(sessions)
    split=sub.add_parser("split"); split.add_argument("--run",dest="run_dir",required=True); split.add_argument("--acceptance",required=True); split.add_argument("--signatures")
    for name in ("train-smoke","offline"):
        c=sub.add_parser(name); c.add_argument("--run",dest="run_dir",required=True); c.add_argument("--config")
        if name=="offline": c.add_argument("--acceptance",required=True)
        else:
            c.add_argument("--acceptance",help="Layer-1 smoke: derive the settings from this acceptance's frozen training config")
            c.add_argument("--steps",type=int,default=2000,help="Steps of the --acceptance smoke (layer 1 needs at least 2000)")
    accept=sub.add_parser("accept"); accept.add_argument("--run",dest="run_dir",required=True); accept.add_argument("--acceptance",required=True); accept.add_argument("--evidence")
    demo=sub.add_parser("demo",help="Synthetic end-to-end software validation; not real-data evidence")
    demo.add_argument("--out",required=True); demo.add_argument("--episodes",type=int,default=9); demo.add_argument("--frames",type=int,default=100); demo.add_argument("--steps",type=int,default=50)
    demo.add_argument("--skip-training",action="store_true")
    demo.add_argument("--hands",nargs="+",default=["left","right"],help="Synthetic hands (default: left right, the project's data structure; --hands right for one hand)")
    doctor=sub.add_parser("doctor"); doctor.add_argument("--out")
    trials=sub.add_parser("trial-plan"); trials.add_argument("--acceptance",required=True); trials.add_argument("--out",required=True); trials.add_argument("--seed",type=int,default=0)
    record=sub.add_parser("record-trial"); record.add_argument("--file",required=True); record.add_argument("--entry",required=True,help="JSON containing one observed trial, no simulated outcome")
    plan=sub.add_parser("robot-plan"); plan.add_argument("--robot",required=True); plan.add_argument("--input",required=True); plan.add_argument("--out",required=True)
    robot_qc = sub.add_parser("robot-qc", help="Screen L2-released TCP episodes against a target robot setup")
    robot_qc.add_argument("--run", dest="run_dir", required=True)
    robot_qc.add_argument("--config", help="Robot QC setup YAML (default: bi_so101_pilot.yaml)")
    robot_qc.add_argument("--out", help="New report directory (default: versioned folder under run/robot_qc)")
    robot_qc.add_argument("--workers", type=int, default=1)
    compare=sub.add_parser("train-robot-groups"); compare.add_argument("--umi-run",dest="umi_run",required=True); compare.add_argument("--robot-run",required=True); compare.add_argument("--acceptance",required=True); compare.add_argument("--config",required=True); compare.add_argument("--out",required=True)
    recovery=sub.add_parser("verify-recovery"); recovery.add_argument("--out",required=True)
    recovery.add_argument("--hands",nargs="+",default=["left","right"],help="Hands of the recovery fixtures; match the dataset being accepted (default: left right)")
    sensitivity=sub.add_parser("sensitivity"); sensitivity.add_argument("--config",required=True); sensitivity.add_argument("--out",required=True); sensitivity.add_argument("--limit",type=int,default=10)
    return p


def doctor():
    import importlib,platform
    dependencies={}
    for name in ("numpy","scipy","pyarrow","yaml","av","mcap","mcap_protobuf","torch","lerobot"):
        try:
            m=importlib.import_module(name)
            dependencies[name]={"available":True,"version":getattr(m,"__version__","unknown")}
        except Exception as e:
            dependencies[name]={"available":False,"error":str(e)}
    return {"python":sys.version,"platform":platform.platform(),"dependencies":dependencies,
            "note":"Optional hardware/calibration and dataset evidence are checked separately"}


def demo(out_dir,episodes=9,frames=100,steps=50,skip_training=False,hands=None):
    import yaml
    from .testing.synthetic import create_fixture
    from .pipeline.jobs import run_experiment
    out=Path(out_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    source=create_fixture(out/"raw",episodes=episodes,frames=frames,hands=hands)
    convert=read_yaml(config_path("convert/default.yaml"))
    convert["clock"]["reference"]="synthetic_clock"
    convert["image"]["size"]=[64,64]
    convert["interpolation"]["width_max_span_ms"]=40
    qc=read_yaml(config_path("qc/thresholds.yaml"))
    qc["thresholds"]["L1"]["interp_span"]["width_max_ms"]=40
    cfg={"id":"synthetic_demo","source":{"name":"synthetic"},
         "convert":convert,"qc":qc,"data":{"root":source},"workers":1,"run_root":str(out),
         "description":"Synthetic software fixture; no real-data quality or robot-success claims"}
    cpath=out/"experiment.yaml"; cpath.write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding="utf-8")
    result=run_experiment(str(cpath),run_dir=str(out/"run"))
    if result.get("status")!="released": return result
    if not skip_training:
        from .training.run import smoke_train
        tr=read_yaml(config_path("training/smoke.yaml")); tr["steps"]=steps; tr["checkpoint_interval"]=max(1,min(steps,25))
        tpath=out/"training.yaml"; tpath.write_text(yaml.safe_dump(tr),encoding="utf-8")
        result["smoke"]=smoke_train(out/"run",str(tpath))
    atomic_json(out/"demo_result.json",result)
    return result


def main(argv=None):
    args=parser().parse_args(argv)
    try:
        cmd=args.command
        if cmd=="inspect":
            from .io.mcap_stream import summarize
            result=summarize(args.path,sample_messages=args.sample_messages)
        elif cmd=="audit-manifest":
            from .pipeline.jobs import audit_manifest
            result=audit_manifest(args.root,args.manifest,args.sha256)
            if args.out: atomic_json(args.out,result)
            result={k:v for k,v in result.items() if k!="items"}
        elif cmd in ("run","extract","prepare","write","merge","validate","release"):
            from .pipeline.jobs import run_experiment
            setup = getattr(args, "robot_qc_config", None)
            result=run_experiment(args.config or args.path,run_dir=args.run_dir,until=args.until if cmd=="run" else cmd,
                                  workers=args.workers,limit=args.limit,stages=args.stages,select_all=args.select_all,
                                  robot_qc_config=setup)
        elif cmd=="qc":
            from .qc.runner import run
            result={"report":run(args.path,args.out,args.level,read_yaml(args.config) if args.config else None)}
        elif cmd=="freeze":
            from .acceptance.config import freeze
            result={"acceptance_version":freeze(args.path)}
        elif cmd=="sessions":
            from .pipeline.jobs import run_experiment
            result=run_experiment(run_dir=args.run_dir,until="extract",workers=args.workers,
                                  limit=args.limit,stages=args.stages,select_all=args.select_all)
        elif cmd=="split":
            from .pipeline.jobs import create_split
            result=create_split(args.run_dir,args.acceptance,signatures_path=args.signatures)
        elif cmd=="train-smoke":
            if args.acceptance:
                if args.config:
                    raise ValueError("--acceptance derives the smoke settings from the frozen training config; omit --config")
                from .training.run import acceptance_smoke
                result=acceptance_smoke(args.run_dir,args.acceptance,steps=args.steps)
            else:
                from .training.run import smoke_train
                result=smoke_train(args.run_dir,args.config or config_path("training/smoke.yaml"))
        elif cmd=="offline":
            from .training.run import offline_experiment
            result=offline_experiment(args.run_dir,args.acceptance,args.config or config_path("training/baseline.yaml"))
        elif cmd=="accept":
            from .acceptance.service import evaluate_run, write_reports
            conclusions=evaluate_run(args.run_dir,args.acceptance,args.evidence)
            result={"conclusions":[c.to_dict() for c in conclusions],
                    "reports":write_reports(conclusions,Path(args.run_dir)/"acceptance"/conclusions[0].acceptance_version/"reports")}
        elif cmd=="demo": result=demo(args.out,args.episodes,args.frames,args.steps,args.skip_training,hands=args.hands)
        elif cmd=="doctor": result=doctor()
        elif cmd=="trial-plan":
            from .robot.experiments import trial_plan
            result=trial_plan(args.acceptance,args.out,seed=args.seed)
        elif cmd=="record-trial":
            from .robot.experiments import record_trial
            result=record_trial(args.file,read_json(args.entry))
        elif cmd=="robot-qc":
            from .robot.quality import run_robot_qc
            result = run_robot_qc(args.run_dir, args.config or config_path("robot_qc/bi_so101_pilot.yaml"),
                                  out_dir=args.out, workers=args.workers)
        elif cmd=="robot-plan":
            from .robot.so101 import load_robot
            from .robot.execution import plan_action
            data=read_json(args.input)
            result=plan_action(load_robot(args.robot),**data)
        elif cmd=="train-robot-groups":
            from .training.groups import train_robot_groups
            result=train_robot_groups(args.umi_run,args.robot_run,args.acceptance,args.config,args.out)
        elif cmd=="verify-recovery":
            from .testing.recovery import verify_recovery
            result=verify_recovery(args.out,hands=args.hands)
        elif cmd=="sensitivity":
            from .pipeline.sensitivity import run_sensitivity
            result=run_sensitivity(args.config,args.out,args.limit)
        else:
            raise ValueError(f"Unknown command {cmd}")
        if getattr(args,"out",None) and cmd in ("inspect","doctor","robot-plan"):
            atomic_json(args.out,result)
        rendered=jsonable(result)
        # Detailed logs are files, not megabytes on the terminal.
        if isinstance(rendered,dict) and "losses" in rendered:
            rendered={k:v for k,v in rendered.items() if k not in ("losses","validation")}
        print(json.dumps(rendered,ensure_ascii=False,indent=2,allow_nan=False))
        if isinstance(rendered,dict) and (rendered.get("status")=="blocked" or rendered.get("counts",{}).get("error",0) or rendered.get("failures")
                                         or rendered.get("robot_qc", {}).get("status") == "failed"):
            return 3
        return 0
    except (KeyboardInterrupt,):
        print("Interrupted; verified published artifacts can be resumed.",file=sys.stderr)
        return 130
    except Exception as e:
        print(json.dumps({"error":type(e).__name__,"message":str(e)},ensure_ascii=False),file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
