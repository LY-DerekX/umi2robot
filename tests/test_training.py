"""Causal windows, command semantics, leakage guards and deterministic recovery."""
from pathlib import Path
import numpy as np
import pytest

from umi2robot.configuration import atomic_json
from umi2robot.training.data import TrajectoryDataset
from test_layers import artifacts, cfg


def cache_records(root,n=18,episodes=3,command=False):
    records=[]
    for ep in range(episodes):
        folder=root/f"episode{ep}";folder.mkdir(parents=True)
        state=np.tile([0,0,0,1,0,0,0,1,0,.02],(n,1)).astype(np.float32)
        state[:,0]=ep*10+np.arange(n)*.001
        state[:,9]=.02+.0002*np.arange(n)
        action=state.copy();action[:,0]+=.1
        image=np.zeros((n,16,16,3),np.uint8)
        image[:]=np.arange(n)[:,None,None,None]
        for key,array in (("state",state),("action",action),("image",image)):
            np.save(folder/f"{key}.npy",array)
        records.append({"episode":ep,"path":str(folder),"length":n,"fps":30,
            "action_kind":"command_target" if command else "future_state",
            "command_horizon_origin":1 if command else None,"action_offset_frames":0 if command else 1})
    return records


def config(steps=8):
    return {"steps":steps,"batch_size":4,"horizons_frames":[1,3],"history_frames":2,
        "sample_stride":1,"eval_stride":1,"hidden_dim":16,"checkpoint_interval":4,
        "checkpoint_rule":"last","num_threads":1,"state_input":["relative_tcp","gripper_width"],
        "subsets":{"moving":{"speed_min_mps":.01},"static":{"speed_max_mps":.005},
                   "gripper_event":{"width_rate_min_mps":.005,"window_s":.1}}}


def test_future_targets_and_causal_history_do_not_cross_episode(tmp_path):
    records=cache_records(tmp_path)
    ds=TrajectoryDataset(records,horizons=[1,3],history=2)
    history,image,target=ds.raw(0)
    assert ds.locate(0)==(0,1)
    assert np.allclose(target[:,0],[.001,.003],atol=1e-6)
    assert np.allclose(history.reshape(2,10)[:,0],[-.001,0],atol=1e-6)
    assert np.allclose(image[:,0,0,0],[0,1/255])
    boundary=ds.counts[0]
    assert ds.locate(boundary)==(1,1)
    assert ds.locate(boundary-1)==(0,14)
    a=np.load(Path(records[0]["path"])/"image.npy");a[2:]=255
    np.save(Path(records[0]["path"])/"image.npy",a)
    after=TrajectoryDataset(records,horizons=[1,3],history=2).raw(0)
    assert np.array_equal(after[0],history) and np.array_equal(after[1],image)


def test_command_first_slot_is_current_command_not_observed_future(tmp_path):
    records=cache_records(tmp_path,command=True)
    ds=TrajectoryDataset(records,horizons=[1,3],history=2)
    _,_,target=ds.raw(0)
    assert np.allclose(target[:,0],[.1,.102],atol=1e-6)
    assert ds.records[0]["action_offset_frames"]==0
    records[0].pop("command_horizon_origin")
    with pytest.raises(ValueError,match="origin"):
        TrajectoryDataset(records,horizons=[1,3])


def test_training_statistics_and_state_selection_use_only_train(tmp_path):
    records=cache_records(tmp_path)
    train=TrajectoryDataset(records[:1],horizons=[1,3],state_fields=["gripper_width"])
    stats=train.fit_stats()
    assert stats["episodes"]==[0] and train.state_dim==2 and stats["state_mean"].shape==(2,)
    other=np.load(Path(records[1]["path"])/"state.npy");other[:,9]=100
    np.save(Path(records[1]["path"])/"state.npy",other)
    again=train.fit_stats()
    assert np.array_equal(stats["state_mean"],again["state_mean"])
    with pytest.raises(ValueError): train.fit_stats(0)
    with pytest.raises(ValueError):TrajectoryDataset(records,state_fields=[])
    with pytest.raises(ValueError):TrajectoryDataset(records,horizons=[1.5])


def test_interrupted_resume_matches_uninterrupted_training(tmp_path,monkeypatch):
    torch=pytest.importorskip("torch")
    from umi2robot.training import run
    records=cache_records(tmp_path/"cache");cfg=config()
    complete=run.train_policy(records,[0],[1],tmp_path/"full",cfg,seed=7,provenance={"split":"frozen"})
    original=run.atomic_json
    def interrupt(path,value):
        original(path,value)
        if str(path).endswith("progress.json") and value.get("step")==4:
            raise RuntimeError("simulated process stop after durable checkpoint")
    monkeypatch.setattr(run,"atomic_json",interrupt)
    with pytest.raises(RuntimeError,match="simulated"):
        run.train_policy(records,[0],[1],tmp_path/"partial",cfg,seed=7,provenance={"split":"frozen"})
    monkeypatch.setattr(run,"atomic_json",original)
    resumed=run.train_policy(records,[0],[1],tmp_path/"resumed",cfg,seed=7,
        resume=tmp_path/"partial/last.pt",provenance={"split":"frozen"})
    assert resumed["losses"]==complete["losses"]
    a=torch.load(complete["checkpoint_path"],weights_only=True)
    b=torch.load(resumed["checkpoint_path"],weights_only=True)
    assert all(torch.equal(a["model"][k],b["model"][k]) for k in a["model"])
    assert resumed["restore_check"]["prediction_max_abs_diff"]==0
    with pytest.raises(ValueError,match="differs"):
        run.train_policy(records,[0],[2],tmp_path/"bad",cfg,seed=7,resume=tmp_path/"partial/last.pt",provenance={"split":"frozen"})


def interrupted(run,monkeypatch,records,cfg,out,seed,step=4):
    """Train until the durable checkpoint at `step`, then stop as a crashed process would."""
    original=run.atomic_json
    def interrupt(path,value):
        original(path,value)
        if str(path).endswith("progress.json") and value.get("step")==step:
            raise RuntimeError("simulated process stop after durable checkpoint")
    monkeypatch.setattr(run,"atomic_json",interrupt)
    with pytest.raises(RuntimeError,match="simulated"):
        run.train_policy(records,[0],[1],out,cfg,seed=seed)
    monkeypatch.setattr(run,"atomic_json",original)
    return out/"last.pt"


def test_best_validation_resume_into_a_new_directory_keeps_the_best_checkpoint(tmp_path,monkeypatch):
    # Resume restored the best score but not best.pt: without a later improvement the run ended
    # with FileNotFoundError for <new dir>/best.pt.
    torch=pytest.importorskip("torch")
    from umi2robot.training import run
    records=cache_records(tmp_path/"cache")
    cfg={**config(),"checkpoint_rule":"best_validation","lr":0.0,"weight_decay":0.0}   # validation cannot improve
    resume=interrupted(run,monkeypatch,records,cfg,tmp_path/"partial",seed=3)
    resumed=run.train_policy(records,[0],[1],tmp_path/"elsewhere",cfg,seed=3,resume=resume)
    assert Path(resumed["checkpoint_path"])==(tmp_path/"elsewhere/best.pt").resolve()
    assert torch.load(resumed["checkpoint_path"],weights_only=True)["step"]==4


def test_resume_rejects_changed_training_arrays(tmp_path,monkeypatch):
    # Resume compared configuration and episode numbers only, so edited arrays reused a stale optimizer and normalization.
    pytest.importorskip("torch")
    from umi2robot.training import run
    records=cache_records(tmp_path/"cache");cfg=config()
    resume=interrupted(run,monkeypatch,records,cfg,tmp_path/"partial",seed=7)
    path=Path(records[0]["path"])/"state.npy"
    state=np.load(path);state[:,0]+=1;np.save(path,state)
    with pytest.raises(ValueError,match="data"):
        run.train_policy(records,[0],[1],tmp_path/"resumed",cfg,seed=7,resume=resume)


class FakeLeRobotDataset:
    """The LeRobotDataset read surface prepare_cache uses: episode offsets and decoded rows."""
    frames=8
    def __init__(self,repo_id,root,**kw):
        from types import SimpleNamespace
        from umi2robot.configuration import read_json
        n=len(read_json(Path(root)/"_umi2robot.json")["episodes"])
        self.meta=SimpleNamespace(episodes=[{"dataset_from_index":i*self.frames,"dataset_to_index":(i+1)*self.frames} for i in range(n)])
    def __getitem__(self,idx):
        ep,k=divmod(idx,self.frames)
        state=np.array([ep*.1+k*.001,0,0,1,0,0,0,1,0,.02],np.float32)
        rng=np.random.default_rng(idx)
        return {"observation.state":state,"action":state,"observation.images.wrist":rng.random((3,24,32),dtype=np.float32)}


def test_cache_index_is_written_once_not_after_every_episode(tmp_path,monkeypatch):
    # cache.json was rewritten with every record after each episode. Each record carries ~0.27 MB of provenance,
    # so caching the 1,926-episode V4 release serialized ~100 GB of JSON and slowed from seconds to hours.
    sdk=pytest.importorskip("lerobot.datasets.lerobot_dataset")
    from umi2robot.training import data
    published=tmp_path/"published"
    atomic_json(published/"meta/info.json",{"fps":30,"features":{"observation.images.wrist":{"dtype":"video","shape":[24,32,3]}}})
    atomic_json(published/"_umi2robot.json",{"episodes":[{"episode_index":i,"segment_id":f"s{i}","source":{}} for i in range(12)]})
    monkeypatch.setattr(sdk,"LeRobotDataset",FakeLeRobotDataset)
    writes=[];real=data.atomic_json
    def counting(path,value):
        if Path(path).name=="cache.json":
            writes.append(len(value["episodes"]))
        real(path,value)
    monkeypatch.setattr(data,"atomic_json",counting)
    out=tmp_path/"cache"
    first=data.prepare_cache(published,"test/fake",out,image_size=(16,16))
    # The identity is claimed before the first episode, so an interrupted build still guards the directory.
    assert len(first["episodes"])==12 and writes==[0,12]
    again=data.prepare_cache(published,"test/fake",out,image_size=(16,16))
    assert [r["episode"] for r in again["episodes"]]==list(range(12)) and writes==[0,12,12]
    with pytest.raises(ValueError,match="different dataset"):
        data.prepare_cache(published,"test/fake",out,image_size=(8,8))


def test_split_signatures_and_training_with_another_image_size_share_a_run(tmp_path,cfg,artifacts,monkeypatch):
    # split cached 64x64 frames in run/training_cache and training reused that directory with its
    # own image size, failing with a cache identity conflict for any size other than 64x64.
    pytest.importorskip("torch")
    sdk=pytest.importorskip("lerobot.datasets.lerobot_dataset")
    import yaml
    from umi2robot.pipeline.jobs import create_split
    from umi2robot.training.run import smoke_train
    from test_acceptance_service import make_run
    root=tmp_path/"run";root.mkdir();make_run(root,cfg,artifacts)
    published=root/"published"
    atomic_json(published/"meta/info.json",{"fps":30,"features":{"observation.images.wrist":{"dtype":"video","shape":[24,32,3]}}})
    atomic_json(published/"_umi2robot.json",{"episodes":[{"episode_index":i,"segment_id":f"s{i}","source":{}} for i in range(40)]})
    monkeypatch.setattr(sdk,"LeRobotDataset",FakeLeRobotDataset)
    assert create_split(root,cfg.path)["near_duplicate_checked"]
    training=tmp_path/"smoke.yaml"
    training.write_text(yaml.safe_dump({**config(2),"horizons_frames":[1,2],"checkpoint_interval":2,"image_size":[32,16]}))
    result=smoke_train(root,str(training))
    assert result["steps"]==2


def test_evaluation_reports_all_horizons_counts_and_rejects_invalid_prediction(tmp_path,monkeypatch):
    pytest.importorskip("torch")
    from umi2robot.training import run
    records=cache_records(tmp_path/"cache");cfg=config(4)
    tr=run.train_policy(records,[0],[1],tmp_path/"train",cfg,seed=0)
    ev=run.evaluate_policy(records,[2],tr["checkpoint_path"],cfg,return_details=True)
    assert ev["horizons_frames"]==[1,3] and ev["episode_windows"]["2"]==14
    metrics=ev["metrics"]["2"]
    assert all(f"{method}/{h}/pos_err_m/all" in metrics for method in ("model","hold","constant_velocity") for h in (1,3))
    assert ev["target_counts"]["2"]["model/1/pos_err_m/all"]==14
    predict=run._predict
    def bad(*args,**kwargs):
        result=predict(*args,**kwargs);result[0,0,0]=np.nan;return result
    monkeypatch.setattr(run,"_predict",bad)
    with pytest.raises(ValueError,match="invalid predictions"):
        run.evaluate_policy(records,[2],tr["checkpoint_path"],cfg)


def test_training_rejects_missing_and_overlapping_episodes(tmp_path):
    pytest.importorskip("torch")
    from umi2robot.training.run import train_policy
    records=cache_records(tmp_path/"cache")
    for train,val in (([0],[0]),([99],[1]),([0,0],[1])):
        with pytest.raises(ValueError):train_policy(records,train,val,tmp_path/"bad",config(2))


def test_offline_experiment_writes_physical_curve_and_auditable_secondary_metrics(tmp_path,monkeypatch):
    pytest.importorskip("torch")
    import yaml
    from umi2robot.acceptance.config import freeze,load_acceptance
    from umi2robot.acceptance.service import evaluate_run
    from umi2robot.training import run
    from test_acceptance_core import filled
    from test_acceptance_service import make_run
    from umi2robot.acceptance.artifacts import RESUME_ITEMS,file_sha256
    p=Path(filled(tmp_path));raw=yaml.safe_load(p.read_text())
    raw["layer3"]["horizons_s"]=[1/30,2/30,3/30]
    raw["layer3"]["primary"]["horizon_s"]=3/30
    raw["layer3"]["data_fraction_curve"]=[.3,1.0]
    p.write_text(yaml.safe_dump(raw)); (tmp_path/"train.yaml").write_text(yaml.safe_dump(config(4)))
    freeze(str(p));cfg=load_acceptance(str(p))
    cp=tmp_path/"fixture.pt";cp.write_bytes(b"engineering fixture")
    smoke={"steps":2000,"losses":[{"step":i+1,"loss":1/(i+1)} for i in range(2000)],
        "checkpoint_path":str(cp),"checkpoint_sha256":file_sha256(cp),"restore_check":{"prediction_max_abs_diff":0.0}}
    resume={}
    for item in RESUME_ITEMS:
        path=tmp_path/f"{item}.json";atomic_json(path,{"item":item,"observed":{"n":1},"expected":{"n":1}})
        resume[item]={"evidence_path":str(path),"sha256":file_sha256(path)}
    root=tmp_path/"run";root.mkdir();accept,_=make_run(root,cfg,(smoke,resume))
    from umi2robot.configuration import read_json
    from umi2robot.pipeline.release import read_manifest
    rows=read_manifest(str(root/"release/manifest.parquet"))
    rules={k:getattr(rows[0],k.lower()+"_rule_version") for k in ("L0","L1","L2")}
    atomic_json(root/"release/train_episodes_m1.json",{"rule_versions":rules})
    records=cache_records(tmp_path/"cache",episodes=40)
    dataset=read_json(root/"merged.json")["merged_digest"]    # the cache identity binds the released content
    monkeypatch.setattr(run,"prepare_cache",lambda *a,**kw:{"identity":{"source_fp":dataset},"episodes":records})
    out=run.offline_experiment(root,p,tmp_path/"train.yaml")
    assert set(out["session_errors"])=={"model","state_only","hold","constant_velocity"}
    assert len(out["secondary_metrics"])==len(out["subset_counts"])==6
    curve=out["data_fraction_curve_validation"]
    assert set(curve)=={"0.3","1.0"}
    assert all("validation_error" in x and x["metric"]=="pos_err_m" for entries in curve.values() for x in entries)
    assert evaluate_run(root,p)[2].details.get("sessions",0)>=3


def test_robot_group_runs_have_actual_matched_compute_and_initialization(tmp_path,monkeypatch):
    pytest.importorskip("torch")
    import yaml
    from umi2robot.acceptance.config import freeze,load_acceptance
    from umi2robot.acceptance.layers import training_controls_problems
    from umi2robot.training import groups
    from test_acceptance_core import filled
    from test_layers import make_trials
    p=Path(filled(tmp_path));raw=yaml.safe_load(p.read_text())
    raw["layer3"]["horizons_s"]=[1/30,2/30,3/30];raw["layer3"]["primary"]["horizon_s"]=.1
    p.write_text(yaml.safe_dump(raw));(tmp_path/"train.yaml").write_text(yaml.safe_dump(config(4)))
    freeze(str(p));cfg=load_acceptance(str(p))
    roots=[]
    caches=[]
    for name,command in (("umi",False),("robot",True)):
        root=tmp_path/name;root.mkdir();roots.append(root)
        merged=root/"published";atomic_json(merged/"meta/info.json",{"fps":30})
        atomic_json(root/"merged.json",{"merged_version":name,"merged_root":str(merged),"repo_id":f"local/{name}"})
        caches.append({"identity":{"source_fp":name},"episodes":cache_records(root/"cache",command=command)})
    monkeypatch.setattr(groups,"_training_episodes",lambda *a:([0],[1],"split-fp"))
    monkeypatch.setattr(groups,"prepare_cache",lambda root,*a,**kw:caches[0] if "umi" in str(root) else caches[1])
    output=groups.train_robot_groups(*roots,p,tmp_path/"train.yaml",tmp_path/"groups")
    records=output["groups"]
    trials=make_trials({"A":.2,"B":.9,"C":.2},version=cfg.version)
    by_key={(r["group"],r["seed"]):r for r in records}
    for trial in trials:trial.checkpoint_fp=by_key[(trial.group,trial.seed)]["checkpoint_fp"]
    assert not training_controls_problems(records,trials,cfg)
    for seed in (0,1,2):
        a,b,c=(by_key[(g,seed)] for g in "ABC")
        assert a["compute_units"]*2==b["compute_units"]==c["compute_units"]
        assert a["initialization_fp"]==b["initialization_fp"]==c["initialization_fp"]


def test_group_training_cli_names_the_umi_run():
    from umi2robot.cli import parser
    common = ["--robot-run", "r", "--acceptance", "a.yaml", "--config", "t.yaml", "--out", "o"]
    args = parser().parse_args(["train-robot-groups", "--umi-run", "u", *common])
    assert args.umi_run == "u"
    with pytest.raises(SystemExit):                       # the project was renamed from "ego" to "umi"; no old spellings remain
        parser().parse_args(["train-robot-groups", "--ego-run", "u", *common])
