"""A/B/C training with equal robot data and an explicitly matched update budget."""
from pathlib import Path

from ..configuration import read_json,read_yaml,atomic_json,sha256_file
from ..pipeline.state import fingerprint
from .data import cache_dir,prepare_cache
from .run import train_policy


def split_training_episodes(split,rows,require_val):
    """Merged episodes for training and validation.

    A source without capture-session evidence keeps one session and a train-only split; no
    per-episode "sessions" are invented to obtain validation data. Validation is then only
    required when the frozen checkpoint rule selects on it.
    """
    by_id={r.segment_id:r.merged_episode for r in rows if r.included}
    train=[by_id[s.segment_id] for s in split if s.split=="train"]
    val=[by_id[s.segment_id] for s in split if s.split=="val"]
    if not train: raise ValueError("Training episodes are required")
    if require_val and not val:
        raise ValueError("checkpoint_rule=best_validation needs a validation split; it requires capture-session "
                         "evidence (device_id + unix t_start_ns), otherwise use checkpoint_rule=last")
    return train,val


def _training_episodes(root, version, policy_fp, require_val=True):
    from ..acceptance.split import read_split,check_split
    from ..pipeline.release import read_manifest,training_episodes
    split_path=root/"acceptance"/version/"split.parquet"
    rows=read_manifest(str(root/"release/manifest.parquet"))
    split=read_split(str(split_path))
    if {r.acceptance_version for r in split}!={version}:
        raise ValueError("Training split version mismatch")
    issues=check_split(split,rows,0,acceptance_version=version,policy_fp=policy_fp)
    if issues: raise ValueError("; ".join(issues))
    merged=read_json(root/"merged.json")
    episode_record=read_json(root/"release"/f"train_episodes_{merged['merged_version']}.json")
    run_cfg=read_json(root/"config.json")
    training_episodes(rows,merged["merged_version"],run_cfg["qc"]["purpose"],episode_record["rule_versions"])
    train,val=split_training_episodes(split,rows,require_val)
    return train,val,sha256_file(split_path)


def train_robot_groups(umi_run,robot_run,acceptance_path,training_path,out_dir):
    from ..acceptance.config import load_acceptance
    acc=load_acceptance(acceptance_path); cfg=read_yaml(training_path)
    from ..acceptance.config import _reference_path,_root
    reference=_reference_path(acc.get("interfaces.training_config") or "",Path(acc.path),_root(Path(acc.path)))
    if not reference.is_file() or sha256_file(reference)!=sha256_file(training_path):
        raise ValueError("Training config differs from frozen acceptance reference")
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    if acc.gate(4): raise ValueError("; ".join(acc.gate(4)))
    pre_steps=int(cfg.get("umi_steps",cfg.get("steps",2000)))
    fine_steps=int(cfg.get("finetune_steps",cfg.get("steps",2000)))
    if pre_steps<1 or fine_steps<1: raise ValueError("Training budgets must be positive")
    root_e,root_r=Path(umi_run),Path(robot_run)
    require_val=cfg.get("checkpoint_rule","last")=="best_validation"
    et,ev,efp=_training_episodes(root_e,acc.version,fingerprint(acc.get("split")),require_val)
    rt,rv,rfp=_training_episodes(root_r,acc.version,fingerprint(acc.get("split")),require_val)
    em,rm=read_json(root_e/"merged.json"),read_json(root_r/"merged.json")
    size=tuple(cfg.get("image_size",[64,64]))
    ce=prepare_cache(em["merged_root"],em["repo_id"],cache_dir(root_e,size,em["merged_version"]),image_size=size)
    cr=prepare_cache(rm["merged_root"],rm["repo_id"],cache_dir(root_r,size,rm["merged_version"]),image_size=size)
    from ..acceptance.metrics import horizons_to_frames
    fps_e=read_json(Path(em["merged_root"])/"meta/info.json")["fps"]
    fps_r=read_json(Path(rm["merged_root"])/"meta/info.json")["fps"]
    if fps_e!=fps_r:
        raise ValueError("UMI/robot model horizons must use a common frozen frame rate")
    cfg["horizons_frames"]=horizons_to_frames(acc.get("layer3.horizons_s"),fps_r)
    cfg["history_frames"]=acc.get("interfaces.history_frames")
    cfg["state_input"]=acc.get("interfaces.state_input")
    if cfg.get("checkpoint_rule","last")!=acc.get("layer4.checkpoint_rule"):
        raise ValueError("Training checkpoint selection differs from frozen trial protocol")
    interface_fp=fingerprint(acc.get("interfaces"),{k:v for k,v in cfg.items() if k not in ("steps","umi_steps","finetune_steps")})
    robot_fp=fingerprint(rm["merged_version"],rt,rv,rfp)
    records=[]
    seeds=acc.get("layer4.seeds") or acc.get("layer3.seeds")
    for seed in seeds:
        provenance={"acceptance_version":acc.version,"robot_dataset_fp":robot_fp,"interface_fp":interface_fp}
        a=train_policy(cr["episodes"],rt,rv,out/f"A_seed{seed}",{**cfg,"steps":fine_steps},seed=seed,provenance=provenance)
        bp=train_policy(ce["episodes"],et,ev,out/f"B_pretrain_seed{seed}",{**cfg,"steps":pre_steps},seed=seed,
                        provenance={**provenance,"umi_merged_version":em["merged_version"],"umi_split_fp":efp})
        b=train_policy(cr["episodes"],rt,rv,out/f"B_seed{seed}",{**cfg,"steps":fine_steps},seed=seed,
                       initialize=bp["checkpoint_path"],provenance=provenance)
        cp=train_policy(cr["episodes"],rt,rv,out/f"C_stage1_seed{seed}",{**cfg,"steps":pre_steps},seed=seed,provenance=provenance)
        c=train_policy(cr["episodes"],rt,rv,out/f"C_seed{seed}",{**cfg,"steps":fine_steps},seed=seed,
                       initialize=cp["checkpoint_path"],provenance=provenance)
        for group,run,previous in (("A",a,None),("B",b,bp),("C",c,cp)):
            records.append({"group":group,"seed":seed,"checkpoint_fp":run["checkpoint_sha256"],
                "checkpoint_path":run["checkpoint_path"],"initialization_fp":run["initialization_fp"],
                "robot_dataset_fp":robot_fp,"interface_fp":interface_fp,
                "compute_units":run["compute_units"]+(previous["compute_units"] if previous else 0),
                "compute_measure":run["compute_measure"],"finetune_steps":fine_steps,
                "checkpoint_rule":cfg.get("checkpoint_rule","last"),"acceptance_version":acc.version,
                "logs":[str(Path(run["checkpoint_path"]).parent/"training.json")]+([str(Path(previous["checkpoint_path"]).parent/"training.json")] if previous else [])})
    for record in records:
        record["log_sha256"]={path:sha256_file(path) for path in record["logs"]}
    atomic_json(out/"training_runs.json",records)
    target=root_r/"acceptance"/acc.version/"training_runs.json"
    atomic_json(target,records)
    return {"training_runs":str(target),"groups":records,"note":"Training completed; robot trial outcomes must be measured separately"}
