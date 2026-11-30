"""Training, checkpoint recovery, held-out evaluation and compute-matched runs."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import math
import os
import time

import numpy as np

from ..configuration import atomic_json, code_fingerprint, read_json, read_yaml, resolve_path, sha256_file
from ..pipeline.state import fingerprint
from .data import TrajectoryDataset, cache_dir, prepare_cache, relative_pose


def _torch():
    try:
        import torch
        return torch
    except ImportError as e:
        raise RuntimeError("Install umi2robot[training] to train policies") from e


def _statistics(stats):
    return {k: np.asarray(v, np.float32) if k in ("state_mean","state_std","target_mean","target_std") else v for k,v in stats.items()}


def load_checkpoint(path, device="cpu"):
    torch = _torch()
    from .model import TrajectoryPolicy
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    policy = TrajectoryPolicy(**checkpoint["model_spec"])
    policy.load_state_dict(checkpoint["model"])
    policy.to(device).eval()
    return policy, checkpoint, _statistics(checkpoint["stats"])


def _data_identity(records, episodes, *, trust_declared):
    """Array digests of the episodes a run consumes.

    A fresh run may use digests its cache already verified; a resume measures the files, because
    the checkpoint's optimizer state and normalization are valid only for the bytes it trained on.
    """
    out = []
    for r in sorted((r for r in records if r["episode"] in episodes), key=lambda r: r["episode"]):
        declared = (r.get("array_sha256") or {}) if trust_declared else {}
        out.append([int(r["episode"]), int(r["length"]),
                    {k: declared.get(k) or sha256_file(Path(r["path"]) / f"{k}.npy") for k in ("state", "action", "image")}])
    return out


def _restore_best(resume, out, cp, best_step):
    """Carry the selected best checkpoint along a resume: a best score without its weights is not one."""
    torch = _torch()
    import shutil
    source, target = Path(resume).parent / "best.pt", Path(out) / "best.pt"
    prior = torch.load(source, map_location="cpu", weights_only=True) if source.is_file() else None
    keys = ("config_fp", "seed", "train_episodes", "val_episodes", "model_spec", "data_identity")
    if prior is None or prior.get("step") != best_step or any(prior.get(k) != cp.get(k) for k in keys):
        raise ValueError(f"best_validation resume needs the matching best checkpoint (step {best_step}) beside {resume}")
    if source.resolve() != target.resolve():
        tmp = target.with_name(".best.pt.tmp")
        shutil.copy2(source, tmp)
        os.replace(tmp, target)


def _batch(dataset, indices, device):
    torch = _torch()
    from torch.utils.data import default_collate
    b = default_collate([dataset[int(i)] for i in indices])
    return {k: v.to(device) if isinstance(v,torch.Tensor) else v for k,v in b.items()}


def train_policy(records, train_eps, val_eps, out_dir, config, *, mode="vision", seed=0,
                 initialize=None, resume=None, provenance=None):
    torch = _torch()
    from .model import TrajectoryPolicy
    out = Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(int(config.get("num_threads",1)))
    device = config.get("device","cpu")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(seed)
    spec = dict(horizons=config.get("horizons_frames",[1,15,30]), history=int(config.get("history_frames",2)),
                stride=int(config.get("sample_stride",3)),mode=mode,state_fields=config.get("state_input"))
    available={r["episode"] for r in records}
    if len(available)!=len(records) or len(set(train_eps))!=len(train_eps) or len(set(val_eps))!=len(val_eps):
        raise ValueError("Duplicate episode identities")
    if (set(train_eps)|set(val_eps))-available:
        raise ValueError("Requested training/validation episodes are missing")
    data_identity = _data_identity(records, set(train_eps)|set(val_eps), trust_declared=not resume)
    train = TrajectoryDataset([r for r in records if r["episode"] in set(train_eps)], **spec)
    val = TrajectoryDataset([r for r in records if r["episode"] in set(val_eps)], **spec)
    if set(train_eps)&set(val_eps):
        raise ValueError("Train/validation overlap")
    if len(train) == 0:
        raise ValueError("Empty training windows")
    steps, batch_size = int(config.get("steps",2000)), int(config.get("batch_size",32))
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")
    if config.get("checkpoint_rule","last") not in ("last","best_validation"):
        raise ValueError("Checkpoint rule must be last or best_validation; never use test success")
    if config.get("checkpoint_rule") == "best_validation" and not len(val):
        raise ValueError("best_validation requires validation windows")
    stats = train.fit_stats(config.get("stats_max_samples"))
    train.stats = val.stats = stats
    model = TrajectoryPolicy(history=spec["history"],horizons=len(spec["horizons"]),mode=mode,
                             hidden=int(config.get("hidden_dim",128)),state_dim=train.state_dim,
                             hands=len(train.hands)).to(device)
    import io, hashlib
    initial_bytes=io.BytesIO(); torch.save(model.state_dict(),initial_bytes)
    initial_fp=hashlib.sha256(initial_bytes.getvalue()).hexdigest()
    initialization = "seed:"+str(seed)
    if initialize:
        prev = torch.load(initialize,map_location="cpu",weights_only=True)
        if prev["model_spec"] != model.spec:
            raise ValueError("Pretraining checkpoint architecture does not match")
        model.load_state_dict(prev["model"])
        initialization = sha256_file(initialize)
    optimizer = torch.optim.AdamW(model.parameters(),lr=float(config.get("lr",1e-3)),
                                  weight_decay=float(config.get("weight_decay",1e-4)))
    losses, validation, start, best = [], [], 0, float("inf")
    best_step = None
    if resume:
        if initialize:
            raise ValueError("initialize and resume are mutually exclusive")
        cp = torch.load(resume,map_location="cpu",weights_only=True)
        if (cp["config_fp"] != fingerprint(config) or cp["train_episodes"] != sorted(train_eps)
                or cp.get("val_episodes") != sorted(val_eps) or cp["model_spec"] != model.spec or cp.get("seed")!=seed):
            raise ValueError("Resume configuration/data/model differs from checkpoint")
        if cp.get("provenance") != (provenance or {}):
            raise ValueError("Resume provenance differs")
        if cp.get("data_identity") != data_identity:
            raise ValueError("Resume training data differs from the checkpoint (array content changed)")
        model.load_state_dict(cp["model"]); optimizer.load_state_dict(cp["optimizer"])
        stats=_statistics(cp["stats"]); train.stats=val.stats=stats
        rng.bit_generator.state=cp["rng_state"]
        torch.set_rng_state(cp["torch_rng"])
        start=int(cp["step"]); losses=cp.get("losses",[]); validation=cp.get("validation",[])
        best=float(cp.get("best_validation",float("inf")))
        best_step=cp.get("best_step")
        if config.get("checkpoint_rule") == "best_validation" and best_step is not None:
            _restore_best(resume, out, cp, best_step)
    interval = max(1,int(config.get("checkpoint_interval",250)))
    last_path=out/"last.pt"; selected=last_path
    begun=time.monotonic()
    last_batch=None
    for step in range(start,steps):
        model.train()
        batch=_batch(train,rng.integers(0,len(train),size=batch_size),device)
        prediction=model(batch["state"],batch["image"])
        loss=torch.nn.functional.mse_loss(prediction,batch["target"])
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss at step {step+1}")
        optimizer.zero_grad(set_to_none=True); loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float(config.get("grad_clip",1.0)))
        if not torch.isfinite(norm):
            raise ValueError("Non-finite gradients")
        optimizer.step()
        losses.append({"step":step+1,"loss":float(loss.detach().cpu())})
        last_batch=batch
        if (step+1)%interval == 0 or step+1 == steps:
            model.eval()
            score=None
            if len(val):
                ids=np.linspace(0,len(val)-1,min(len(val),int(config.get("validation_samples",128))),dtype=int)
                with torch.no_grad():
                    vb=_batch(val,ids,device)
                    score=float(torch.nn.functional.mse_loss(model(vb["state"],vb["image"]),vb["target"]).cpu())
                validation.append({"step":step+1,"loss":score})
            improved=score is not None and score < best
            cp={"model_spec":model.spec,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                "step":step+1,"stats":{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in stats.items()},
                "config":config,"config_fp":fingerprint(config),"seed":seed,"rng_state":rng.bit_generator.state,
                "torch_rng":torch.get_rng_state(),"train_episodes":sorted(train_eps),"val_episodes":sorted(val_eps),
                "horizons_frames":list(spec["horizons"]),"losses":losses,"validation":validation,
                "best_validation":min(best,score) if score is not None else best,
                "best_step":step+1 if improved else best_step,"data_identity":data_identity,"provenance":provenance or {}}
            tmp=out/".last.pt.tmp"; torch.save(cp,tmp); os.replace(tmp,last_path)
            if improved:
                best,best_step=score,step+1
                if config.get("checkpoint_rule") == "best_validation":
                    tmp=out/".best.pt.tmp"; torch.save(cp,tmp); os.replace(tmp,out/"best.pt")
            atomic_json(out/"progress.json",{"step":step+1,"steps":steps,"last_loss":losses[-1]["loss"],"validation":score})
    if not last_path.exists():
        if resume and start>=steps:
            import shutil
            if Path(resume).resolve()!=last_path.resolve(): shutil.copy2(resume,last_path)
        else:
            raise ValueError("No checkpoint produced")
    if config.get("checkpoint_rule") == "best_validation":
        selected=out/"best.pt"
        if not selected.is_file():
            raise ValueError("No best-validation checkpoint exists for this run")
    model.eval()
    probe=_batch(train,[0],device)
    restored,cp,_=load_checkpoint(last_path,device)
    with torch.no_grad():
        delta=float((model(probe["state"],probe["image"])-restored(probe["state"],probe["image"])).abs().max().cpu())
    sha=sha256_file(selected)
    restore={"passed":bool(np.isfinite(delta) and delta<=1e-6),"prediction_max_abs_diff":delta,
             "checkpoint_path":str(last_path.resolve()),"checkpoint_sha256":sha256_file(last_path)}
    atomic_json(out/"restore_check.json",restore)
    head=np.mean([x["loss"] for x in losses[:min(20,len(losses))]])
    tail=np.mean([x["loss"] for x in losses[-min(20,len(losses)):]])
    result={"steps":steps,"losses":losses,"validation":validation,"loss_decreased":bool(tail<head),
            "checkpoint_restored":restore["passed"],"checkpoint_path":str(selected.resolve()),"checkpoint_sha256":sha,
            "restore_check":restore,"restore_check_path":str((out/"restore_check.json").resolve()),
            "train_episodes":sorted(train_eps),"val_episodes":sorted(val_eps),"data_fp":fingerprint(data_identity),
            "config_fp":fingerprint(config),"config":config,
            "mode":mode,"seed":seed,"initialization_fp":initial_fp,"initialized_from":initialization,
            "compute_units":steps*batch_size,"compute_measure":"sample_updates","optimizer_updates":steps,
            "elapsed_s":time.monotonic()-begun,"provenance":provenance or {}}
    atomic_json(out/"training.json",result)
    return result


def _predict(model, stats, dataset, ids, device="cpu"):
    torch=_torch()
    dataset.stats=stats
    b=_batch(dataset,ids,device)
    with torch.no_grad():
        pred=model(b["state"],b["image"]).cpu().numpy()
    return pred*stats["target_std"]+stats["target_mean"]


def evaluate_policy(records, episodes, checkpoint, config, *, return_details=False):
    from ..acceptance.baselines import hold,constant_velocity
    from ..acceptance.metrics import errors,subset_masks
    model,cp,stats=load_checkpoint(checkpoint,config.get("device","cpu") if config.get("device")!="auto" else "cpu")
    device=str(next(model.parameters()).device)
    horizon=cp["horizons_frames"]
    ds=TrajectoryDataset([r for r in records if r["episode"] in set(episodes)],horizons=horizon,
                         history=cp["model_spec"]["history"],stride=int(config.get("eval_stride",3)),mode=cp["model_spec"]["mode"],state_fields=cp["config"].get("state_input"))
    out=defaultdict(lambda:defaultdict(list))
    invalid=0
    episode_masks={}
    counts=defaultdict(lambda:defaultdict(int))
    episode_counts={str(ep):0 for ep in episodes}
    if len(set(episodes))!=len(episodes) or set(episodes)-{r["episode"] for r in records}:
        raise ValueError("Evaluation episode identities missing or duplicated")
    batch_size=int(config.get("eval_batch_size",64))
    for start in range(0,len(ds),batch_size):
        ids=list(range(start,min(len(ds),start+batch_size)))
        predictions=_predict(model,stats,ds,ids,device)
        for j,idx in enumerate(ids):
            i,t=ds.locate(idx); rec=ds.records[i]; states=ds.arrays(i)["state"]
            _,_,truth=ds.raw(idx,include_images=False)
            episode_counts[str(rec["episode"])]+=1
            baselines={"model":predictions[j]}
            baselines["hold"]=np.stack([relative_pose(states[t],states[t]) for _ in horizon])
            # Baseline uses only the same causal history, never future observations.
            baselines["constant_velocity"]=np.stack([relative_pose(states[t],constant_velocity(states[t-1:t+1],h)[-1]) for h in horizon])
            for method,pred in baselines.items():
                try:
                    err=errors(pred,truth,ds.hands)
                    if any(not np.isfinite(v).all() for v in err.values()): raise ValueError("Non-finite predicted error")
                except ValueError:
                    invalid+=1
                    continue
                if i not in episode_masks:
                    episode_masks[i]=subset_masks(states,float(rec["fps"]),config.get("subsets",{}))
                masks=episode_masks[i]
                for k,h in enumerate(horizon):
                    for metric,v in err.items():
                        for subset,mask in masks.items():
                            if mask[t]:
                                key=f"{method}/{h}/{metric}/{subset}"
                                out[int(rec["episode"])][key].append(float(v[k]))
                                counts[str(rec["episode"])][key]+=1
    if invalid:
        raise ValueError(f"{invalid} invalid predictions; metrics cannot silently discard them")
    metrics={str(ep):{key:float(np.mean(v)) for key,v in out.get(ep,{}).items()} for ep in episodes}
    if return_details:
        return {"metrics":metrics,"target_counts":dict(counts),"episode_windows":episode_counts,
                "horizons_frames":list(horizon),"target_semantics":sorted({r.get("action_kind","future_state") for r in ds.records}),
                "model_state_input":cp["config"].get("state_input"),"history_frames":cp["model_spec"]["history"]}
    return metrics


def offline_experiment(run_dir, acceptance_path, training_path, *, modes=("state","vision"), fractions=None):
    from ..acceptance.config import load_acceptance
    from ..acceptance.split import read_split,check_split
    from ..acceptance.subsets import split_episodes,nested_fractions
    from ..pipeline.release import read_manifest
    root=Path(run_dir); acc=load_acceptance(acceptance_path); cfg=read_yaml(training_path)
    from ..acceptance.config import _reference_path,_root
    frozen_training=_reference_path(acc.get("interfaces.training_config") or "",Path(acc.path),_root(Path(acc.path)))
    if not frozen_training.is_file() or sha256_file(training_path)!=sha256_file(frozen_training):
        raise ValueError("Training configuration differs from the registered referenced file")
    if set(modes)!={"state","vision"} or len(modes)!=2:
        raise ValueError("Offline acceptance requires both separately trained state and vision models")
    merged=read_json(root/"merged.json")
    accept_dir=root/"acceptance"/acc.version; split_path=accept_dir/"split.parquet"
    split=read_split(str(split_path)); release=read_manifest(str(root/"release/manifest.parquet"))
    problems=check_split(split,release,int(acc.get("split.time_block.gap_s")*1e9),acceptance_version=acc.version,policy_fp=fingerprint(acc.get("split")))
    if problems: raise ValueError("; ".join(problems))
    if {x.acceptance_version for x in split}!={acc.version}: raise ValueError("Split acceptance version is stale")
    rules=read_json(root/"release"/f"train_episodes_{merged['merged_version']}.json")["rule_versions"]
    eps=split_episodes(split,release,merged["merged_version"],acc.get("scope.purpose"),rules)
    if not eps["train"] or not eps["val"] or not eps["test"]:
        raise ValueError("Independent train, validation and test splits are required")
    fps=read_json(Path(merged["merged_root"])/"meta/info.json")["fps"]
    from ..acceptance.metrics import horizons_to_frames
    cfg["horizons_frames"]=horizons_to_frames(acc.get("layer3.horizons_s"),fps)
    cfg["history_frames"]=acc.get("interfaces.history_frames")
    cfg["state_input"]=acc.get("interfaces.state_input")
    cfg["subsets"]=acc.get("layer3.subsets")
    cfg["checkpoint_rule"]=cfg.get("checkpoint_rule","last")
    size=tuple(cfg.get("image_size",[64,64]))
    cache=prepare_cache(merged["merged_root"],merged["repo_id"],cache_dir(root,size,merged["merged_version"]),image_size=size)
    provenance={"acceptance_version":acc.version,"merged_version":merged["merged_version"],
                "split_digest":sha256_file(split_path),"training_config_fp":sha256_file(training_path),
                "manifest_digest":sha256_file(root/"release/manifest.parquet"),
                "dataset_digest":cache["identity"]["source_fp"]}         # content actually read for training/evaluation
    ep_to_row={r.merged_episode:r for r in release if r.included}
    seeds=list(acc.get("layer3.seeds")); runs=[]; results={}; scene_results={}; secondary={}; subset_counts={}
    primary=acc.get("layer3.primary")
    ph=horizons_to_frames([primary["horizon_s"]],fps)[0]
    session_ids=sorted({ep_to_row[e].session_key for e in eps["test"]})
    for mode in modes:
        method="state_only" if mode=="state" else "model"
        method_results=[]
        for seed in seeds:
            folder=accept_dir/"training"/f"{method}_seed{seed}"
            tr=train_policy(cache["episodes"],eps["train"],eps["val"],folder,cfg,mode=mode,seed=seed,provenance=provenance)
            runs.append(tr)
            evaluation=evaluate_policy(cache["episodes"],eps["test"],tr["checkpoint_path"],cfg,return_details=True)
            ev=evaluation["metrics"]
            atomic_json(folder/"test_metrics.json",ev)
            atomic_json(folder/"test_details.json",evaluation)
            secondary[f"{method}:{seed}"]=ev
            subset_counts[f"{method}:{seed}"]={"target_counts":evaluation["target_counts"],"episode_windows":evaluation["episode_windows"]}
            if eps["test_scene"]:
                scene=evaluate_policy(cache["episodes"],eps["test_scene"],tr["checkpoint_path"],cfg,return_details=True)
                scene_results[f"{method}:{seed}"]=scene
            method_results.append(ev)
        for name in (method,"hold","constant_velocity"):
            source_name="model" if name==method else name
            matrix=[]
            for sess in session_ids:
                values=[]
                for ev in method_results:
                    key=f"{source_name}/{ph}/{primary['metric']}/{primary['subset']}"
                    matched=[v[key] for ep,v in ev.items() if ep_to_row[int(ep)].session_key==sess and key in v]
                    if primary["subset"]=="all" and len(matched)!=sum(ep_to_row[e].session_key==sess for e in eps["test"]):
                        raise ValueError(f"Missing primary episode results for session {sess}")
                    if not matched: raise ValueError(f"No primary evaluation targets for session {sess}")
                    values.append(float(np.mean(matched)))
                matrix.append(values)
            results[name]=matrix
    output={**provenance,"session_ids":session_ids,"seed_ids":seeds,"session_errors":results,
            "primary":primary,"training_runs":runs,"test_scene":scene_results,"test_episodes":eps["test"],
            "secondary_metrics":secondary,"subset_counts":subset_counts,
            "cache_identity":cache["identity"],"metric_weighting":"frame mean per episode, episode mean per session, equal session mean",
            "split_methods":sorted({x.method for x in split if x.split=="test"}),
            "code_fingerprint":code_fingerprint(),
            "limitations":["Offline prediction is not robot task success", "Chunk groups do not establish independent capture sessions"]}
    # Nested data curves use validation only; the held-out test is not used to select dataset size.
    curve_fractions=fractions if fractions is not None else acc.get("layer3.data_fraction_curve")
    if curve_fractions:
        curve={"1.0":[]}
        key=f"model/{ph}/{primary['metric']}/{primary['subset']}"
        def curve_entry(seed,ev,subset_eps):
            by_session=defaultdict(list)
            for episode in eps["val"]:
                values=ev.get(str(episode),{})
                if key not in values:
                    if primary["subset"]=="all":
                        raise ValueError("Missing validation episode for the data-fraction curve")
                    continue
                by_session[ep_to_row[episode].session_key].append(values[key])
            if not by_session:
                raise ValueError("No validation targets for the data-fraction curve")
            return {"seed":seed,"validation_error":float(np.mean([np.mean(v) for v in by_session.values()])),
                "episodes":len(subset_eps),"validation_sessions":len(by_session),"metric":primary["metric"],
                "horizon_s":primary["horizon_s"],"subset":primary["subset"]}
        for run in runs:
            if run["mode"]=="vision":
                ev=evaluate_policy(cache["episodes"],eps["val"],run["checkpoint_path"],cfg)
                curve["1.0"].append(curve_entry(run["seed"],ev,eps["train"]))
        subsets=nested_fractions(split,curve_fractions,acc.get("split.seed"))
        by_seg={r.segment_id:r.merged_episode for r in release}
        for f,segments in subsets.items():
            if float(f)==1.0: continue
            subset_eps=sorted(by_seg[s] for s in segments)
            entries=[]
            for seed in seeds:
                folder=accept_dir/"data_curve"/f"fraction{f}_seed{seed}"
                tr=train_policy(cache["episodes"],subset_eps,eps["val"],folder,cfg,mode="vision",seed=seed,provenance=provenance)
                ev=evaluate_policy(cache["episodes"],eps["val"],tr["checkpoint_path"],cfg)
                entries.append(curve_entry(seed,ev,subset_eps))
            curve[str(f)]=entries
        output["data_fraction_curve_validation"]=curve
    atomic_json(accept_dir/"offline_results.json",output)
    return output


def released_episodes(run_dir, merged) -> list[int]:
    """Merged episodes the release published for training. merged.json is written before L2 runs, so its
    existence alone does not mean the data passed L2; the train_episodes file does."""
    version=merged["merged_version"]
    path=Path(run_dir)/"release"/f"train_episodes_{version}.json"
    if not path.is_file():
        raise ValueError(f"Merged version {version} is not released ({path.name} is missing): "
                         "train-smoke uses only episodes that passed L2. Run the pipeline through release first")
    record=read_json(path)
    episodes=record.get("episodes") or []
    if record.get("merged_version")!=version or not episodes:
        raise ValueError(f"{path.name} lists no released episodes for merged version {version}")
    return sorted(int(e) for e in episodes)


def smoke_train(run_dir, training_path, out_dir=None, *, result_path=None, provenance=None):
    """Engineering smoke on the released episodes only. Writes run/smoke.json unless result_path is given."""
    root=Path(run_dir); merged=read_json(root/"merged.json"); cfg=read_yaml(training_path)
    eps=released_episodes(root,merged)
    size=tuple(cfg.get("image_size",[64,64]))
    cache=prepare_cache(merged["merged_root"],merged["repo_id"],cache_dir(root,size,merged["merged_version"]),
                        image_size=size,episodes=eps)
    if sorted(r["episode"] for r in cache["episodes"])!=eps:
        raise ValueError("The training cache does not hold exactly the released episodes")
    out=Path(out_dir or root/"smoke")
    result=train_policy(cache["episodes"],eps,[],out,cfg,seed=int(cfg.get("seed",0)),
                        provenance={"merged_version":merged["merged_version"],"purpose":"engineering_smoke_only",
                                    "dataset_digest":cache["identity"]["source_fp"],"code_fingerprint":code_fingerprint(),
                                    "released_episodes":eps,**(provenance or {})})
    atomic_json(Path(result_path) if result_path else root/"smoke.json",result)
    return result


def acceptance_smoke(run_dir, acceptance_path, steps=2000):
    """Layer-1 smoke with exactly the frozen training interface, recorded under acceptance/<version>/.

    The settings are the registered interfaces.training_config plus the overrides the layer-1 check applies
    (history, state input, horizons); only the engineering budget differs. Using smoke.yaml next to a copy of
    baseline.yaml used to fail that check on batch_size/hidden_dim. Acceptance reads acceptance/<version>/smoke.json
    before run/smoke.json, so a later diagnostic `train-smoke --config` cannot replace this record.
    """
    import yaml
    from ..acceptance.config import load_acceptance,_reference_path,_root
    from ..acceptance.metrics import horizons_to_frames
    if isinstance(steps,bool) or not isinstance(steps,int) or steps<1:
        raise ValueError("steps must be a positive integer")
    root=Path(run_dir); acc=load_acceptance(acceptance_path); merged=read_json(root/"merged.json")
    origin=Path(acc.path).resolve()
    def referenced(key):
        value=acc.get(key)
        if not value:
            raise ValueError(f"{key} is not set in the acceptance configuration")
        path=_reference_path(value,origin,_root(origin))
        if not path.is_file():
            raise ValueError(f"{key} file not found: {path}")
        return path
    registered=read_yaml(referenced("interfaces.training_config"))
    fps=read_yaml(referenced("processing.convert")).get("fps",30)        # the same frame rate the layer-1 check uses
    history=acc.get("interfaces.history_frames")
    if history is None:
        raise ValueError("interfaces.history_frames is not set in the acceptance configuration")
    # Applied exactly as offline_experiment and the layer-1 check apply them: state_input None means the default
    # inputs, whatever the training file says.
    cfg={**registered,"history_frames":history,"state_input":acc.get("interfaces.state_input"),
         "horizons_frames":horizons_to_frames(acc.get("layer3.horizons_s"),fps),
         "steps":steps,"checkpoint_interval":max(1,min(250,steps))}
    folder=root/"acceptance"/acc.version; folder.mkdir(parents=True,exist_ok=True)
    path=folder/"smoke_config.yaml"; path.write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding="utf-8")
    return smoke_train(root,str(path),folder/"smoke",result_path=folder/"smoke.json",
                       provenance={"purpose":"acceptance_layer1_smoke","acceptance_version":acc.version})
