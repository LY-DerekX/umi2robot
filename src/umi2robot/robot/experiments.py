"""Generate randomized paired trial plans and append actual observed outcomes."""
from dataclasses import asdict
from pathlib import Path
import numpy as np

from ..configuration import atomic_json,read_json


def trial_plan(acceptance_path,out_path,seed=0):
    from ..acceptance.config import load_acceptance
    cfg=load_acceptance(acceptance_path)
    if cfg.gate(4): raise ValueError("; ".join(cfg.gate(4)))
    n=int(cfg.get("layer4.sample_size.n_conditions"))
    seeds=cfg.get("layer4.seeds") or cfg.get("layer3.seeds")
    rng=np.random.default_rng(seed); plan=[]
    for train_seed in seeds:
        for condition in rng.permutation(n):
            for group in rng.permutation(["A","B","C"]):
                plan.append({"trial_id":f"seed{train_seed}_condition{condition}_{group}","group":str(group),
                             "seed":int(train_seed),"condition_id":f"condition{condition}","order":len(plan),
                             "pilot":False,"acceptance_version":cfg.version})
    atomic_json(out_path,{"acceptance_version":cfg.version,"randomization_seed":seed,"trials":plan,
                          "note":"A plan contains no success/failure labels; record observations separately"})
    return {"path":str(out_path),"trials":len(plan),"conditions_per_seed":n}


def record_trial(path,entry):
    from ..acceptance.trials import Trial,write_trials,read_trials
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    fields=Trial.__dataclass_fields__
    extra=set(entry)-set(fields)
    if extra: raise ValueError(f"Unknown trial fields: {sorted(extra)}")
    trial=Trial(**entry)
    if trial.success is not None and not isinstance(trial.success,bool): raise ValueError("success must be boolean or null for aborted")
    if not trial.acceptance_version or not trial.checkpoint_fp: raise ValueError("Observed trial must bind acceptance and checkpoint")
    if trial.success is not True and not trial.failure_mode: raise ValueError("Failure/abort requires failure_mode")
    rows=read_trials(str(p)) if p.exists() else []
    if any(x.trial_id==trial.trial_id or x.order==trial.order for x in rows): raise ValueError("Duplicate trial ID or execution order")
    rows.append(trial)
    temp=p.with_name(p.name+".tmp")
    write_trials(rows,str(temp)); temp.replace(p)
    return {"file":str(p),"recorded":trial.trial_id,"count":len(rows)}
