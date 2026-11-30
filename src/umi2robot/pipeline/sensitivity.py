"""Run threshold sensitivity in isolated directories; never mutate the main run."""
from copy import deepcopy
from pathlib import Path
import yaml
from ..configuration import atomic_json
from .jobs import load_experiment,run_experiment


def run_sensitivity(config_path,out_dir,limit=10):
    original=load_experiment(config_path); root=Path(out_dir).resolve();root.mkdir(parents=True,exist_ok=True)
    fields={"image_max_offset_ms":("image","max_offset_ms"),"pose_max_span_ms":("interpolation","pose_max_span_ms"),
            "width_max_span_ms":("interpolation","width_max_span_ms"),"min_segment_s":("segmentation","min_segment_s")}
    results=[]
    for name,(section,key) in fields.items():
        for factor in (.5,1.,2.):
            cfg=deepcopy(original);cfg.pop("config_path",None)
            cfg["convert"][section][key]*=factor
            l1=cfg["qc"]["thresholds"]["L1"]
            if name=="image_max_offset_ms":l1["image_refs"]["max_offset_ms"]*=factor
            elif name=="pose_max_span_ms":l1["interp_span"]["pose_max_ms"]*=factor
            elif name=="width_max_span_ms":l1["interp_span"]["width_max_ms"]*=factor
            else:l1["min_length"]["seconds"]*=factor
            path=root/f"{name}_{factor}";path.mkdir(exist_ok=True)
            cp=path/"experiment.yaml";cp.write_text(yaml.safe_dump(cfg,allow_unicode=True))
            r=run_experiment(str(cp),run_dir=str(path/"run"),until="release",limit=limit)
            results.append({"parameter":name,"factor":factor,"summary":r})
    report={"results":results,"limits":["Retention and conversion are measured here; learning sensitivity requires separate frozen offline evaluations"]}
    atomic_json(root/"sensitivity.json",report)
    return report
