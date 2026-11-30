"""Read a run's artifacts and produce four independent, fail-closed conclusions.

No SDK or torch dependency is required for report generation. Missing real-world
measurements remain evidence-insufficient; report generation never fabricates
semantic calibration or robot trial results.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace,asdict
from pathlib import Path

from ..configuration import read_json, read_yaml, resolve_path, config_path, resolve_source_paths, resolve_convert_paths
from ..labels import INSUFF_L, PASS_L
from ..pipeline.evidence import load_registry, expected_versions
from ..qc.limits import opening_limits
from ..pipeline.release import read_manifest, effective_hours_by_task
from ..pipeline.sessions import read_sessions
from ..pipeline.state import digest_path, fingerprint
from .artifacts import (RESUME_ITEMS, file_sha256, check_file, training_interface_problems,
                        dataset_declaration_problems, episode_hands)
from .config import load_acceptance, _reference_path, _root
from .labels import Conclusion, combine
from .layers import layer1, layer2, layer3, layer4
from .split import read_split, check_split, coverage, build_split
from .trials import read_trials


def _missing(layer,cfg,reason):
    return Conclusion(layer,"该层所述能力尚未获得充分证据",INSUFF_L,[str(reason)],[],{},cfg.version)


def _read_optional(path,default=None):
    return read_json(path) if path.is_file() else default


def _config_file(cfg,key):
    value=cfg.get(key)
    if not isinstance(value,str) or not value:
        raise ValueError(f"配置未填写 {key}")
    return _reference_path(value,Path(cfg.path).resolve(),_root(Path(cfg.path).resolve()))


def _source_normalized(source):
    # Location does not change physical meanings; all other source fields do.
    return {k:v for k,v in source.items() if k!="root"}


def _dataset_binding(merged):
    """The released dataset the claims refer to must still exist with its registered content.

    Returns (current digest, problems). Binding is checked, not results recomputed.
    """
    path,want=merged.get("merged_root"),merged.get("merged_digest")
    if not path or not want:
        return None,["合并库没有登记位置或内容摘要，无法确认结论对应的实际数据"]
    if not (Path(path)/"_umi2robot.json").is_file():
        return None,[f"合并库不存在或不完整：{path}"]
    got=digest_path(str(path))
    return got,([] if got==want else ["合并库内容与发布时登记的摘要不一致"])


def _insufficient(c,problems):
    # Missing evidence can lower a pass, never soften an observed failure.
    return replace(c,label=combine([c.label,INSUFF_L]),reasons=c.reasons+list(problems)) if problems else c


def _offline_problems(data,cfg,root,split_path,split,rows,merged_version,merged_digest=None):
    p=[]
    expected={"acceptance_version":cfg.version,"merged_version":merged_version,
        "split_digest":file_sha256(split_path),
        "manifest_digest":file_sha256(root/"release/manifest.parquet"),
        "training_config_fp":file_sha256(_config_file(cfg,"interfaces.training_config")),
        "dataset_digest":merged_digest}
    for key,value in expected.items():
        if data.get(key)!=value:
            p.append(f"离线结果的 {key} 与当前产物不一致")
    if data.get("primary")!=cfg.get("layer3.primary"):
        p.append("离线结果的主指标与冻结计划不一致")
    if data.get("seed_ids")!=cfg.get("layer3.seeds"):
        p.append("离线结果的训练种子与冻结计划不一致")
    by_id={r.segment_id:r for r in rows}
    test=[by_id[x.segment_id] for x in split if x.split=="test"]
    sessions=sorted({r.session_key for r in test})
    if data.get("session_ids")!=sessions:
        p.append("离线会话顺序/覆盖与实际独立测试切分不一致")
    if sorted(data.get("test_episodes",[]))!=sorted(r.merged_episode for r in test):
        p.append("离线结果未覆盖实际测试 episode")
    if any(r.session_method!="device_time" for r in test):
        p.append("主测试含 chunk 等未核实会话，不能验证独立采集会话泛化")
    if any(x.method=="time_block" and x.split=="test" for x in split):
        p.append("主测试使用同会话时间块，不能替代独立会话验收")
    runs=data.get("training_runs") or []
    keys={(r.get("mode"),r.get("seed")) for r in runs}
    need={(m,s) for m in ("state","vision") for s in cfg.get("layer3.seeds")}
    if keys!=need or len(runs)!=len(need):
        p.append("缺少每个模型/基线和冻结种子的实际训练记录")
    for run in runs:
        if not check_file(run.get("checkpoint_path"),run.get("checkpoint_sha256") or run.get("sha256")):
            p.append("离线训练检查点不存在或哈希不匹配")
        for key,value in expected.items():
            if (run.get("provenance") or {}).get(key)!=value:
                p.append(f"离线训练 provenance.{key} 与当前产物不一致")
    return list(dict.fromkeys(p))


def evaluate_run(run_dir, acceptance_path=None, registry_dir=None) -> list[Conclusion]:
    """Return layers 1..4; malformed/missing run artifacts fail closed per layer.

    A tampered frozen configuration raises immediately. Artifacts are read at
    run root or acceptance/<full acceptance version>/; no mutation occurs.
    """
    cfg=load_acceptance(acceptance_path)
    root=Path(run_dir).resolve(); accept=root/"acceptance"/cfg.version
    def artifact(name):
        p=accept/name
        return p if p.is_file() else root/name
    reports=[]; rows=[]; versions={}; merged_version=""; run_cfg={}; qc={}; source={}; processing_bound=False
    merged={}; dataset_issues=["缺少合并库记录"]; smoke=None; offline_path=None
    try:
        rows=read_manifest(str(root/"release/manifest.parquet"))
        merged=_read_optional(root/"merged.json",{})
        merged_version=merged.get("merged_version","")
        if not merged_version:
            raise ValueError("缺少当前合并库版本")
        _,dataset_issues=_dataset_binding(merged)
        run_cfg=read_json(root/"config.json")
        qc=read_yaml(_config_file(cfg,"processing.qc"))
        # A run records its source and conversion configs with their file references made absolute; the referenced
        # files keep them relative to the project. Resolve them the same way before comparing, or no run made from
        # relative paths could ever be bound to its acceptance configuration.
        source_file,convert_file=_config_file(cfg,"processing.source"),_config_file(cfg,"processing.convert")
        source=resolve_source_paths(read_yaml(source_file),Path(source_file).parent)
        convert=resolve_convert_paths(read_yaml(convert_file),Path(convert_file).parent)
        if qc!=run_cfg.get("qc") or convert!=run_cfg.get("convert"):
            raise ValueError("本次处理配置与冻结验收引用的 QC/convert 内容不一致")
        if _source_normalized(source)!=_source_normalized(run_cfg.get("source",{})):
            raise ValueError("本次数据源配置与冻结引用不一致")
        processing_bound=True
        qc_digest=hashlib.sha256(json.dumps(qc,sort_keys=True,default=str).encode()).hexdigest()[:8]
        versions={stage:f"{qc['version']}+{qc_digest}" for stage in ("L0","L1","L2")}
        smoke=_read_optional(artifact("smoke.json"))
        resume=_read_optional(artifact("resume_checks.json"),{})
        # What layer 1 declares (LeRobot commit, stored view, hands) is compared with the released dataset itself,
        # and recovery evidence with the code and hands that built it.
        manifest=_read_optional(Path(merged["merged_root"])/"_umi2robot.json",{}) if merged.get("merged_root") else {}
        failed,missing=dataset_declaration_problems(cfg,manifest)
        built_by=merged.get("code_fingerprint")
        if not built_by:
            missing.append("合并库记录缺少构建代码指纹，无法核对续跑验收记录")
        dataset_hands=episode_hands((manifest.get("episodes") or [None])[0]) or None
        c=layer1(cfg,rows,merged_version,versions,smoke,resume,list(RESUME_ITEMS),code_fingerprint=built_by,
                 hands=dataset_hands,declaration_failures=failed,declaration_missing=missing)
        # Missing or stale evidence can lower a pass, never soften an observed failure (_insufficient).
        if smoke and (smoke.get("provenance") or {}).get("merged_version")!=merged_version:
            c=_insufficient(c,["冒烟检查点不属于当前合并库"])
        if smoke:
            from .metrics import horizons_to_frames
            frozen_training=read_yaml(_config_file(cfg,"interfaces.training_config"))
            overrides={"history_frames":cfg.get("interfaces.history_frames"),"state_input":cfg.get("interfaces.state_input"),
                "horizons_frames":horizons_to_frames(cfg.get("layer3.horizons_s"),convert.get("fps",30))}
            interface_issues=training_interface_problems(smoke,frozen_training,overrides)
            if cfg.get("interfaces.action_processor")!="rel-tcp-v1":
                interface_issues.append("冒烟模型使用 rel-tcp-v1，与冻结动作处理器不符")
            if interface_issues:
                c=_insufficient(c,interface_issues)
            if (smoke.get("provenance") or {}).get("dataset_digest")!=merged.get("merged_digest"):
                c=_insufficient(c,["冒烟训练读取的数据没有绑定当前合并库内容"])
        c=_insufficient(c,dataset_issues)
        outcomes=_read_optional(root/"release"/"outcomes.json",{}) or {}
        if outcomes.get("merged_version")!=merged_version:
            outcomes={}                                   # written by another release attempt, not this dataset's
        on_review=[x for x in outcomes.get("recordings",[]) if x.get("status")=="excluded_on_review"]
        c.details.update(effective_hours_by_task=effective_hours_by_task(rows),
                         included_segments=sum(r.included for r in rows),excluded_segments=sum(not r.included for r in rows),
                         excluded_recordings_on_review=len(on_review))
        if on_review:
            c=replace(c,limits=c.limits+[f"{len(on_review)} 份录制按复核清单排除，未进入 QC（原因见 release/outcomes.json）"])
        reports.append(c)
    except (OSError,ValueError,KeyError,TypeError) as e:
        reports.append(_missing(1,cfg,e))
    try:
        if not rows or not source or not qc or not processing_bound:
            raise ValueError("缺少当前发布清单/数据源/QC 记录")
        if registry_dir is None:
            registry_dir=run_cfg.get("evidence_dir")
            if registry_dir:
                registry_dir=resolve_path(registry_dir,Path(run_cfg.get("config_path",cfg.path)).parent)
            else:
                registry_dir=_root(Path(cfg.path).resolve())/"evidence"
        registry=load_registry(str(registry_dir))
        scoped=sorted({(r.source,r.device_version) for r in rows if r.included})
        if not scoped:
            raise ValueError("没有纳入训练的来源/设备可核对")
        sub=[]
        # The same base the pipeline used for the manifest's evidence items, not the current working directory.
        evidence_base=Path(run_cfg.get("config_path",cfg.path)).parent
        for src,device in scoped:
            exp=expected_versions(src,run_cfg.get("source",source),[device],opening=opening_limits(qc.get("thresholds")),
                                  base_dir=evidence_base)
            sub.append(layer2(cfg,registry,exp,device,src,qc["evidence"]))
        c=Conclusion(2,"实际纳入训练的所有来源/设备的物理语义已核实",combine([x.label for x in sub]),
            [r for x in sub for r in x.reasons],[r for x in sub for r in x.limits],
            {"by_scope":[x.to_dict() for x in sub]},cfg.version)
        reports.append(c)
    except (OSError,ValueError,KeyError,TypeError) as e:
        reports.append(_missing(2,cfg,e))
    try:
        if not rows or not versions:
            raise ValueError("没有通过绑定检查的发布数据")
        sessions=read_sessions(str(root/"sessions.parquet"))
        for r in rows:
            if not r.included:
                continue
            rec=sessions.get(r.recording_id)
            if rec is None or (rec["session_key"],rec["session_method"],rec["source_fp"])!=(r.session_key,r.session_method,r.source_fp):
                raise ValueError("发布清单与当前会话表或源文件指纹不匹配")
        split_path=artifact("split.parquet"); split=read_split(str(split_path))
        problems=check_split(split,rows,int(cfg.get("split.time_block.gap_s")*1e9),
            acceptance_version=cfg.version,policy_fp=fingerprint(cfg.get("split")))
        if problems:
            raise ValueError("；".join(problems))
        summary=read_json(artifact("split_summary.json"))
        for key,value in {"acceptance_version":cfg.version,"merged_version":merged_version,
                "manifest_digest":file_sha256(root/"release/manifest.parquet"),
                "sessions_digest":file_sha256(root/"sessions.parquet")}.items():
            if summary.get(key)!=value:
                raise ValueError(f"切分检查记录 {key} 与当前输入不匹配")
        signatures=_read_optional(artifact("signatures.json"))
        unix={k for k,v in sessions.items() if v.get("clock_domain")=="unix"}
        rebuilt,recheck=build_split(rows,cfg.get("split"),cfg.version,unix_clock_recordings=unix,signatures=signatures)
        if [asdict(x) for x in split]!=[asdict(x) for x in rebuilt]:
            raise ValueError("保存切分与当前输入重新计算的防泄漏切分不一致")
        if cfg.get("split.near_duplicate.enabled") and summary.get("near_duplicate_checked")!=recheck.get("near_duplicate_checked"):
            raise ValueError("近重复检查记录与重算结果不一致")
        offline_path=artifact("offline_results.json")
        data=read_json(offline_path)
        problems=dataset_issues+_offline_problems(data,cfg,root,split_path,split,rows,merged_version,merged.get("merged_digest"))
        if problems:
            raise ValueError("；".join(problems))
        c=layer3(cfg,data.get("session_errors",{}),curve=data.get("data_fraction_curve_validation"))
        c.details.update(coverage=coverage(split,rows),test_scene=data.get("test_scene",{}),
            secondary_metrics=data.get("secondary_metrics",{}),subset_counts=data.get("subset_counts",{}),
            session_ids=data.get("session_ids"),split_digest=data.get("split_digest"))
        c.limits+=data.get("limitations",[])
        c.limits.append("误差数值由记录的评估代码在绑定的数据、切分与检查点上算出；验收只核对这些绑定，未独立重算误差")
        reports.append(c)
    except (OSError,ValueError,KeyError,TypeError) as e:
        reports.append(_missing(3,cfg,e))
    try:
        trials=read_trials(str(artifact("trials.parquet")))
        runs=_read_optional(artifact("training_runs.json"))
        if isinstance(runs,dict):
            if runs.get("acceptance_version")!=cfg.version:
                raise ValueError("机器人训练记录不是当前验收版本")
            runs=runs.get("runs")
        for run in runs or []:
            if not check_file(run.get("checkpoint_path"),run.get("checkpoint_fp")):
                raise ValueError("真机训练检查点不存在或哈希不匹配")
            logs=run.get("logs") or []
            if len(logs)!=(1 if run.get("group")=="A" else 2):
                raise ValueError("缺少 A/B/C 各阶段实际训练日志")
            measured=[]
            for path in logs:
                if not check_file(path,(run.get("log_sha256") or {}).get(path)):
                    raise ValueError("真机训练日志不存在或哈希不匹配")
                record=read_json(path); measured.append(record)
                if not check_file(record.get("checkpoint_path"),record.get("checkpoint_sha256")):
                    raise ValueError("真机分阶段训练日志的检查点失效")
                config=record.get("config") or {}
                if record.get("config_fp")!=fingerprint(config) or record.get("compute_units")!=record.get("steps",0)*config.get("batch_size",0):
                    raise ValueError("实测训练步数/批量与算力记录不一致")
                if (record.get("provenance") or {}).get("acceptance_version")!=cfg.version:
                    raise ValueError("分阶段训练不属于当前验收版本")
            if sum(r["compute_units"] for r in measured)!=run.get("compute_units"):
                raise ValueError("分阶段算力合计与组别记录不符")
            final=measured[0]
            if final.get("checkpoint_sha256")!=run.get("checkpoint_fp") or final.get("steps")!=run.get("finetune_steps"):
                raise ValueError("正式检查点或微调步数与训练日志不符")
        reports.append(layer4(cfg,trials,training_runs=runs))
    except (OSError,ValueError,KeyError,TypeError) as e:
        reports.append(_missing(4,cfg,e))
    # Every conclusion names the exact artifacts it was derived from.
    artifacts={"merged_root":merged.get("merged_root"),"merged_digest":merged.get("merged_digest"),
               "smoke_sha256":file_sha256(artifact("smoke.json")) if artifact("smoke.json").is_file() else None,
               "smoke_code_fingerprint":((smoke or {}).get("provenance") or {}).get("code_fingerprint"),
               "offline_results_sha256":file_sha256(offline_path) if offline_path and offline_path.is_file() else None}
    if offline_path and offline_path.is_file():
        artifacts["offline_code_fingerprint"]=read_json(offline_path).get("code_fingerprint")
    for c in reports:
        c.details["frozen_files"]=cfg.referenced_files
        c.details["artifacts"]=artifacts
    return reports


def write_reports(conclusions, output_dir):
    from .report import write_reports as write
    return write(conclusions,output_dir)
