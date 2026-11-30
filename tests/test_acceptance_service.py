"""End-to-end report assembly from real artifact files, without an ML SDK."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from umi2robot.acceptance.artifacts import file_sha256
from umi2robot.acceptance.config import _reference_path,_root,load_acceptance
from umi2robot.acceptance.service import evaluate_run
from umi2robot.acceptance.split import build_split,write_split
from umi2robot.configuration import atomic_json,read_yaml
from umi2robot.convert.writer import LEROBOT_COMMIT
from umi2robot.labels import INSUFF_L, PASS_L
from umi2robot.pipeline.release import write_manifest
from umi2robot.pipeline.state import digest_path,fingerprint
from umi2robot.pipeline.sessions import RecordingInfo,assign_sessions,write_sessions
from test_layers import cfg,artifacts,rrow


def make_run(root,cfg,artifacts):
    smoke,resume=artifacts
    def ref(key):return _reference_path(cfg.get(key),Path(cfg.path),_root(Path(cfg.path)))
    source=read_yaml(ref("processing.source"));qc=read_yaml(ref("processing.qc"));convert=read_yaml(ref("processing.convert"))
    atomic_json(root/"config.json",{"source":source,"qc":qc,"convert":convert})
    published=root/"published"           # stands in for the released dataset whose content the claims bind
    atomic_json(published/"meta/info.json",{"fps":30})
    # What a real merged manifest records and layer 1 compares with the frozen declarations.
    hands=list(cfg.get("scope.hands"))
    episodes=[{"episode_index":i,"segment_id":f"s{i}","source":{"hands":hands},
               "versions":{"view":f"{cfg.get('interfaces.dataset_view')}+0123456789abcdef0123"}} for i in range(40)]
    atomic_json(published/"_umi2robot.json",{"lerobot_commit":LEROBOT_COMMIT,"episodes":episodes})
    dataset=digest_path(str(published))
    atomic_json(root/"merged.json",{"merged_version":"m1","merged_root":str(published),"repo_id":"local/test","merged_digest":dataset,
                                   "code_fingerprint":"code-under-test"})
    rule=qc["version"]+"+"+hashlib.sha256(json.dumps(qc,sort_keys=True,default=str).encode()).hexdigest()[:8]
    recs=[RecordingInfo(f"r{i}","task","c",device_id="device",t_start_ns=i*4_000_000_000_000,clock_domain="unix",source_fp=f"fp{i}") for i in range(40)]
    assignments=assign_sessions(recs)
    write_sessions(recs,assignments,str(root/"sessions.parquet"))
    rows=[]
    for i,rec in enumerate(recs):
        a=assignments[rec.recording_id]
        rows.append(rrow(f"s{i}",i,recording_id=rec.recording_id,task="task",source_fp=rec.source_fp,l0_input_fp=rec.source_fp,
            t_start_ns=rec.t_start_ns,t_end_ns=rec.t_start_ns+60_000_000_000,session_key=a.session_key,session_method=a.session_method,
            l0_rule_version=rule,l1_rule_version=rule,l2_rule_version=rule))
    (root/"release").mkdir();write_manifest(rows,str(root/"release/manifest.parquet"))
    atomic_json(root/"release/train_episodes_m1.json",{"merged_version":"m1","episodes":list(range(40)),
                                                       "rule_versions":{"L0":rule,"L1":rule,"L2":rule}})
    smoke["provenance"]={"merged_version":"m1","dataset_digest":dataset}
    smoke["config"]={**read_yaml(ref("interfaces.training_config")),"state_input":cfg.get("interfaces.state_input"),
        "history_frames":cfg.get("interfaces.history_frames")}
    smoke["config_fp"]=fingerprint(smoke["config"])
    atomic_json(root/"smoke.json",smoke);atomic_json(root/"resume_checks.json",resume)
    accept=root/"acceptance"/cfg.version;accept.mkdir(parents=True)
    rng=np.random.default_rng(4)
    signatures={r.segment_id:[int(x) for x in rng.integers(0,2**64,size=3,dtype=np.uint64)] for r in rows}
    split,summary=build_split(rows,cfg.get("split"),cfg.version,unix_clock_recordings={r.recording_id for r in rows},signatures=signatures)
    write_split(split,str(accept/"split.parquet"));atomic_json(accept/"signatures.json",signatures)
    summary.update(acceptance_version=cfg.version,merged_version="m1",manifest_digest=file_sha256(root/"release/manifest.parquet"),sessions_digest=file_sha256(root/"sessions.parquet"))
    atomic_json(accept/"split_summary.json",summary)
    sessions=sorted({x.session_key for x in split if x.split=="test"});n=len(sessions)
    assert n>=3
    by_id={r.segment_id:r for r in rows}
    test_eps=sorted(by_id[x.segment_id].merged_episode for x in split if x.split=="test")
    provenance={"acceptance_version":cfg.version,"merged_version":"m1","split_digest":file_sha256(accept/"split.parquet"),
        "manifest_digest":file_sha256(root/"release/manifest.parquet"),"training_config_fp":file_sha256(ref("interfaces.training_config")),
        "dataset_digest":dataset}
    runs=[]
    for mode in ("state","vision"):
        for seed in (0,1,2):
            cp=accept/f"{mode}{seed}.pt";cp.write_bytes(f"test artifact {mode}{seed}".encode())
            runs.append({"mode":mode,"seed":seed,"checkpoint_path":str(cp),"checkpoint_sha256":file_sha256(cp),"provenance":provenance})
    offline={**provenance,"primary":cfg.get("layer3.primary"),"session_ids":sessions,"seed_ids":[0,1,2],"test_episodes":test_eps,
        "session_errors":{"model":np.full((n,3),.01).tolist(),"state_only":np.full((n,3),.03).tolist(),"hold":np.full((n,1),.05).tolist(),"constant_velocity":np.full((n,1),.04).tolist()},"training_runs":runs}
    atomic_json(accept/"offline_results.json",offline)
    return accept,offline


def test_report_service_passes_only_proven_layers_and_rejects_reused_result(tmp_path,cfg,artifacts):
    root=tmp_path/"run";root.mkdir()
    accept,offline=make_run(root,cfg,artifacts)
    reports=evaluate_run(root,cfg.path)
    assert [c.label for c in reports]==["通过","证据不足","通过","证据不足"], [c.reasons for c in reports]
    offline["split_digest"]="old"
    atomic_json(accept/"offline_results.json",offline)
    reports=evaluate_run(root,cfg.path)
    assert reports[2].label=="证据不足" and any("split_digest" in r for r in reports[2].reasons)


def test_changed_or_deleted_dataset_cannot_keep_engineering_or_offline_conclusions(tmp_path,cfg,artifacts):
    # Metadata, versions and checkpoints alone used to pass layers 1 and 3 without any dataset.
    root=tmp_path/"run";root.mkdir()
    make_run(root,cfg,artifacts)
    assert [c.label for c in evaluate_run(root,cfg.path)][::2]==[PASS_L,PASS_L]
    info=root/"published/meta/info.json"
    info.write_text(info.read_text().replace("30","15"))
    reports=evaluate_run(root,cfg.path)
    for c in (reports[0],reports[2]):
        assert c.label==INSUFF_L and any("合并库" in r for r in c.reasons), c.reasons
    import shutil
    shutil.rmtree(root/"published")
    reports=evaluate_run(root,cfg.path)
    assert reports[0].label==reports[2].label==INSUFF_L
    assert reports[2].details["artifacts"]["merged_digest"]


def test_report_service_recomputes_near_duplicate_filter(tmp_path,cfg,artifacts):
    root=tmp_path/"run";root.mkdir()
    accept,offline=make_run(root,cfg,artifacts)
    signatures=json.loads((accept/"signatures.json").read_text())
    signatures={k:[0,0,0] for k in signatures}
    atomic_json(accept/"signatures.json",signatures)
    reports=evaluate_run(root,cfg.path)
    assert reports[2].label=="证据不足"
    assert any("重新计算" in r for r in reports[2].reasons)


@pytest.mark.parametrize("experiment, acceptance", [
    ("experiments/realomni_v4_family_approx.yaml", "acceptance/acc-v4-family-approx-0.1.yaml"),
    ("experiments/realomni_known_v4_d984ac_approx.yaml", "acceptance/acc-v4-approx-0.1.yaml"),
])
def test_a_run_from_project_relative_configs_binds_to_the_acceptance_that_references_them(experiment, acceptance):
    # A run records its configs with file references made absolute; the acceptance configuration references the files,
    # which keep them relative to the project. Layer 1 compared the two literally, so no real run could ever be bound:
    # "本次处理配置与冻结验收引用的 QC/convert 内容不一致" on every dataset made from the shipped configs.
    from umi2robot.acceptance.service import _config_file, _source_normalized
    from umi2robot.configuration import config_path, resolve_convert_paths, resolve_source_paths
    from umi2robot.pipeline.jobs import load_experiment
    run = load_experiment(config_path(experiment))
    acc = load_acceptance(str(config_path(acceptance)))
    source_file, convert_file = _config_file(acc, "processing.source"), _config_file(acc, "processing.convert")
    assert read_yaml(_config_file(acc, "processing.qc")) == run["qc"]
    assert read_yaml(convert_file) != run["convert"]                     # the literal comparison that used to be made
    assert resolve_convert_paths(read_yaml(convert_file), Path(convert_file).parent) == run["convert"]
    resolved = resolve_source_paths(read_yaml(source_file), Path(source_file).parent)
    assert _source_normalized(resolved) == _source_normalized(run["source"])
    assert Path(run["convert"]["empirical_alignment"]["basis"]).is_absolute() and Path(run["source"]["tcp_model_file"]).is_file()
