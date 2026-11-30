"""Regression cases for the false-positive acceptance paths found in review."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from umi2robot.acceptance.artifacts import smoke_problems
from umi2robot.acceptance.config import freeze,load_acceptance
from umi2robot.acceptance.labels import Conclusion
from umi2robot.acceptance.layers import layer2,layer3,layer4,training_controls_problems
from umi2robot.acceptance.metrics import episode_means,errors
from umi2robot.acceptance.report import cover_markdown,write_reports
from umi2robot.acceptance.service import evaluate_run
from umi2robot.acceptance.split import build_split,check_split,near_duplicates
from umi2robot.acceptance.stats import decide,paired_binary_interval
from umi2robot.acceptance.trials import validate_trials,paired
from umi2robot.pipeline.evidence import EvidenceRecord,expected_versions,item_status
from umi2robot.pipeline.sessions import RecordingInfo,assign_sessions,write_sessions,read_sessions
from umi2robot.pipeline.state import fingerprint
from test_acceptance_core import filled,raw_cfg
from test_layers import cfg,l3_inputs,make_trials,training_runs
from test_split import CFG,dataset


def test_freeze_detects_recursively_changed_calibration(tmp_path):
    p=Path(filled(tmp_path))
    raw=yaml.safe_load(p.read_text())
    robot=tmp_path/"robot.yaml"; urdf=tmp_path/"robot.urdf"
    urdf.write_text("<robot name='r'/>")
    robot.write_text("urdf: robot.urdf\n")
    raw["interfaces"]["robot"]="robot.yaml"
    p.write_text(yaml.safe_dump(raw))
    freeze(str(p))
    assert "robot.urdf" in load_acceptance(str(p)).referenced_files
    urdf.write_text("<robot name='changed'/>")
    with pytest.raises(ValueError,match="摘要"):
        load_acceptance(str(p))


def test_freeze_rejects_missing_referenced_file(tmp_path):
    p=Path(filled(tmp_path)); (tmp_path/"train.yaml").unlink()
    with pytest.raises(ValueError,match="引用文件不存在"):
        freeze(str(p))


def test_unknown_physical_config_cannot_be_certified_by_matching_adapter_label():
    cfg={"adapter_version":"unchanged","pose":{"reference":"camera"},
         "timestamp":{"unit":"unknown","semantics":"header","clock":"unknown"}}
    exp=expected_versions("realomni",cfg,["V3"])
    assert exp["clock_relation:realomni"] is None
    assert exp["image_width_sync:realomni"] is None
    assert exp["tcp_params:V3"] is None
    changed=deepcopy(cfg); changed["pose"]["reference"]="fingertips"
    assert exp["reference_point:realomni"]!=expected_versions("realomni",changed,["V3"])["reference_point:realomni"]


def test_unexempt_na_required_evidence_fails_closed(cfg):
    rec=EvidenceRecord("clock_relation:realomni","c","realomni","b","s","m","r","u","不适用","v")
    assert item_status({rec.item:rec},{rec.item:"v"},rec.item)[0]=="证据不足"
    c=layer2(cfg,{rec.item:rec},{rec.item:"v"},"V3","realomni",{"semantics":[rec.item],"accuracy":[]})
    assert c.label=="证据不足"


def test_session_input_change_and_old_table_rejected(tmp_path):
    rs=[RecordingInfo("a","t","c",source_fp="original")]
    assign=assign_sessions(rs)
    rs[0].source_fp="replacement"
    with pytest.raises(ValueError,match="过期"):
        write_sessions(rs,assign,str(tmp_path/"sessions.parquet"))
    assign=assign_sessions(rs); write_sessions(rs,assign,str(tmp_path/"sessions.parquet"))
    assert read_sessions(str(tmp_path/"sessions.parquet"))["a"]["source_fp"]=="replacement"
    import pyarrow as pa,pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist([{"recording_id":"a","session_key":"x"}]),tmp_path/"old.parquet")
    with pytest.raises(ValueError,match="旧会话"):
        read_sessions(str(tmp_path/"old.parquet"))


def test_split_detects_changed_session_and_uniform_old_version():
    rows=dataset(); out,_=build_split(rows,CFG,"version-current",unix_clock_recordings={"rec-unix"})
    assert not check_split(out,rows,0,acceptance_version="version-current",policy_fp=fingerprint(CFG))
    assert any("验收版本" in e for e in check_split(out,rows,0,acceptance_version="next-version"))
    rows[0].session_key="changed"
    assert any("过期" in e for e in check_split(out,rows,0))


def test_enabled_near_duplicate_needs_complete_signatures():
    cfg=deepcopy(CFG); cfg["near_duplicate"]["enabled"]=True
    with pytest.raises(ValueError,match="没有图像签名"):
        build_split(dataset(),cfg,"v",unix_clock_recordings={"rec-unix"})
    with pytest.raises(ValueError,match="缺少签名"):
        near_duplicates({"train":[1]},["train"],["test"],6)
    with pytest.raises(ValueError):
        near_duplicates({"train":[-1],"test":[0]},["train"],["test"],6)


def test_invalid_prediction_never_disappears_from_error_denominator():
    e={"pos_err_m":np.array([0.,np.nan,np.nan])}
    with pytest.raises(ValueError,match="2/3"):
        episode_means(e,np.ones(3,dtype=bool),{"all":np.ones(3,dtype=bool)})
    # Legitimately unavailable future targets can be masked; invalid target is
    # not equivalent to missing prediction on an existing target.
    assert episode_means(e,np.array([True,False,False]),{"all":np.ones(3,dtype=bool)})["all"]["pos_err_m"]==0
    target=np.tile([0,0,0,1,0,0,0,1,0,0.02],(3,1)).astype(float)
    pred=target.copy();pred[1,3:9]=0
    assert np.isnan(errors(pred,target)["rot_err_rad"][1])


def test_layer3_requires_every_registered_seed_and_baseline(cfg):
    x=l3_inputs(.02); x["model"]=np.array(x["model"])[:,:1]
    assert layer3(cfg,x,n_boot=500).label=="证据不足"
    x=l3_inputs(.02); x["state_only"]=np.array(x["model"])*.5
    assert layer3(cfg,x,n_boot=500).label!="通过"
    x=l3_inputs(.02); x["model"][0,0]=np.nan
    assert layer3(cfg,x,n_boot=500).label=="证据不足"


def test_binary_two_pairs_no_longer_produce_certain_gain():
    point,lo,hi=paired_binary_interval([1,1],[0,0])
    assert point==1 and lo<0<hi and hi==1
    assert decide(point,lo,hi,.1)=="证据不足"


def test_strict_default_differs_from_weaker_engineering_rule():
    assert decide(.2,.01,.3,.1)=="证据不足"
    assert decide(.2,.01,.3,.1,"ci_lower_gt_0_and_point_ge_delta")=="通过"


def test_formal_current_version_and_linked_old_pilot(cfg):
    ts=make_trials({"A":.2,"B":.9,"C":.2},version=cfg.version)
    for t in ts:
        if t.pilot:t.acceptance_version="pilot-old"
    args=dict(acceptance_version=cfg.version,pilot_versions=["pilot-old"],seeds=[0,1,2],n_conditions=40,pilot_n=6)
    assert validate_trials(ts,**args)[0]==[]
    ts[0].acceptance_version="formal-old"
    assert any("当前验收版本" in e for e in validate_trials(ts,**args)[0])


def test_formal_condition_count_and_seed_count_are_enforced(cfg):
    ts=make_trials({"A":0,"B":1,"C":0},n=2,version=cfg.version)
    c=layer4(cfg,ts,training_runs=training_runs())
    assert c.label=="证据不足" and any("少于冻结计划" in e for e in c.reasons)
    ts=make_trials({"A":.2,"B":.9,"C":.2},version=cfg.version,seeds=(0,))
    assert any("训练种子" in e for e in layer4(cfg,ts,training_runs=training_runs()).reasons)


def test_missing_pair_and_compute_record_not_silently_ignored(cfg):
    ts=make_trials({"A":.2,"B":.9,"C":.2},version=cfg.version)
    with pytest.raises(ValueError,match="完整配对"):
        paired([t for t in ts if not (t.seed==0 and t.condition_id=="c0" and t.group=="A")],"A","B")
    assert layer4(cfg,ts).label=="证据不足"
    runs=training_runs();runs[2]["compute_units"]=50
    assert any("算力" in p for p in training_controls_problems(runs,ts,cfg))


def test_boolean_smoke_and_positive_failed_report_rejected(tmp_path):
    assert smoke_problems({"steps":2000,"loss_decreased":True,"checkpoint_restored":True})
    c=Conclusion(3,"模型改善", "证据不足",details={"empty_subset":float("nan")})
    assert "待检验主张" in cover_markdown(c) and "能证明" not in cover_markdown(c)
    paths=write_reports([c],tmp_path)
    saved=json.loads(Path(paths["json"]).read_text())
    assert saved[0]["details"]["empty_subset"] is None


def test_missing_real_artifacts_returns_four_insufficient_conclusions(tmp_path):
    cs=evaluate_run(tmp_path)
    assert len(cs)==4 and all(c.label=="证据不足" for c in cs)


def test_full_uint64_signature_range_preserved():
    assert near_duplicates({"a":[1,2**63+1],"b":[2**63+1]},["a"],["b"],0)=={"b"}
    with pytest.raises(ValueError):
        near_duplicates({"a":[2**64],"b":[0]},["a"],["b"],0)


def test_evidence_binds_nested_urdf_and_supports_new_tcp_model(tmp_path):
    urdf=tmp_path/"robot.urdf";urdf.write_text("<robot name='one'/>")
    robot=tmp_path/"robot.yaml";robot.write_text("urdf: robot.urdf\n")
    cfg={"adapter_version":"a","robot":str(robot),"tcp_model":{"translation_m":[0,0,.1],"rotation_xyzw":[0,0,0,1]},
        "pose":{"reference":"camera"},"timestamp":{"unit":"ns","semantics":"exposure","clock":"shared"}}
    before=expected_versions("x",cfg,["V3"])
    assert before["tcp_params:V3"] and before["reference_point:x"]
    urdf.write_text("<robot name='two'/>")
    after=expected_versions("x",cfg,["V3"])
    assert before["tcp_params:V3"]!=after["tcp_params:V3"]
    assert before["reference_point:x"]!=after["reference_point:x"]
    cfg["tcp_model"]["width_dependent"]=True
    assert expected_versions("x",cfg,["V3"])["tcp_params:V3"] is None
    cfg["tcp_model"]["width_coefficient"]=[0,0,.2]
    assert expected_versions("x",cfg,["V3"])["tcp_params:V3"]
    urdf.unlink()
    assert expected_versions("x",cfg,["V3"])["tcp_params:V3"] is None


def test_smoke_interface_defaults_and_engineering_budget_exception():
    from umi2robot.acceptance.artifacts import training_interface_problems
    registered={"steps":30,"hidden_dim":64}
    actual={"steps":2000,"hidden_dim":64,"checkpoint_interval":250,"state_input":["relative_tcp","gripper_width"]}
    smoke={"config":actual,"config_fp":fingerprint(actual)}
    assert not training_interface_problems(smoke,registered)
    for field,value in (("history_frames",3),("horizons_frames",[1,2]),("image_size",[32,32]),("state_input",["gripper_width"]),("lr",.01)):
        changed={**actual,field:value}
        issues=training_interface_problems({"config":changed,"config_fp":fingerprint(changed)},registered)
        assert issues and field in issues[0]
    assert training_interface_problems({"config":actual,"config_fp":"old"},registered)
