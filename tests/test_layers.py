import os

import numpy as np
import pytest
import yaml

from umi2robot.acceptance.config import freeze, load_acceptance
from umi2robot.acceptance.layers import layer1, layer2, layer3, layer4
from umi2robot.acceptance.artifacts import file_sha256
from umi2robot.acceptance.trials import Trial, outcomes, validate_trials
from umi2robot.pipeline.evidence import expected_versions, load_registry
from umi2robot.pipeline.release import ReleaseRow
from umi2robot.qc.core import load_thresholds

ROOT = os.path.join(os.path.dirname(__file__), "..")
RULES = {"L0": "r", "L1": "r", "L2": "r"}
RESUME = ["interrupt_before_finalize", "crash_after_publish_before_register", "config_change_invalidates",
          "rerun_no_duplicate_episodes"]


@pytest.fixture
def cfg(tmp_path):
    with open(os.path.join(ROOT, "configs", "acceptance", "acc-0.1.yaml"), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["frozen"] = True
    raw["interfaces"].update(training_config="train.yaml", state_input=["gripper_width"])
    (tmp_path / "train.yaml").write_text("steps: 2000\n")
    raw["layer3"]["decision"]["delta_L"] = 0.005
    raw["layer4"]["pilot"]["trials_per_group"] = 6
    raw["layer4"]["sample_size"]["n_conditions"] = 40
    raw["layer4"]["decision"].update(delta_R=0.1, m=0.05, S_min=0.1)
    p = tmp_path / "acc.yaml"
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f, allow_unicode=True)
    freeze(str(p))
    return load_acceptance(str(p))


@pytest.fixture
def unfrozen():
    return load_acceptance(os.path.join(ROOT, "configs", "acceptance", "acc-0.1.yaml"))


def rrow(sid, ep, **kw):
    base = dict(segment_id=sid, recording_id="r", source="realomni", source_file="f", device_version="V3", hand="right",
                task="t", t_start_ns=0, t_end_ns=1, duration_s=60, purpose="realomni_round1", source_fp="a", segment_fp="b",
                l0_verdict="pass", l0_rule_version="r", l0_input_fp="a", l1_verdict="pass", l1_rule_version="r",
                l1_input_fp="b", l2_verdict="pass", l2_rule_version="r", l2_input_version="m1", merged_version="m1",
                merged_episode=ep, included=True)
    base.update(kw)
    return ReleaseRow(**base)


@pytest.fixture
def artifacts(tmp_path):
    import json
    cp=tmp_path/"checkpoint.bin"; cp.write_bytes(b"actual checkpoint test fixture")
    smoke={"steps":2000,"losses":[{"step":i+1,"loss":1/(i+1)} for i in range(2000)],
        "checkpoint_path":str(cp),"checkpoint_sha256":file_sha256(cp),
        "restore_check":{"prediction_max_abs_diff":0.0}}
    resume={}
    for item in RESUME:
        path=tmp_path/f"{item}.json"
        # Recorded like testing/recovery.py does: the code and hands the recovery fixture ran with.
        path.write_text(json.dumps({"item":item,"observed":{"output_count":1},"expected":{"output_count":1},
                                    "code_fingerprint":"code-under-test","hands":["left","right"]}))
        resume[item]={"evidence_path":str(path),"sha256":file_sha256(path)}
    return smoke,resume


# ---------------------------------------------------------------- 第 1 层
def test_layer1_pass_and_each_way_to_fall_short(cfg, unfrozen, artifacts):
    SMOKE, resume = artifacts
    rows = [rrow("a", 0), rrow("b", 1), rrow("c", 2, included=False, exclude_reason="L1 fail")]
    ok = layer1(cfg, rows, "m1", RULES, SMOKE, resume, RESUME)
    assert ok.label == "通过" and ok.acceptance_version == cfg.version
    assert layer1(cfg, rows, "m1", RULES, None, resume, RESUME).label == "证据不足"
    assert layer1(cfg, rows, "m1", RULES, SMOKE, {**resume, RESUME[1]: False}, RESUME).label == "未通过"
    pending = rows + [rrow("d", 3, included=False)]                  # 既没纳入也没写原因
    assert layer1(cfg, pending, "m1", RULES, SMOKE, resume, RESUME).label == "证据不足"
    stale = [rrow("a", 0, l1_rule_version="old")]
    assert layer1(cfg, stale, "m1", RULES, SMOKE, resume, RESUME).label == "未通过"
    pre = layer1(unfrozen, rows, "m1", RULES, SMOKE, resume, RESUME)
    assert pre.label == "证据不足" and pre.details["预试验结果"] == "通过"


# ---------------------------------------------------------------- 第 2 层
def test_layer2_with_only_transform_math_stays_insufficient(cfg):
    reg = load_registry(os.path.join(ROOT, "evidence"))
    exp = expected_versions("realomni", {"adapter_version": "realomni-a0", "tcp_transform": {}}, ["V3"])
    c = layer2(cfg, reg, exp, "V3", "realomni", load_thresholds()["evidence"])
    assert c.label == "证据不足" and c.details["evidence_level"] == "format"
    assert c.details["semantics"]["transform_math"] == "通过" and any("精度未测量" in x for x in c.limits)


# ---------------------------------------------------------------- 第 3 层
def l3_inputs(model_gain, n=30, seeds=3, noise=0.002, seed=0):
    rng = np.random.default_rng(seed)
    base = 0.05 + rng.normal(0, 0.01, n)
    return {"hold": base + 0.02, "constant_velocity": base,
            "state_only": base[:, None] + 0.005 + rng.normal(0, noise, (n, seeds)),
            "model": base[:, None] - model_gain + rng.normal(0, noise, (n, seeds))}


def test_layer3_clear_gain_passes_against_the_strongest_baseline(cfg):
    c = layer3(cfg, l3_inputs(0.02), n_boot=2000)
    assert c.label == "通过" and set(c.details["comparisons"]) == {"hold", "constant_velocity", "state_only"}
    assert all(v["ci_low"] >= 0.005 for v in c.details["comparisons"].values())


def test_layer3_no_gain_fails_and_missing_baseline_is_insufficient(cfg, unfrozen):
    assert layer3(cfg, l3_inputs(-0.01), n_boot=2000).label == "未通过"
    partial = l3_inputs(0.02)
    del partial["state_only"]
    assert layer3(cfg, partial, n_boot=500).label == "证据不足"
    pre = layer3(unfrozen, l3_inputs(0.02), n_boot=500)
    assert pre.label == "证据不足" and any("未冻结" in r for r in pre.reasons)


def test_layer3_flags_non_monotonic_data_curve(cfg):
    c = layer3(cfg, l3_inputs(0.02), n_boot=500, curve={0.1: 0.01, 0.3: 0.004, 1.0: 0.02})
    assert any("不单调" in x for x in c.limits)


# ---------------------------------------------------------------- 第 4 层
def make_trials(p_success, n=120, pilot_n=6, seed=0, blind=True, same_order=False, version="v", seeds=(0,1,2)):
    rng = np.random.default_rng(seed)
    trials, order = [], 0
    for training_seed in seeds:
        for c in range(n):
            groups = ["A", "B", "C"] if same_order else list(rng.permutation(["A", "B", "C"]))
            for g in groups:
                trials.append(Trial(f"t{order}",g,f"c{c}",order,False,bool(rng.random()<p_success[g]),
                    operator_blind=blind,checkpoint_fp=f"ck-{g}-{training_seed}",acceptance_version=version,seed=training_seed))
                order+=1
    for k in range(pilot_n):
        for g in "ABC":
            trials.append(Trial(f"p{order}",g,f"pilot{k}",order,True,k%2==0,checkpoint_fp=f"ck-{g}-0",acceptance_version=version))
            order+=1
    return trials


def training_runs():
    return [{"group":g,"seed":s,"checkpoint_fp":f"ck-{g}-{s}","initialization_fp":f"init-{s}",
        "robot_dataset_fp":"robot-data","interface_fp":"interface","compute_units":100 if g=="A" else 200,
        "compute_measure":"sample_updates","finetune_steps":100 if g!="C" else 200,"checkpoint_rule":"last"}
        for s in (0,1,2) for g in "ABC"]


def test_trial_validation():
    t = make_trials({"A": 0.4, "B": 0.8, "C": 0.4})
    assert validate_trials(t)[0] == []
    assert any("随机化" in p for p in validate_trials(make_trials({"A": .5, "B": .5, "C": .5}, same_order=True))[0])
    t2 = [x for x in t if not (x.condition_id == "c3" and x.group == "C")]
    assert any("c3" in p for p in validate_trials(t2)[0])
    t[0].success, t[0].failure_mode = None, ""
    assert any("失败类型" in p for p in validate_trials(t)[0])
    assert all(not k.startswith("pilot") for k in outcomes(make_trials({"A": .5, "B": .5, "C": .5})))


def test_layer4_needs_both_comparisons(cfg):
    good = layer4(cfg, make_trials({"A": 0.35, "B": 0.9, "C": 0.35},version=cfg.version), training_runs=training_runs())
    assert good.label == "通过" and all(x["mcnemar_p"] < 0.05 for x in good.details["B_vs_C"]["per_seed"])
    compute = layer4(cfg, make_trials({"A": 0.3, "B": 0.85, "C": 0.85},version=cfg.version), training_runs=training_runs())
    assert compute.label != "通过" and any("额外训练" in x for x in compute.limits)
    same = layer4(cfg, make_trials({"A": 0.5, "B": 0.5, "C": 0.5}, seed=3,version=cfg.version), training_runs=training_runs())
    assert same.label != "通过" and "non_inferior_to_A" in same.details


def test_layer4_floor_effect_and_bad_trials_are_insufficient(cfg):
    trials = make_trials({"A": 0.4, "B": 0.8, "C": 0.4})
    for t in trials:
        if t.pilot and t.group == "A":
            t.success = False                                        # A 组 pilot 全失败，比较没有意义
    c = layer4(cfg, trials, n_boot=500)
    assert c.label == "证据不足" and any("pilot 成功率" in r for r in c.reasons)
    mixed = make_trials({"A": 0.4, "B": 0.8, "C": 0.4})
    mixed[0].checkpoint_fp = "other"
    assert layer4(cfg, mixed, n_boot=500).label == "证据不足"
