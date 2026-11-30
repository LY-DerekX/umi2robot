import os
import shutil

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from umi2robot.acceptance.baselines import check_history, constant_velocity, hold
from umi2robot.acceptance.config import freeze, load_acceptance, validate
from umi2robot.acceptance.labels import Conclusion, combine, from_verdict, gated
from umi2robot.acceptance.metrics import errors, future_targets, horizons_to_frames, subset_masks
from umi2robot.acceptance.stats import decide, mcnemar_exact, sample_size_mcnemar, two_level_bootstrap
from umi2robot.geometry.rotations import rotmat_to_rot6d

ROOT = os.path.join(os.path.dirname(__file__), "..")
ACC = os.path.join(ROOT, "configs", "acceptance", "acc-0.1.yaml")


def raw_cfg():
    with open(ACC, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------- 冻结配置
def test_repo_config_is_valid_and_not_frozen():
    c = load_acceptance(ACC)
    assert c.version.startswith("acc-0.1+") and not c.frozen
    assert "验收配置未冻结，结果只作预试验" in c.gate(1)
    assert "layer3.decision.delta_L" in c.missing(3) and "layer4.decision.delta_R" in c.missing(4)


@pytest.mark.parametrize("path,value", [
    (("split", "fractions"), {"train": 0.8, "val": 0.1, "test": 0.2}),
    (("layer3", "primary", "metric"), "success_rate"),
    (("layer3", "primary", "horizon_s"), 2.0),
    (("layer4", "pilot", "reuse_in_formal"), True),                 # pilot 不能进正式分析
    (("layer4", "checkpoint_rule"), "best_real_success"),           # 不能按真机成功率挑检查点
    (("layer4", "decision", "S_min"), 0.6),
    (("layer3", "decision", "rule"), "point_only"),
    (("sensitivity", "factors"), [1.0]),
])
def test_invalid_configs_are_rejected(path, value):
    raw = raw_cfg()
    d = raw
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = value
    assert validate(raw)


def filled(tmp_path, frozen=True, **override):
    raw = raw_cfg()
    raw["frozen"] = frozen
    raw["interfaces"].update(training_config="train.yaml", state_input=["gripper_width"])
    (tmp_path / "train.yaml").write_text("steps: 2000\n")
    raw["layer3"]["decision"]["delta_L"] = 0.005
    raw["layer4"]["pilot"]["trials_per_group"] = 5
    raw["layer4"]["sample_size"]["n_conditions"] = 30
    raw["layer4"]["decision"].update(delta_R=0.1, m=0.05, S_min=0.1)
    for k, v in override.items():
        raw[k] = v
    p = tmp_path / "acc.yaml"
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f, allow_unicode=True)
    return str(p)


def test_freeze_flow_and_tamper_detection(tmp_path):
    p = filled(tmp_path, frozen=False)
    with pytest.raises(ValueError):
        freeze(p)                                                    # 没标 frozen 不能冻结
    p = filled(tmp_path, frozen=True)
    with pytest.raises(ValueError):
        load_acceptance(p)                                           # 标了冻结但没登记
    v = freeze(p)
    c = load_acceptance(p)
    assert c.version == v and c.frozen and all(c.gate(k) == [] for k in (1, 2, 3, 4))
    with open(p, "a", encoding="utf-8") as f:
        f.write("# 冻结后改了一行\n")
    with pytest.raises(ValueError):
        load_acceptance(p)                                           # 摘要对不上
    p2 = filled(tmp_path, frozen=False)
    with pytest.raises(ValueError):
        load_acceptance(p2)                                          # 同一 version 不能退回未冻结


def test_frozen_but_unfilled_layer_cannot_conclude(tmp_path):
    raw = raw_cfg()
    raw["frozen"] = True
    raw["interfaces"].update(training_config="t.yaml", state_input=["gripper_width"])
    (tmp_path / "t.yaml").write_text("steps: 2000\n")
    raw["layer3"]["decision"]["delta_L"] = 0.005
    p = tmp_path / "acc.yaml"
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f, allow_unicode=True)
    freeze(str(p))
    c = load_acceptance(str(p))
    assert c.gate(3) == [] and c.gate(4)                             # pilot 之前第 4 层不能下结论


# ---------------------------------------------------------------- 标签
def test_verdict_mapping_and_fixable_is_not_a_conclusion():
    assert [from_verdict(v) for v in ("pass", "warn", "fail", "incomplete")] == ["通过", "通过", "未通过", "证据不足"]
    with pytest.raises(ValueError):
        from_verdict("fixable")


def test_combine_and_gate():
    assert combine([]) == "证据不足" and combine(["通过", "证据不足", "未通过"]) == "未通过"
    assert combine(["通过", "证据不足"]) == "证据不足" and combine(["不适用", "不适用"]) == "不适用"
    assert combine(["通过", "不适用"]) == "通过"
    c = gated(Conclusion(layer=3, claim="x", label="通过"), ["验收配置未冻结，结果只作预试验"])
    assert c.label == "证据不足" and c.details["预试验结果"] == "通过"


# ---------------------------------------------------------------- 统计
def test_bootstrap_centers_on_mean_and_covers_truth():
    rng = np.random.default_rng(0)
    d = 0.01 + rng.normal(0, 0.005, (40, 3))
    point, lo, hi = two_level_bootstrap(d, n_boot=4000, seed=1)
    assert abs(point - d.mean()) < 1e-12 and lo < 0.01 < hi and lo > 0


def test_bootstrap_rejects_nan_and_single_session():
    with pytest.raises(ValueError):
        two_level_bootstrap(np.array([[np.nan, 1.0], [1.0, 1.0]]))
    with pytest.raises(ValueError):
        two_level_bootstrap(np.array([[1.0, 2.0]]))


@pytest.mark.parametrize("ci,rule,want", [
    ((0.02, 0.01, 0.03), "ci_lower_gt_0_and_point_ge_delta", "通过"),
    ((0.004, 0.001, 0.008), "ci_lower_gt_0_and_point_ge_delta", "证据不足"),    # 显著但点估计不到门槛，区间覆盖门槛
    ((0.001, -0.002, 0.004), "ci_lower_gt_0_and_point_ge_delta", "未通过"),     # 上界低于门槛
    ((0.02, -0.01, 0.05), "ci_lower_gt_0_and_point_ge_delta", "证据不足"),     # 区间太宽
    ((0.02, 0.006, 0.03), "ci_lower_ge_delta", "通过"),
    ((0.02, 0.004, 0.03), "ci_lower_ge_delta", "证据不足"),
])
def test_three_way_decision(ci, rule, want):
    assert decide(*ci, delta=0.005, rule=rule) == want


def test_mcnemar_and_sample_size():
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(10, 0) - 2 / 1024) < 1e-12
    assert abs(mcnemar_exact(3, 3) - 1.0) < 1e-12
    assert sample_size_mcnemar(0.3, 0.15) == 103                    # 手算：(1.96×√0.3 + 0.8416×√0.2775)² / 0.0225 ≈ 102.3
    with pytest.raises(ValueError):
        sample_size_mcnemar(0.1, 0.2)


# ---------------------------------------------------------------- 指标与基线
def traj(n=40, v=0.01, w_deg=2.0):
    p = np.c_[np.arange(n) * v, np.zeros(n), np.zeros(n)]
    R = Rotation.from_euler("z", np.arange(n)[:, None] * w_deg, degrees=True).as_matrix()
    width = np.linspace(0.02, 0.06, n)
    return np.concatenate([p, rotmat_to_rot6d(R), width[:, None]], axis=1)


def test_constant_velocity_is_exact_on_uniform_motion_and_hold_is_not():
    s = traj()
    h = 5
    target, mask = future_targets(s, h)
    mask[0] = False                                                  # 第 0 帧没有历史
    e_cv = errors(constant_velocity(s, h), target)
    e_hold = errors(hold(s, h), target)
    assert np.nanmax(e_cv["pos_err_m"][mask]) < 1e-9 and np.nanmax(e_cv["rot_err_rad"][mask]) < 1e-9
    assert np.allclose(e_hold["pos_err_m"][mask], 0.05)              # 5 帧 × 0.01 m
    assert np.allclose(e_hold["rot_err_rad"][mask], np.deg2rad(10))
    assert not mask[-h:].any()


def test_horizons_subsets_and_history_rule():
    assert horizons_to_frames([0.0333, 0.5, 1.0], 30) == [1, 15, 30]
    with pytest.raises(ValueError):
        horizons_to_frames([0.01, 0.02], 30)                        # 都变成 1 帧
    s = traj()
    s[20:, :3] = s[20, :3]                                           # 后半段静止
    s[30:33, 9] = [0.02, 0.06, 0.02]                                 # 一次开合
    m = subset_masks(s, 30, {"moving": {"speed_min_mps": 0.05}, "static": {"speed_max_mps": 0.01},
                             "gripper_event": {"width_rate_min_mps": 0.05, "window_s": 0.2}})
    assert m["moving"][:19].all() and m["static"][22:].all() and m["gripper_event"][31] and not m["gripper_event"][5]
    assert check_history(1, ["hold", "constant_velocity"]) and check_history(2, ["hold", "constant_velocity"]) == []
