"""四层验收的结论（v0.3）。每层分别下结论，互不替代。完成实验不等于验收通过，证据不足也不等于数据无效。

每个函数只做判定，输入是已经算好的事实（发布清单、证据登记、各会话的误差、试验记录），
输出一个 Conclusion。配置未冻结或该层参数没填时，结论最多是“证据不足”（labels.gated）。
"""
from __future__ import annotations

import numpy as np

from ..labels import FAIL_L, INSUFF_L, PASS_L
from ..pipeline.evidence import item_status
from ..pipeline.release import evidence_level, training_episodes
from .baselines import check_history
from .artifacts import smoke_problems, resume_item_problems, resume_binding_problems
from .config import AcceptanceConfig
from .labels import Conclusion, combine, gated
from .stats import decide, mcnemar_exact, paired_binary_interval, two_level_bootstrap
from .trials import paired, pilot_rate, validate_trials


# ---------------------------------------------------------------- 第 1 层：格式与工程
def layer1(cfg: AcceptanceConfig, rows: list, merged_version: str, rule_versions: dict, smoke: dict | None,
           resume: dict | None, resume_items: list[str], smoke_steps: int = 2000, *, code_fingerprint: str | None = None,
           hands: list | None = None, declaration_failures=(), declaration_missing=()) -> Conclusion:
    """读取实测损失、检查点哈希/恢复差值和续跑产物，不接受仅手填布尔承诺。

    code_fingerprint/hands：构建本数据集的代码与手配置，续跑记录须与之一致（不一致为证据不足）。
    declaration_failures/missing：冻结声明（LeRobot 版本、库内视图、手）与数据集清单的矛盾/无法核对项，
    由 service 从实际产物算出；矛盾为未通过，无法核对为证据不足。
    """
    labels, reasons = [], []
    try:
        eps = training_episodes(rows, merged_version, cfg.get("scope.purpose"), rule_versions)
        labels.append(PASS_L if eps else INSUFF_L)
        if not eps:
            reasons.append("没有纳入训练的 episode")
    except ValueError as e:
        labels.append(FAIL_L)
        reasons.append(str(e))
    open_rows = [r.segment_id for r in rows if not r.included and not r.exclude_reason]
    if open_rows:
        labels.append(INSUFF_L)
        reasons.append(f"{len(open_rows)} 个片段既没纳入也没写剔除原因（含未处理的 fixable）")
    smoke_issues=smoke_problems(smoke,smoke_steps)
    labels.append(PASS_L if not smoke_issues else INSUFF_L if not smoke else FAIL_L)
    reasons+=smoke_issues
    resume=resume or {}
    for item in resume_items:
        if item not in resume:
            labels.append(INSUFF_L)
            reasons.append(f"续跑验收 {item} 没有记录")
        else:
            issues=resume_item_problems(item,resume[item])
            if issues:
                labels.append(FAIL_L)
                reasons+=issues
            else:
                stale=resume_binding_problems(item,resume[item],code_fingerprint,hands)
                labels.append(INSUFF_L if stale else PASS_L)
                reasons+=stale
    if declaration_failures:
        labels.append(FAIL_L)
        reasons+=list(declaration_failures)
    if declaration_missing:
        labels.append(INSUFF_L)
        reasons+=list(declaration_missing)
    c = Conclusion(layer=1, claim=f"该数据版本兼容指定训练流程（LeRobot {cfg.get('interfaces.lerobot_commit')}，"
                                  f"训练配置 {cfg.get('interfaces.training_config')}）",
                   label=combine(labels), reasons=reasons,
                   limits=["不说明数据的物理语义正确", "不说明数据对学习有用"],
                   details={"merged_version": merged_version, "rule_versions": rule_versions},
                   acceptance_version=cfg.version)
    return gated(c, cfg.gate(1))


# ---------------------------------------------------------------- 第 2 层：数据与物理语义
def layer2(cfg: AcceptanceConfig, registry: dict, expected: dict, device_version: str, source: str,
           requirements: dict) -> Conclusion:
    fmt = lambda lvl: [s.format(device_version=device_version, source=source) for s in requirements.get(lvl, [])]
    exempt = cfg.get("scope.na_exemptions") or []
    sem = {i: item_status(registry, expected, i, exempt) for i in fmt("semantics")}
    acc = {i: item_status(registry, expected, i, exempt) for i in fmt("accuracy")}
    covered = [i for i, (lab, _) in {**sem, **acc}.items() if lab == PASS_L]
    level = evidence_level(covered, device_version, source, requirements)
    reasons = [f"{i}：{lab}（{why}）" for i, (lab, why) in sem.items() if lab != PASS_L]
    limits = []
    if level != "accuracy":
        limits.append("精度未测量，报告里不能写精度数值：" + "、".join(i for i, (lab, _) in acc.items() if lab != PASS_L))
    c = Conclusion(layer=2, claim=f"{source} 数据（设备版本 {device_version}）的物理语义已核实",
                   label=combine([lab for lab, _ in sem.values()]), reasons=reasons, limits=limits,
                   details={"evidence_level": level, "semantics": {k: v[0] for k, v in sem.items()},
                            "accuracy": {k: v[0] for k, v in acc.items()}},
                   acceptance_version=cfg.version)
    return gated(c, cfg.gate(2))


# ---------------------------------------------------------------- 第 3 层：离线学习
def layer3(cfg: AcceptanceConfig, session_errors: dict, model: str = "model",
           curve: dict | None = None, n_boot: int | None = None) -> Conclusion:
    """Compare each preregistered baseline on identical session × seed matrices.

    All comparisons must pass (an intersection-union claim); do not select a
    baseline or metric on test data. Deterministic baselines may have one column.
    """
    l3 = cfg.get("layer3")
    prim, dec = l3["primary"], l3["decision"]
    claim = (f"按冻结视图，模型在留出会话的 {prim['metric']}"
             f"（{prim['horizon_s']} s，{prim['subset']}）优于所有预注册基线")
    reasons, details = [], {"primary": prim, "comparisons": {}}
    limits = ["仅证明留出 UMI 数据上的预测能力，不说明真机闭环收益",
              "会话与种子为重采样单位；少量独立会话的区间精度有限"]
    baselines = l3.get("baselines") or []
    required = {"hold", "constant_velocity", "state_only"}
    if set(baselines) != required:
        reasons.append("必须包含 hold、constant_velocity、state_only 三种预注册基线")
    reasons += check_history(cfg.get("interfaces.history_frames"), baselines)
    for name in [model, *baselines]:
        if name not in session_errors:
            reasons.append(f"缺少 {name} 的结果")
    matrices = {}
    if not reasons:
        try:
            for name in [model, *baselines]:
                a = np.asarray(session_errors[name], float)
                if a.ndim == 1:
                    a = a[:, None]
                if a.ndim != 2 or not np.isfinite(a).all() or np.any(a < 0):
                    raise ValueError(f"{name} 误差必须为有限非负二维矩阵；非法预测不能删去")
                matrices[name] = a
            m = matrices[model]
            k = len(l3["seeds"])
            minimum = max(2, l3.get("minimum_sessions", 3))
            if m.shape[0] < minimum or m.shape[1] != k:
                raise ValueError(f"模型须有至少 {minimum} 个独立会话和冻结的 {k} 个训练种子，实际 {m.shape}")
            for name in baselines:
                b = matrices[name]
                allowed = (1, k) if name in ("hold", "constant_velocity") else (k,)
                if b.shape[0] != m.shape[0] or b.shape[1] not in allowed:
                    raise ValueError(f"{name} 的会话/种子矩阵与模型或冻结计划不匹配：{b.shape}")
        except (TypeError, ValueError, KeyError) as e:
            reasons.append(str(e))
    if dec.get("delta_L") is None:
        reasons.append("δ_L 未冻结")
    label = INSUFF_L
    if not reasons:
        boot = l3["bootstrap"]
        labels = []
        for name in baselines:
            point, lo, hi = two_level_bootstrap(matrices[name] - m,
                n_boot=n_boot or boot["n"], alpha=boot["alpha"])
            lab = decide(point, lo, hi, dec["delta_L"], dec["rule"])
            labels.append(lab)
            details["comparisons"][name] = {"point": point, "ci_low": lo, "ci_high": hi,
                "confidence": 1 - boot["alpha"], "label": lab, "rule": dec["rule"]}
        label = combine(labels)
        details.update(sessions=int(m.shape[0]), seeds=int(m.shape[1]), seed_ids=l3["seeds"],
                       model_mean=float(m.mean()), baseline_means={b:float(matrices[b].mean()) for b in baselines})
    if curve:
        xs = sorted(curve, key=float)
        details["data_fraction_curve"] = {str(x): curve[x] for x in xs}
        if all(isinstance(curve[x], (float, int)) for x in xs):
            if any(curve[b] > curve[a] for a,b in zip(xs,xs[1:])):
                limits.append("数据量曲线误差不单调下降，扩量收益不确定")
        limits.append("数据量曲线为辅助结果，不用于从测试集选择模型")
    return gated(Conclusion(3,claim,label,reasons,limits,details,cfg.version), cfg.gate(3))


def training_controls_problems(records: list | None, trials: list, cfg: AcceptanceConfig) -> list[str]:
    """Validate observed training metadata for A/B/C, not boolean promises."""
    if not records:
        return ["缺少 A/B/C 实际训练记录，不能验证初始化、机器人数据和算力对照"]
    problems, by_key = [], {}
    for r in records:
        key=(r.get("group"),r.get("seed"))
        if key in by_key:
            problems.append(f"训练记录重复：{key}")
        by_key[key]=r
    expected={(g,s) for g in ("A","B","C") for s in cfg.get("layer4.seeds")}
    if set(by_key)!=expected:
        return problems+["训练记录的组别/种子与冻结计划不一致"]
    fields=("checkpoint_fp","initialization_fp","robot_dataset_fp","interface_fp","compute_measure","checkpoint_rule")
    for key,r in by_key.items():
        if any(not isinstance(r.get(f),str) or not r[f].strip() for f in fields):
            problems.append(f"{key} 训练记录缺少完整指纹/测量口径")
        for f in ("compute_units","finetune_steps"):
            v=r.get(f)
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or v<=0:
                problems.append(f"{key} 的 {f} 必须为正的实测数值")
        if r.get("checkpoint_rule")!=cfg.get("layer4.checkpoint_rule"):
            problems.append(f"{key} 检查点选择规则与冻结配置不符")
        trial_fps={t.checkpoint_fp for t in trials if not t.pilot and (t.group,t.seed)==key}
        if trial_fps!={r.get("checkpoint_fp")}:
            problems.append(f"{key} 训练检查点与正式试次不一致")
    if problems:
        return problems
    tolerance=cfg.get("layer4.compute_relative_tolerance")
    tolerance=0.01 if tolerance is None else float(tolerance)
    for seed in cfg.get("layer4.seeds"):
        a,b,c=(by_key[(g,seed)] for g in ("A","B","C"))
        for field in ("initialization_fp","robot_dataset_fp","interface_fp","compute_measure"):
            if len({r[field] for r in (a,b,c)})!=1:
                problems.append(f"种子 {seed} 三组 {field} 不一致")
        if a["finetune_steps"]!=b["finetune_steps"]:
            problems.append(f"种子 {seed} A/B 的真实机器人微调步数不一致")
        if abs(b["compute_units"]-c["compute_units"])/b["compute_units"]>tolerance:
            problems.append(f"种子 {seed} B/C 实测算力不在冻结容差 {tolerance} 内")
    return problems


# ---------------------------------------------------------------- 第 4 层：真机价值
def layer4(cfg: AcceptanceConfig, trials: list, n_boot: int | None = None,
           training_runs: list | None = None) -> Conclusion:
    """Paired binary effects use conservative exact intervals, not degenerate bootstrap.

    For each fixed trained seed, obtain a simultaneous interval (Bonferroni
    across seeds); average bounds for the mean across these assessed seeds.
    This does not establish generalization to an unseen seed population.
    """
    dec=cfg.get("layer4.decision")
    claim="在测过的任务、场景及训练种子上，加入 UMI 数据提高真机成功率，并优于算力匹配对照"
    limits=[f"结论只覆盖：{cfg.get('claims.scope')}",
            "区间针对本次训练种子的平均增益，不外推到未测训练种子或机器人",
            "n_conditions 是每个训练种子的独立配对条件数；pilot 不进入正式分母"]
    seeds=cfg.get("layer4.seeds") or []
    reasons,warnings=validate_trials(trials, acceptance_version=cfg.version,
        pilot_versions=cfg.get("layer4.pilot.acceptance_versions") or [], seeds=seeds,
        n_conditions=cfg.get("layer4.sample_size.n_conditions"),pilot_n=cfg.get("layer4.pilot.trials_per_group"))
    limits+=warnings
    reasons+=training_controls_problems(training_runs,trials,cfg)
    if any(dec.get(k) is None for k in ("delta_R","m","S_min")):
        reasons.append("δ_R、m、S_min 未冻结")
    rate_a=pilot_rate(trials,"A")
    s_min=dec.get("S_min")
    if rate_a is None:
        reasons.append("没有 A 组 pilot 结果")
    elif s_min is not None and not s_min<=rate_a<=1-s_min:
        reasons.append(f"A 组 pilot 成功率 {rate_a:.2f} 不在 [{s_min}, {1-s_min}] 里")
    details={"pilot_rate_A":rate_a,"interval_method":"paired multinomial Bonferroni Clopper-Pearson",
             "seed_ids":seeds,"training_runs":training_runs or []}
    if reasons:
        return gated(Conclusion(4,claim,INSUFF_L,reasons,limits,details,cfg.version),cfg.gate(4))
    labels={}
    alpha=cfg.get("layer4.sample_size.alpha")
    for other in ("A","C"):
        per_seed=[]
        for seed in seeds:
            xb,xo=paired(trials,"B",other,seed=seed)
            point,lo,hi=paired_binary_interval(xb,xo,alpha=alpha/len(seeds))
            n10=sum(b>o for b,o in zip(xb,xo)); n01=sum(b<o for b,o in zip(xb,xo))
            per_seed.append({"seed":seed,"point":point,"ci_low":lo,"ci_high":hi,"n":len(xb),
                             "n10":n10,"n01":n01,"mcnemar_p":mcnemar_exact(n10,n01)})
        point,lo,hi=(float(np.mean([r[k] for r in per_seed])) for k in ("point","ci_low","ci_high"))
        labels[other]=decide(point,lo,hi,dec["delta_R"],dec["rule"])
        details[f"B_vs_{other}"]={"point":point,"ci_low":lo,"ci_high":hi,"n":sum(r["n"] for r in per_seed),
            "per_seed":per_seed,"confidence":1-alpha,"label":labels[other],"rule":dec["rule"]}
    if labels["A"]!=PASS_L:
        details["non_inferior_to_A"]=bool(details["B_vs_A"]["ci_low"]>-dec["m"])
        limits.append("B 相对 A 的最小增益未获支持；非劣结论单独列示")
    if labels["C"]!=PASS_L:
        limits.append("尚不能排除表观增益来自额外训练算力")
    return gated(Conclusion(4,claim,combine(list(labels.values())),[],limits,details,cfg.version),cfg.gate(4))
