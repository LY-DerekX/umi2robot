"""Auditable robot trials with separate pilot and formal experiment versions."""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

GROUPS = ("A", "B", "C")

@dataclass
class Trial:
    trial_id: str
    group: str
    condition_id: str
    order: int
    pilot: bool
    success: bool | None
    failure_mode: str = ""
    operator_blind: bool = False
    checkpoint_fp: str = ""
    acceptance_version: str = ""
    seed: int = 0


def validate_trials(trials, groups=GROUPS, acceptance_version=None, pilot_versions=(), seeds=None,
                    n_conditions=None, pilot_n=None):
    p, w = [], []
    if not trials:
        return ["没有试次"], []
    if len({t.trial_id for t in trials}) != len(trials):
        p.append("trial_id 重复")
    if len({t.order for t in trials}) != len(trials):
        p.append("执行顺序有重复")
    for t in trials:
        if not t.trial_id or not t.condition_id or t.group not in groups:
            p.append(f"{t.trial_id}：组别或试次标识无效")
        if type(t.pilot) is not bool or type(t.operator_blind) is not bool or (t.success is not None and type(t.success) is not bool):
            p.append(f"{t.trial_id}：结果和标志必须是布尔值")
        if isinstance(t.seed, bool) or not isinstance(t.seed, int):
            p.append(f"{t.trial_id}：种子必须是整数")
        if t.success is None and not t.failure_mode:
            p.append(f"{t.trial_id}：中止的试次要写失败类型")
        if not t.acceptance_version:
            p.append(f"{t.trial_id}：没有验收版本")
        if acceptance_version is not None:
            allowed = {acceptance_version, *pilot_versions} if t.pilot else {acceptance_version}
            if t.acceptance_version not in allowed:
                p.append(f"{t.trial_id}：{'pilot 版本未关联' if t.pilot else '正式试次不是当前验收版本'}")
    formal = [t for t in trials if not t.pilot]
    if not formal:
        return p + ["没有正式试次"], w
    if acceptance_version is None and len({t.acceptance_version for t in formal}) != 1:
        p.append("正式试次混用了多个验收配置版本")
    actual_seeds = {t.seed for t in formal}
    if seeds is not None and actual_seeds != set(seeds):
        p.append(f"正式训练种子 {sorted(actual_seeds)} 与冻结计划 {list(seeds)} 不一致")
    by_condition = defaultdict(list)
    for t in formal:
        by_condition[(t.seed, t.condition_id)].append(t)
    for (seed, condition), ts in by_condition.items():
        counts = Counter(t.group for t in ts)
        if len(ts) != len(groups) or any(counts[g] != 1 for g in groups):
            p.append(f"初始条件 {seed}/{condition} 没有做到三组各一次")
    for seed in actual_seeds:
        for g in groups:
            fps = {t.checkpoint_fp for t in formal if t.seed == seed and t.group == g}
            if len(fps) != 1 or "" in fps:
                p.append(f"{g}/{seed} 组正式试次必须来自同一个检查点")
        conditions = [c for s, c in by_condition if s == seed]
        if n_conditions is not None and len(conditions) < n_conditions:
            p.append(f"种子 {seed} 正式条件只有 {len(conditions)}，少于冻结计划 {n_conditions}")
        seqs = {tuple(t.group for t in sorted(ts, key=lambda x: x.order)) for (s,c),ts in by_condition.items() if s==seed}
        if len(conditions)>1 and len(seqs)==1:
            p.append(f"种子 {seed} 三组顺序完全相同，没有随机化")
    if pilot_n is not None:
        for g in groups:
            count = sum(t.pilot and t.group == g for t in trials)
            if count < pilot_n:
                p.append(f"{g} 组 pilot 只有 {count}，少于计划 {pilot_n}")
    unblind = sum(not t.operator_blind for t in formal)
    if unblind:
        w.append(f"{unblind} 个正式试次的操作员知道组别")
    return p,w


def outcomes(trials, seed=None):
    out = defaultdict(dict)
    for t in trials:
        if not t.pilot and (seed is None or t.seed == seed):
            key = t.condition_id if seed is not None else f"{t.seed}:{t.condition_id}"
            if t.group in out[key]:
                raise ValueError("配对试次重复")
            out[key][t.group] = int(t.success is True)
    return dict(sorted(out.items()))


def paired(trials,g1,g2,seed=None):
    out=outcomes(trials,seed)
    if any(g1 not in x or g2 not in x for x in out.values()):
        raise ValueError("存在不完整配对，不能缩小分母")
    return [x[g1] for x in out.values()],[x[g2] for x in out.values()]


def pilot_rate(trials,group):
    ts=[t for t in trials if t.pilot and t.group==group]
    return sum(t.success is True for t in ts)/len(ts) if ts else None


def write_trials(trials,path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if not trials:
        raise ValueError("不能写空试次表")
    pq.write_table(pa.Table.from_pylist([asdict(t) for t in trials]),path)


def read_trials(path):
    import pyarrow.parquet as pq
    return [Trial(**r) for r in pq.read_table(path).to_pylist()]
