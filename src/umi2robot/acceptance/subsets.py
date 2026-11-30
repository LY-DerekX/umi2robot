"""训练用子库的选取与统计量（v0.3）。写 LeRobot 子库本身在 convert/merge.py（M3）。

- split_episodes：先用 training_episodes 做放行核对，再按切分清单把合并库 episode 分到各切分。
- train_only_stats：归一化统计量只用训练集算。验证、测试集用模型里保存的归一化参数，不用它们自己的统计。
  §6.5 允许的“写明用的是全集统计”在第 3、4 层不再允许。
- nested_fractions：数据量曲线用的训练子集，按会话嵌套，小比例的子集一定包含在大比例里。
"""
from __future__ import annotations

import hashlib

import numpy as np

from ..pipeline.release import training_episodes
from .split import check_split

SUBSET_SPLITS = ("train", "val", "test", "test_scene")


def split_episodes(split_rows: list, release_rows: list, merged_version: str, purpose: str,
                   rule_versions: dict, acceptance_version=None, policy_fp=None) -> dict[str, list[int]]:
    problems = check_split(split_rows, release_rows, 0, acceptance_version=acceptance_version, policy_fp=policy_fp)
    if problems:
        raise ValueError("切分失效：" + "，".join(problems[:5]))
    training_episodes(release_rows, merged_version, purpose, rule_versions)      # 放行条件不满足会直接报错
    by_id = {r.segment_id: r for r in release_rows}
    unknown = [x.segment_id for x in split_rows if x.segment_id not in by_id or not by_id[x.segment_id].included]
    if unknown:
        raise ValueError(f"切分清单里有 {len(unknown)} 个片段不在本次纳入训练的发布清单里，例如 {unknown[:3]}")
    if len({x.acceptance_version for x in split_rows}) != 1:
        raise ValueError("切分清单必须来自同一个验收配置版本")
    out = {s: sorted(by_id[x.segment_id].merged_episode for x in split_rows if x.split == s) for s in SUBSET_SPLITS}
    seen: dict[int, str] = {}
    for s, eps in out.items():
        for e in eps:
            if e in seen:
                raise ValueError(f"episode {e} 同时在 {seen[e]} 和 {s} 里")
            seen[e] = s
    return out


def train_only_stats(arrays: dict, train_eps: list[int], quantiles=(0.01, 0.99)) -> dict:
    """arrays：episode → (帧数, 维数) 数组。只用训练集 episode 计算。"""
    if not train_eps:
        raise ValueError("训练集为空")
    missing = [e for e in train_eps if e not in arrays]
    if missing:
        raise ValueError(f"缺少训练集 episode 的数据：{missing[:5]}")
    if len(set(train_eps)) != len(train_eps):
        raise ValueError("训练 episode 重复，不能改变统计权重")
    chunks=[np.asarray(arrays[e],dtype=np.float64) for e in train_eps]
    if any(a.ndim!=2 or len(a)==0 for a in chunks) or len({a.shape[1] for a in chunks})!=1:
        raise ValueError("训练数据必须是非空且维数一致的二维数组")
    if len(quantiles)!=2 or not 0<=quantiles[0]<quantiles[1]<=1:
        raise ValueError("分位数区间无效")
    X = np.concatenate(chunks)
    if not np.all(np.isfinite(X)):
        raise ValueError("训练集数据里有非有限值")
    lo, hi = np.quantile(X, quantiles, axis=0)
    return {"mean": X.mean(0).tolist(), "std": X.std(0).tolist(), "min": X.min(0).tolist(), "max": X.max(0).tolist(),
            "q_low": lo.tolist(), "q_high": hi.tolist(), "quantiles": list(quantiles), "count": int(len(X)),
            "episodes": sorted(int(e) for e in train_eps)}


def nested_fractions(split_rows: list, fractions: list[float], seed) -> dict[float, set[str]]:
    train = [x for x in split_rows if x.split == "train"]
    sessions = sorted({x.session_key for x in train}, key=lambda s: hashlib.sha1(f"{seed}|{s}".encode()).hexdigest())
    if not sessions:
        raise ValueError("训练集为空")
    out = {}
    for f in sorted(fractions):
        if not 0 < f <= 1:
            raise ValueError("比例必须在 (0, 1] 之间")
        keep = set(sessions[:max(1, int(round(f * len(sessions))))])
        out[f] = {x.segment_id for x in train if x.session_key in keep}
    return out
