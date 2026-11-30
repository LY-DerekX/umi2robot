"""Registered statistical decisions; paired uncertainty never treats missing predictions as data."""
from __future__ import annotations
import math
import numpy as np
from ..labels import FAIL_L, INSUFF_L, PASS_L

RULES = ("ci_lower_gt_0_and_point_ge_delta", "ci_lower_ge_delta")


def two_level_bootstrap(diff, n_boot=10000, alpha=0.05, seed=0, batch=1000):
    d = np.asarray(diff, dtype=np.float64)
    if d.ndim == 1:
        d = d[:, None]
    if d.ndim != 2 or d.shape[0] < 2 or d.shape[1] < 1:
        raise ValueError("至少需要 2 个会话及 1 个种子")
    if not np.all(np.isfinite(d)):
        raise ValueError("差值含非有限值；不得通过删除非法预测缩小评估分母")
    if not 0 < alpha < 1 or n_boot < 100 or batch < 1:
        raise ValueError("bootstrap 参数不合法")
    S, K = d.shape
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot)
    for start in range(0, n_boot, batch):
        b = min(batch, n_boot - start)
        si = rng.integers(0, S, size=(b, S))
        ki = rng.integers(0, K, size=(b, K))
        samples[start:start+b] = d[si[:, :, None], ki[:, None, :]].mean((1, 2))
    lo, hi = np.quantile(samples, [alpha/2, 1-alpha/2])
    return float(d.mean()), float(lo), float(hi)


def decide(point, lo, hi, delta, rule="ci_lower_ge_delta"):
    if rule not in RULES:
        raise ValueError(f"未知判定规则 {rule!r}")
    if delta is None or not np.isfinite([point, lo, hi, delta]).all() or lo > hi or not lo <= point <= hi or delta < 0:
        raise ValueError("区间、点估计或冻结门槛不合法")
    ok = lo > 0 and point >= delta if rule == RULES[0] else lo >= delta
    if ok:
        return PASS_L
    return FAIL_L if hi < delta else INSUFF_L


def paired_binary_interval(x1, x0, alpha=0.05):
    """Conservative exact paired risk-difference CI.

    Each discordance probability receives a Clopper–Pearson interval at
    confidence 1-alpha/2. Bonferroni bounds their difference at >=1-alpha.
    This remains non-degenerate with two all-success discordant pairs.
    """
    from scipy.stats import beta
    a, b = np.asarray(x1), np.asarray(x0)
    if a.ndim != 1 or a.shape != b.shape or len(a) < 2 or not 0 < alpha < 1:
        raise ValueError("配对二元区间需要至少 2 个完整条件")
    if not np.isin(a, [0, 1]).all() or not np.isin(b, [0, 1]).all():
        raise ValueError("试次结果必须是 0 或 1")
    n = len(a)
    n10, n01 = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
    tail = alpha / 4
    def cp(k):
        return (0.0 if k == 0 else float(beta.ppf(tail, k, n-k+1)),
                1.0 if k == n else float(beta.ppf(1-tail, k+1, n-k)))
    l10, h10 = cp(n10)
    l01, h01 = cp(n01)
    return float((n10-n01)/n), l10-h01, h10-l01


def mcnemar_exact(n10, n01):
    from scipy.stats import binomtest
    if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 0 for x in (n10,n01)):
        raise ValueError("不一致对数必须是非负整数")
    return 1.0 if n10+n01 == 0 else float(binomtest(int(n10), int(n10+n01), .5).pvalue)


def sample_size_mcnemar(p_disc, delta, alpha=.05, power=.8):
    """Pilot planning approximation for nonzero improvement, not strict-margin power."""
    from scipy.stats import norm
    if not 0 < abs(delta) <= p_disc <= 1 or delta**2 >= p_disc or not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("要求 0 < |delta| <= p_disc <= 1，且 delta² < p_disc")
    za, zb = norm.ppf(1-alpha/2), norm.ppf(power)
    return int(math.ceil((za*math.sqrt(p_disc)+zb*math.sqrt(p_disc-delta**2))**2/delta**2))
