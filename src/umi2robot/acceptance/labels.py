"""验收标签与放行结论的对应，以及每层结论的数据结构（v0.3）。

两套标签同时保留，不互相替代：
- 放行结论（pass、warn、fixable、incomplete、fail）决定数据往哪走，逐段、逐文件、逐库给出。
- 验收标签（通过、未通过、证据不足、不适用）决定能对外说什么，逐层给出。

对应关系：pass、warn → 通过（warn 的注意项写进限制），fail → 未通过，incomplete → 证据不足。
fixable 是中间状态，验收前要么修好重判，要么记为剔除并写原因，不能直接拿来下验收结论。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

from ..labels import FAIL_L, INSUFF_L, LABELS, NA_L, PASS_L

VERDICT_TO_LABEL = {"pass": PASS_L, "warn": PASS_L, "fail": FAIL_L, "incomplete": INSUFF_L}


def from_verdict(verdict: str) -> str:
    if verdict == "fixable":
        raise ValueError("fixable 是中间状态，验收前要么修好重判，要么记为剔除并写原因")
    if verdict not in VERDICT_TO_LABEL:
        raise ValueError(f"未知的放行结论 {verdict!r}")
    return VERDICT_TO_LABEL[verdict]


def combine(labels: list[str]) -> str:
    """一层里多个必需项合成一个结论：有未通过就是未通过，否则有证据不足就是证据不足，
    全部不适用是不适用，其余为通过。没有任何一项时算证据不足。"""
    bad = [x for x in labels if x not in LABELS]
    if bad:
        raise ValueError(f"未知标签 {bad}")
    if not labels:
        return INSUFF_L
    if FAIL_L in labels:
        return FAIL_L
    if INSUFF_L in labels:
        return INSUFF_L
    if all(x == NA_L for x in labels):
        return NA_L
    return PASS_L


@dataclass
class Conclusion:
    layer: int
    claim: str                                   # 这一层能证明的事
    label: str
    reasons: list = field(default_factory=list)  # 为什么是这个结论
    limits: list = field(default_factory=list)   # 不能说的、注意项
    details: dict = field(default_factory=dict)
    acceptance_version: str = ""

    def __post_init__(self):
        if self.label not in LABELS:
            raise ValueError(f"未知标签 {self.label!r}")

    def to_dict(self) -> dict:
        return asdict(self)


def gated(c: Conclusion, gate_reasons: list[str]) -> Conclusion:
    """配置未冻结或参数没填时，结论最多是证据不足。原始结果留在 details 里，只作预试验参考。"""
    if not gate_reasons or c.label == NA_L:
        return c
    details = {**c.details, "预试验结果": c.label}
    return replace(c, label=INSUFF_L, reasons=list(gate_reasons) + list(c.reasons), details=details)
