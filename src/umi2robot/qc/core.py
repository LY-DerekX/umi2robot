"""质检的公共部分：检查结果、放行策略、结论。

检查接口沿用开源 EgoQC（github.com/KowalskiWang/EgoQC，MIT）的做法：每项检查一个函数 run(rec, ctx) -> CheckResult。

v0.2 按外部评审修订放行逻辑：
- 放行必须依据一份“本数据源、本训练用途、本放行点”要求的检查清单（StagePolicy），不能由“没查出问题”推出“可以用”。
- 必需检查缺失、证据不足、检查出错，以及不在豁免名单里的“不适用”，都判为“证据不足”，不放行。
- “修正后可用”只是报告结论。修正必须实际做完，并对受影响的产物重新检查，以重新检查后的结论为准。
- 诊断项只进报告，不参与放行，用人工确认的样本校准之后才可能升为门槛。
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

PASS, WARN, FAIL, NA, INSUFFICIENT, ERROR, INFO = "pass", "warn", "fail", "na", "insufficient", "error", "info"
STATUSES = (PASS, WARN, FAIL, NA, INSUFFICIENT, ERROR, INFO)
STATUS_LABEL = {PASS: "通过", WARN: "注意", FAIL: "不通过", NA: "不适用", INSUFFICIENT: "证据不足", ERROR: "检查出错", INFO: "信息"}

VERDICTS = ("pass", "warn", "fixable", "incomplete", "fail")          # 由好到坏
VERDICT_LABEL = {"pass": "可直接使用", "warn": "可用，有注意项", "fixable": "修正后可用",
                 "incomplete": "证据不足", "fail": "不建议直接使用"}
DECISION = {"pass": "release", "warn": "release", "fixable": "hold", "incomplete": "hold", "fail": "drop"}

EVIDENCE_LEVELS = ("format", "semantics", "accuracy")               # 格式正确、物理语义已核实、设备精度已测量
EVIDENCE_LABEL = {"format": "格式正确", "semantics": "物理语义已核实", "accuracy": "设备精度已测量"}


@dataclass
class CheckResult:
    id: str                                         # 如 "l1_rotation"
    status: str                                     # STATUSES 之一
    summary: str                                    # 一句话结论
    metrics: list = field(default_factory=list)     # [(名称, 数值, 阈值, 状态), ...]
    advice: list = field(default_factory=list)
    figures: list = field(default_factory=list)
    facts: dict = field(default_factory=dict)       # 给程序读的数值
    correctable: bool = False                       # 不通过但能自动修正（修正后必须重新检查）
    level: str = "format"                           # 这项检查能支撑的证据级别

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"未知状态 {self.status!r}")
        if self.level not in EVIDENCE_LEVELS:
            raise ValueError(f"未知证据级别 {self.level!r}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label"] = STATUS_LABEL[self.status]
        return d


@dataclass(frozen=True)
class StagePolicy:
    """一个放行点（L0、L1 或 L2）对某个数据源和训练用途的要求。"""
    stage: str
    purpose: str
    required: frozenset            # 必须有结论的检查
    critical: frozenset            # required 的子集：不通过且不能修正即拒绝
    na_exempt: frozenset           # required 的子集：本数据源允许“不适用”
    diagnostic: frozenset          # 只进报告，不参与放行
    version: str                   # 规则版本，随结论一起记录

    def __post_init__(self):
        if not self.required:
            raise ValueError(f"{self.stage} 的必需检查清单为空，不能用来放行")
        if not self.critical <= self.required:
            raise ValueError(f"{self.stage} 的 critical 不在 required 里：{sorted(self.critical - self.required)}")
        if not self.na_exempt <= self.required:
            raise ValueError(f"{self.stage} 的 na_exempt 不在 required 里：{sorted(self.na_exempt - self.required)}")
        if self.diagnostic & self.required:
            raise ValueError(f"{self.stage} 的诊断项不能同时是必需项：{sorted(self.diagnostic & self.required)}")


@dataclass
class Verdict:
    verdict: str                   # VERDICTS 之一
    decision: str                  # release / hold / drop
    missing: list                  # 必需但没有结果的检查
    insufficient: list             # 必需但证据不足、出错或不该“不适用”的检查
    blocking: list                 # 关键检查不通过且不能修正
    fixable: list                  # 关键检查不通过但能修正，修正后要重新检查
    warnings: list                 # 必需检查里的注意项，以及非关键检查不通过
    diagnostics: list              # 诊断项和清单外检查的发现，只进报告，不影响结论
    rule_version: str
    stage: str

    @property
    def label(self) -> str:
        return VERDICT_LABEL[self.verdict]


def evaluate(results: list[CheckResult], policy: StagePolicy) -> Verdict:
    """按放行策略给出结论。默认不放行：只有每个必需检查都有明确结论且没有阻断问题时才是 pass 或 warn。"""
    by_id: dict[str, CheckResult] = {}
    for r in results:
        if r.id in by_id:
            raise ValueError(f"检查 {r.id} 出现了两次，结论有歧义")
        by_id[r.id] = r

    missing = sorted(policy.required - by_id.keys())
    insufficient, blocking, fixable, warnings, diagnostics = [], [], [], [], []
    for cid in sorted(policy.required & by_id.keys()):
        r = by_id[cid]
        # 必需检查只接受明确的判定：通过、注意、不通过，或豁免名单内的“不适用”。
        # 其余（信息、证据不足、出错、未豁免的不适用）都没有给出判定，一律算证据不足。
        if r.status == PASS or (r.status == NA and cid in policy.na_exempt):
            continue
        if r.status == FAIL and cid in policy.critical:
            (fixable if r.correctable else blocking).append(cid)
        elif r.status in (FAIL, WARN):
            warnings.append(f"{cid}：{r.summary}")
        else:
            insufficient.append(cid)
    for cid in sorted(by_id.keys() - policy.required):                 # 诊断项和清单外的检查只记录
        r = by_id[cid]
        if r.status in (FAIL, WARN, INSUFFICIENT, ERROR):
            diagnostics.append(f"{cid}（{'诊断' if cid in policy.diagnostic else '清单外'}）：{r.summary}")

    if blocking:
        v = "fail"
    elif missing or insufficient:
        v = "incomplete"
    elif fixable:
        v = "fixable"
    elif warnings:
        v = "warn"
    else:
        v = "pass"
    return Verdict(verdict=v, decision=DECISION[v], missing=missing, insufficient=insufficient, blocking=blocking,
                   fixable=fixable, warnings=warnings, diagnostics=diagnostics, rule_version=policy.version,
                   stage=policy.stage)


def reasons(v: Verdict, n: int = 5) -> list[str]:
    """报告开头列出的主要问题，按严重程度排序。"""
    out = [f"{c}：不通过" for c in v.blocking]
    out += [f"{c}：缺少结果" for c in v.missing] + [f"{c}：证据不足" for c in v.insufficient]
    out += [f"{c}：需修正后重新检查" for c in v.fixable] + v.warnings + v.diagnostics
    return out[:n]


def worst(verdicts: list[str]) -> str:
    """多段或多文件的总结论取最差的一个。空列表视为证据不足。"""
    return max(verdicts, key=VERDICTS.index) if verdicts else "incomplete"


# ---------------------------------------------------------------- 配置
def default_config_path() -> str:
    # Same lookup as every other default config: working tree, source checkout, then the
    # package resources an installed wheel carries.
    from ..configuration import config_path
    return str(config_path("qc/thresholds.yaml"))


def load_thresholds(path: str | None = None) -> dict:
    import yaml

    with open(path or default_config_path(), encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_policy(stage: str, path: str | None = None) -> StagePolicy:
    """从 configs/qc/thresholds.yaml 读某个放行点的策略。规则版本 = 文件里的 version 加文件内容摘要。"""
    path = path or default_config_path()
    with open(path, "rb") as f:
        raw = f.read()
    cfg = load_thresholds(path)
    s = cfg["stages"][stage]
    version = f"{cfg['version']}+{hashlib.sha256(raw).hexdigest()[:8]}"
    return StagePolicy(stage=stage, purpose=cfg["purpose"], required=frozenset(s["required"]),
                       critical=frozenset(s.get("critical", [])), na_exempt=frozenset(s.get("na_exempt", [])),
                       diagnostic=frozenset(s.get("diagnostic", [])), version=version)
