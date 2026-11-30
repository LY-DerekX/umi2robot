"""冻结验收配置（v0.3）。

验收版本 = 文件里的 version 加文件内容摘要，和放行规则版本是同一做法。报告、切分清单、真机试验记录都带这个版本。

冻结 = frozen: true，并且 frozen.lock 里登记了同一个 version 和同一个摘要：
- 标了冻结却没登记，或登记的摘要对不上（冻结后被改过），读取时直接报错。
- 已冻结过的 version 不能再以未冻结的状态出现，改动要换新 version。
- 一份冻结的配置可以有些层的参数还空着（如 pilot 之前的 δ_R），这些层在这个版本下不能下结论，
  pilot 之后换新版本冻结。
- frozen: false 时任何一层的结论最多是“证据不足”，结果只作预试验。
"""
from __future__ import annotations

import hashlib
import os
import json
import math
from pathlib import Path
from dataclasses import dataclass

LAYER_PARAMS = {                      # 每层下结论前必须填好的字段
    1: ("scope.purpose", "interfaces.lerobot_commit", "interfaces.training_config"),
    2: ("scope.sources",),
    3: ("interfaces.training_config", "interfaces.action_processor", "interfaces.state_input",
        "interfaces.history_frames", "layer3.primary.metric", "layer3.primary.horizon_s", "layer3.decision.delta_L"),
    4: ("interfaces.training_config", "interfaces.robot", "layer4.pilot.trials_per_group",
        "layer4.sample_size.n_conditions", "layer4.decision.delta_R", "layer4.decision.m", "layer4.decision.S_min"),
}
SECTIONS = ("version", "frozen", "scope", "processing", "interfaces", "split", "layer3", "layer4", "sensitivity", "claims")
DECISION_RULES = ("ci_lower_gt_0_and_point_ge_delta", "ci_lower_ge_delta")
BASELINES = ("hold", "constant_velocity", "state_only")
METRICS = ("pos_err_m", "rot_err_rad", "width_err_m")
SPLIT_KEYS = ("train", "val", "test")


def _get(d: dict, dotted: str):
    cur = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate(raw: dict) -> list[str]:
    p = [f"缺少 {k}" for k in SECTIONS if k not in (raw or {})]
    if p:
        return p
    if not isinstance(raw["frozen"], bool):
        p.append("frozen 必须是 true 或 false")
    fr = (raw["split"] or {}).get("fractions") or {}
    if set(fr) - set(SPLIT_KEYS) or not _num(fr.get("train")) or fr["train"] <= 0:
        p.append("fractions 只能有 train、val、test，且 train 大于 0")
    elif any(not _num(v) or v < 0 for v in fr.values()) or abs(sum(fr.values()) - 1) > 1e-9:
        p.append("fractions 必须非负且加起来等于 1")
    l3, l4 = raw["layer3"] or {}, raw["layer4"] or {}
    hz = l3.get("horizons_s") or []
    if not hz or any(not _num(h) or h <= 0 for h in hz):
        p.append("horizons_s 必须是正数列表")
    metrics, prim = l3.get("metrics") or [], l3.get("primary") or {}
    if set(metrics) - set(METRICS):
        p.append(f"metrics 只能取 {METRICS}")
    if set(l3.get("baselines") or []) - set(BASELINES):
        p.append(f"baselines 只能取 {BASELINES}")
    if prim.get("metric") not in metrics:
        p.append("主指标必须在 metrics 里")
    if prim.get("horizon_s") not in hz:
        p.append("主指标的时域必须在 horizons_s 里")
    if prim.get("subset") not in ("all", *(l3.get("subsets") or {})):
        p.append("主指标的子集没有定义")
    for name, layer in (("layer3", l3), ("layer4", l4)):
        if (layer.get("decision") or {}).get("rule") not in DECISION_RULES:
            p.append(f"{name} 的判定规则必须是 {DECISION_RULES} 之一")
    d3 = (l3.get("decision") or {}).get("delta_L")
    if d3 is not None and (not _num(d3) or d3 < 0):
        p.append("δ_L 必须是非负数")
    if set(l4.get("groups") or {}) != {"A", "B", "C"}:
        p.append("第 4 层必须是 A、B、C 三组")
    if (l4.get("pilot") or {}).get("reuse_in_formal") is not False:
        p.append("pilot 试次不能进正式分析，reuse_in_formal 必须为 false")
    if l4.get("checkpoint_rule") in (None, "", "best_real_success"):
        p.append("检查点选择规则必须事先定好，不能按真机成功率挑")
    if l4.get("abort_counts_as") != "failure":
        p.append("中止的试次必须记为失败")
    dec4 = l4.get("decision") or {}
    for k in ("delta_R", "m"):
        if dec4.get(k) is not None and (not _num(dec4[k]) or dec4[k] < 0):
            p.append(f"{k} 必须是非负数")
    s_min = dec4.get("S_min")
    if s_min is not None and (not _num(s_min) or not 0 <= s_min < 0.5):
        p.append("S_min 必须在 [0, 0.5) 之间")
    hf = (raw["interfaces"] or {}).get("history_frames")
    if hf is not None and (not isinstance(hf, int) or isinstance(hf, bool) or hf < 1):
        p.append("history_frames 必须是正整数")
    fac = (raw["sensitivity"] or {}).get("factors") or []
    if not fac or any(not _num(f) or f <= 0 or f == 1 for f in fac):
        p.append("敏感性系数必须为正且不等于 1")
    for layer in (l3, l4):
        seeds = layer.get("seeds", [0])
        if not isinstance(seeds, list) or not seeds or any(isinstance(x, bool) or not isinstance(x, int) for x in seeds) or len(set(seeds)) != len(seeds):
            p.append("训练种子必须是非空、无重复的整数列表")
    for key in ("pilot.trials_per_group", "sample_size.n_conditions"):
        value = _get(l4, key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 2):
            p.append(f"layer4.{key} 必须是至少 2 的整数")
    if set(l3.get("baselines") or []) != set(BASELINES):
        p.append("必须预注册 hold、constant_velocity、state_only 全部基线")
    for name, alpha in (("layer3.bootstrap.alpha", _get(l3,"bootstrap.alpha")), ("layer4.sample_size.alpha", _get(l4,"sample_size.alpha"))):
        if not _num(alpha) or not 0 < alpha < 1:
            p.append(f"{name} 必须在 (0,1) 内")
    minimum=l3.get("minimum_sessions",3)
    if isinstance(minimum,bool) or not isinstance(minimum,int) or minimum<2:
        p.append("minimum_sessions 至少为 2")
    nboot=_get(l3,"bootstrap.n")
    if isinstance(nboot,bool) or not isinstance(nboot,int) or nboot<100:
        p.append("bootstrap.n 至少为 100")
    tolerance=l4.get("compute_relative_tolerance",0.01)
    if not _num(tolerance) or not 0<=tolerance<1:
        p.append("compute_relative_tolerance 必须在 [0,1) 内")
    return p


@dataclass(frozen=True)
class AcceptanceConfig:
    raw: dict
    version: str                      # 如 "acc-0.1+1a2b3c4d"
    path: str
    referenced_files: dict | None = None

    @property
    def frozen(self) -> bool:
        return bool(self.raw["frozen"])

    def get(self, dotted: str):
        return _get(self.raw, dotted)

    def missing(self, layer: int) -> list[str]:
        return [k for k in LAYER_PARAMS[layer] if self.get(k) in (None, "", [])]

    def gate(self, layer: int) -> list[str]:
        """这一层在本版本下能不能下结论。返回不能下结论的原因，空列表表示可以。"""
        reasons = []
        if not self.frozen:
            reasons.append("验收配置未冻结，结果只作预试验")
        m = self.missing(layer)
        if m:
            reasons.append("冻结配置里还没填：" + "、".join(m))
        return reasons


def default_path() -> str:
    from ..configuration import config_path
    return str(config_path("acceptance/acc-0.1.yaml"))


def _root(path: Path) -> Path:
    for parent in path.parents:
        if (parent / "pyproject.toml").exists() or (parent / "configs").is_dir():
            return parent
    return path.parent


def _reference_path(value: str, current: Path, root: Path) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    for base in (current.parent, root):
        p = (base / candidate).resolve()
        if p.is_file():
            return p
    # Installed distributions expose configs through configuration.config_path.
    if value.startswith("configs/"):
        try:
            from ..configuration import config_path
            p = Path(config_path(value[8:])).resolve()
            if p.is_file():
                return p
        except (ImportError, FileNotFoundError):
            pass
    if value.startswith("evidence/"):
        from ..configuration import resolve_path
        p = resolve_path(value, current.parent).resolve()
        if p.is_file():
            return p
    return (current.parent / candidate).resolve()


def configuration_fingerprint(path: str, strict=True) -> tuple[str, dict]:
    """Hash the config and recursively referenced configuration/URDF files.

    Cycles are recorded once. Missing referenced files block freezing; no
    timestamp-only fingerprints and no remote download is performed.
    """
    import yaml
    origin = Path(path).resolve()
    root = _root(origin)
    files, visited = {}, set()
    suffixes = {".yaml", ".yml", ".json", ".urdf", ".toml"}
    def walk_file(p):
        p = p.resolve()
        if p in visited:
            return
        visited.add(p)
        if not p.is_file():
            if strict:
                raise ValueError(f"冻结引用文件不存在：{p}")
            files[str(p)] = "MISSING"
            return
        blob = p.read_bytes()
        try:
            key = str(p.relative_to(root))
        except ValueError:
            key = str(p)
        files[key] = hashlib.sha256(blob).hexdigest()
        if p.suffix.lower() not in {".yaml", ".yml", ".json"}:
            return
        raw = yaml.safe_load(blob) if p.suffix.lower() != ".json" else json.loads(blob)
        def visit(v):
            if isinstance(v, dict):
                for x in v.values():
                    visit(x)
            elif isinstance(v, list):
                for x in v:
                    visit(x)
            elif isinstance(v, str) and not "://" in v and Path(v).suffix.lower() in suffixes:
                walk_file(_reference_path(v, p, root))
        visit(raw)
    walk_file(origin)
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return digest, files


def _lock_path(path: str, lock_path: str | None) -> str:
    return lock_path or os.path.join(os.path.dirname(os.path.abspath(path)), "frozen.lock")


def read_lock(lock_path: str) -> dict:
    import yaml

    if not os.path.exists(lock_path):
        return {}
    with open(lock_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _read(path: str) -> tuple[dict, str]:
    import yaml

    with open(path, "rb") as f:
        blob = f.read()
    raw = yaml.safe_load(blob)
    errs = validate(raw)
    if errs:
        raise ValueError("验收配置不合格：" + "，".join(errs))
    digest, _ = configuration_fingerprint(path, strict=raw["frozen"])
    return raw, digest


def load_acceptance(path: str | None = None, lock_path: str | None = None) -> AcceptanceConfig:
    path = path or default_path()
    raw, digest = _read(path)
    lock = read_lock(_lock_path(path, lock_path))
    name = str(raw["version"])
    if raw["frozen"] and lock.get(name) != digest:
        raise ValueError(f"{name} 标为冻结，但 frozen.lock 里没有登记，或登记的摘要对不上（冻结后被改过）。改动请换新 version")
    if not raw["frozen"] and name in lock:
        raise ValueError(f"{name} 已经冻结过，不能再以未冻结的状态使用。改动请换新 version")
    _, refs = configuration_fingerprint(path, strict=raw["frozen"])
    return AcceptanceConfig(raw=raw, version=f"{name}+{digest}", path=path, referenced_files=refs)


def freeze(path: str, lock_path: str | None = None) -> str:
    """登记冻结：要求文件里已经写了 frozen: true。同一 version 不能用另一份内容再冻结一次。"""
    import yaml

    raw, digest = _read(path)
    if raw["frozen"] is not True:
        raise ValueError("先把配置里的 frozen 改为 true 再冻结")
    lp = _lock_path(path, lock_path)
    lock = read_lock(lp)
    name = str(raw["version"])
    if name in lock and lock[name] != digest:
        raise ValueError(f"{name} 已经用另一份内容冻结过，改动请换新 version")
    lock[name] = digest
    with open(lp, "w", encoding="utf-8") as f:
        f.write("# 已冻结的验收配置：version: 包含递归引用文件的完整 SHA256。由 `umi2robot freeze` 写入，不要手改。\n")
        yaml.safe_dump(lock, f, allow_unicode=True, sort_keys=True)
    return f"{name}+{digest}"
