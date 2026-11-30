"""证据登记（v0.3）。第 2 层的依据，放在仓库的 evidence/ 目录，每项一个 YAML 文件，跟代码一起进 git。

每项按九列写：验证事项、适用范围、依据、样本、方法、结果、误差/不确定性、结论、版本。

证据级别只认“结论为通过、版本与当前配置一致”的项。当前配置要求的版本由 expected_versions 从配置算出，
配置一改，旧证据自动不再算数：
- transform_math：几何代码版本 GEOMETRY_VERSION
- tcp_params:<设备版本>：该设备版本 TCP 参数的指纹。参数没填就没有要求的版本，不能升级
- reference_point / clock_relation / image_width_sync:<数据源>：适配层版本
- scale_error / pose_sync_error:<设备版本>：标定记录的版本。没有标定就不能升级到“设备精度已测量”
- opening_range:<数据源>：QC 配置里开口定义（名义范围、容差、依据）的指纹。调用方不给开口定义，就没有要求的版本
- gripper_unit:<数据源>：开口字段、话题、单位换算和来源文件的指纹；只证明字段单位，不证明设备精度
- hand_frames:<数据源>：两只手的位姿在同一个世界系下（双手数据才有）。源配置写明 pose.world_frame 才有要求的版本
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, fields
from pathlib import Path

from ..labels import INSUFF_L, LABELS, PASS_L, NA_L
from .release import evidence_level
from .state import fingerprint

COLUMNS = {                         # 字段 → 九列的列名（item 是登记用的键，不算一列）
    "claim": "验证事项", "scope": "适用范围", "basis": "依据", "samples": "样本", "method": "方法",
    "result": "结果", "uncertainty": "误差/不确定性", "conclusion": "结论", "version": "版本",
}
ITEM_RE = re.compile(r"^[a-z][a-z0-9_]*(:[A-Za-z0-9_.\-]+)?$")


@dataclass
class EvidenceRecord:
    item: str                       # 如 "tcp_params:V3"，冒号后是适用范围
    claim: str
    scope: str
    basis: str
    samples: str
    method: str
    result: str
    uncertainty: str
    conclusion: str                 # 通过 / 未通过 / 证据不足 / 不适用
    version: str

    def problems(self) -> list[str]:
        p = []
        for f in fields(self):
            v = getattr(self, f.name)
            if not isinstance(v, str) or not v.strip():
                p.append(f"{self.item or '?'}：{COLUMNS.get(f.name, f.name)} 必须填写")
        if self.item and not ITEM_RE.match(self.item):
            p.append(f"{self.item}：证据项格式应为 名称 或 名称:适用范围")
        if ":" in (self.item or "") and self.scope != self.item.split(":", 1)[1]:
            p.append(f"{self.item}：适用范围写的是 {self.scope!r}，与证据项不一致")
        if self.conclusion not in LABELS:
            p.append(f"{self.item}：结论必须是 {'、'.join(LABELS)} 之一")
        return p


def load_registry(directory: str) -> dict[str, EvidenceRecord]:
    """读 evidence/ 下所有 *.yaml（以下划线开头的是模板，跳过）。任何一项不合格都报错。"""
    import yaml

    out: dict[str, EvidenceRecord] = {}
    errs = []
    for path in sorted(glob.glob(os.path.join(directory, "*.yaml"))):
        if os.path.basename(path).startswith("_"):
            continue
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        known = {f.name for f in fields(EvidenceRecord)}
        extra = set(raw) - known
        if extra:
            errs.append(f"{os.path.basename(path)}：多出字段 {sorted(extra)}")
        rec = EvidenceRecord(**{k: (str(raw[k]) if raw.get(k) is not None else "") for k in known})
        errs += [f"{os.path.basename(path)}：{e}" for e in rec.problems()]
        if rec.item in out:
            errs.append(f"{os.path.basename(path)}：证据项 {rec.item} 重复登记")
        out[rec.item] = rec
    if errs:
        raise ValueError("证据登记不合格：" + "，".join(errs))
    return out


def referenced_content(source_cfg, base_dir=None) -> dict:
    """Bind calibration/robot/label files recursively; no pipeline import cycle."""
    from ..configuration import resolve_path,sha256_file,read_json,read_yaml
    found={}
    def walk(value,parent):
        if isinstance(value,dict):
            for key,child in value.items():
                if key not in ("root","manifest"):
                    walk(child,parent)
        elif isinstance(value,list):
            for child in value: walk(child,parent)
        elif isinstance(value,str) and "://" not in value and Path(value).suffix.lower() in {".yaml",".yml",".json",".csv",".urdf",".toml"}:
            path=resolve_path(value,parent).resolve()
            if str(path) in found:return
            found[str(path)]=sha256_file(path) if path.is_file() else "MISSING"
            if path.is_file() and path.suffix.lower() in {".yaml",".yml",".json"}:
                walk(read_json(path) if path.suffix.lower()==".json" else read_yaml(path),path.parent)
    walk(source_cfg,Path(base_dir or Path.cwd()))
    return found


def _valid_tcp_model(model, source_cfg) -> bool:
    """Check the exact implemented transform family over its declared opening range."""
    import numpy as np
    from ..convert.prepare import tcp_transforms
    from ..geometry.tcp_contract import is_approximate_tcp, validate_tcp_usage
    if not isinstance(model,dict) or not model or is_approximate_tcp(model):return False
    try:
        from ..schema.hands import source_hands
        hands=source_hands(source_cfg)
        validate_tcp_usage(model, model.get("recording_id"), model.get("device_version"), True,
                           hands=hands, source_sha256=model.get("source_sha256"))
        for hand in hands:
            m=model.get("hands",{}).get(hand,model)
            widths=(source_cfg.get("gripper") or {}).get("range")
            if widths is None and m.get("table"):
                widths=[min(x["width_m"] for x in m["table"]),max(x["width_m"] for x in m["table"])]
            widths=widths or [0,.103]
            lo,hi=map(float,widths)
            if not np.isfinite([lo,hi]).all() or lo<0 or hi<=lo:return False
            transforms=tcp_transforms(model,np.asarray([lo,(lo+hi)/2,hi]),hand)
            if not np.isfinite(transforms).all():return False
        return True
    except (TypeError,ValueError,KeyError,IndexError):
        return False


def _gripper_unit_version(source: str, source_cfg: dict, base_dir=None) -> str | None:
    """Bind the documented scalar unit without certifying pose units or measurement accuracy.

    The evidence remains valid when unrelated timing/calibration fields change. Source mappings,
    conversions and the contents of the local basis file are part of this claim's identity.
    """
    import math
    from ..configuration import resolve_path
    from ..schema.hands import source_hands
    gripper = source_cfg.get("gripper") or {}
    if gripper.get("unit") != "m" or not gripper.get("basis") or not source_cfg.get("adapter_version"):
        return None
    basis = gripper["basis"]
    if (not isinstance(basis, str) or "://" in basis or Path(basis).suffix.lower() not in {".json", ".yaml", ".yml"}
            or not resolve_path(basis, base_dir).is_file()):
        return None
    for key, default in (("scale", 1.0), ("offset", 0.0)):
        value = gripper.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return None
    contract = {"source": source, "adapter_version": source_cfg["adapter_version"],
                "gripper": gripper, "hands": source_hands(source_cfg),
                "devices": source_cfg.get("hands"),
                "topic": (source_cfg.get("topics") or {}).get("gripper"),
                "streams": {k: v for k, v in (source_cfg.get("streams") or {}).items()
                            if k.split(".", 1)[0] == "width"}}
    dependencies = referenced_content(contract, base_dir)
    if not dependencies or any(v == "MISSING" for v in dependencies.values()):
        return None
    # Configured paths are already in the contract; content hashes stay portable across checkouts.
    return "gripper-unit:" + fingerprint(contract, sorted(dependencies.values()))


def expected_versions(source: str, source_cfg: dict, device_versions: list[str],
                      calibration: dict | None = None, base_dir=None, opening=None) -> dict[str, str | None]:
    """Current evidence identity includes config bytes, referenced files and TCP model.

    ``opening`` is the run's :class:`~umi2robot.qc.limits.OpeningLimits`; changing the range,
    tolerance or basis changes the version, so evidence registered for an older definition stops counting.
    """
    from ..geometry import GEOMETRY_VERSION
    out={"transform_math":GEOMETRY_VERSION}
    out[f"gripper_unit:{source}"] = _gripper_unit_version(source, source_cfg, base_dir)
    out[f"opening_range:{source}"]=f"opening:{fingerprint(opening.as_dict())}" if opening is not None else None
    dependencies=referenced_content(source_cfg,base_dir)
    deps_valid=all(v!="MISSING" for v in dependencies.values())
    source_version=f"source:{fingerprint(source,source_cfg,dependencies)}" if source_cfg.get("adapter_version") and deps_valid else None
    pose=source_cfg.get("pose") or {}
    timestamp=source_cfg.get("timestamp") or {}
    known=lambda value:isinstance(value,str) and value.strip().lower() not in ("","unknown","unconfirmed","pending")
    out[f"reference_point:{source}"]=source_version if known(pose.get("reference")) else None
    from ..schema.hands import source_hands
    two_hands=len(source_hands(source_cfg))>1
    out[f"hand_frames:{source}"]=source_version if two_hands and known(pose.get("world_frame")) else None
    clocks_known=all(known(timestamp.get(k)) for k in ("unit","semantics","clock"))
    for k in ("clock_relation","image_width_sync"):
        out[f"{k}:{source}"]=source_version if clocks_known else None
    tcp=source_cfg.get("tcp_transform") or {}
    for dv in device_versions:
        from ..geometry.tcp_contract import load_tcp_model
        load_failed=False
        try:
            model=load_tcp_model(source_cfg,base_dir)
        except (OSError,ValueError,TypeError):
            model={}
            load_failed=True
        if not model and not load_failed:
            params=tcp.get(dv)
            model=dict(params) if isinstance(params,dict) else {}
            if tcp.get("width_dependent"):
                model["width_dependent"]=True
        # The independent evidence item is still explicitly scoped to dv even
        # when the configured numerical model happens to be shared.
        matching_device=not model.get("device_version") or model["device_version"]==dv
        out[f"tcp_params:{dv}"]=f"tcp:{fingerprint(dv,model,dependencies)}" if deps_valid and matching_device and _valid_tcp_model(model,source_cfg) else None
        cal=(calibration or {}).get(dv)
        out[f"scale_error:{dv}"]=cal
        out[f"pose_sync_error:{dv}"]=cal
    return out


def item_status(registry: dict[str, EvidenceRecord], expected: dict[str, str | None], item: str, na_exempt=()) -> tuple[str, str]:
    """某一项在当前配置下的结论和原因。没登记、版本对不上都算证据不足。"""
    rec = registry.get(item)
    if rec is None:
        return INSUFF_L, "没有登记"
    want = expected.get(item)
    if want is None:
        return INSUFF_L, "当前配置下没有可对照的版本（如参数未填写）"
    if rec.version != want:
        return INSUFF_L, f"登记的版本 {rec.version} 与当前要求的 {want} 不一致"
    if rec.conclusion == NA_L and item not in na_exempt:
        return INSUFF_L, "未明确豁免的必需证据不能使用不适用"
    return rec.conclusion, rec.result


def covered_items(registry: dict[str, EvidenceRecord], expected: dict[str, str | None]) -> list[str]:
    """结论为通过、版本与当前配置一致的证据项。发布清单的 evidence_items 只从这里来。"""
    return sorted(i for i in registry if item_status(registry, expected, i)[0] == PASS_L)


def level_from_registry(registry: dict[str, EvidenceRecord], expected: dict[str, str | None],
                        device_version: str, source: str, requirements: dict) -> str:
    return evidence_level(covered_items(registry, expected), device_version, source, requirements)
