"""Validate measured artifacts used by acceptance, without importing ML SDKs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

RESUME_ITEMS=("interrupt_before_finalize","crash_after_publish_before_register",
              "config_change_invalidates","rerun_no_duplicate_episodes")


def file_sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def check_file(path, expected):
    if not path or not expected or not Path(path).is_file():
        return False
    return file_sha256(path)==expected


def smoke_problems(smoke, minimum_steps=2000):
    """Loss and restore conclusions are recomputed; legacy booleans are ignored."""
    if not smoke:
        return ["没有冒烟训练记录"]
    problems=[]
    steps=smoke.get("steps")
    losses=smoke.get("losses")
    if isinstance(steps,bool) or not isinstance(steps,int) or steps<minimum_steps:
        problems.append(f"冒烟训练步数少于 {minimum_steps}")
    try:
        indices=[r["step"] for r in losses]
        values=np.asarray([r["loss"] for r in losses],float)
        if len(indices)<2 or indices!=list(range(1,steps+1)) or not np.isfinite(values).all():
            raise ValueError("loss 记录必须覆盖每个训练步且为有限值")
        window=max(1,min(20,len(values)//4))
        if float(np.mean(values[-window:]))>=float(np.mean(values[:window])):
            problems.append("实测首尾 loss 窗口没有下降")
    except (TypeError,KeyError,ValueError):
        problems.append("缺少完整、有限的逐步 loss 记录")
    digest=smoke.get("checkpoint_sha256") or smoke.get("sha256")
    if not check_file(smoke.get("checkpoint_path"),digest):
        problems.append("检查点不存在或实测 SHA256 不匹配")
    restore=smoke.get("restore_check") or {}
    diff=restore.get("prediction_max_abs_diff")
    if isinstance(diff,bool) or not isinstance(diff,(int,float)) or not np.isfinite(diff) or diff>1e-6 or diff<0:
        problems.append("恢复检查没有有效的预测差值或差值大于 1e-6")
    restore_path=restore.get("checkpoint_path") or smoke.get("checkpoint_path")
    restore_sha=restore.get("checkpoint_sha256") or digest
    if not check_file(restore_path,restore_sha):
        problems.append("恢复检查的检查点哈希失效")
    return problems


def resume_item_problems(item,record):
    """Require a hash-bound measurement record and compare its actual outcome."""
    if not isinstance(record,dict):
        return [f"续跑验收 {item} 缺少实测记录（布尔承诺无效）"]
    path=record.get("evidence_path")
    if not check_file(path,record.get("sha256")):
        return [f"续跑验收 {item} 的实测文件不存在或哈希不匹配"]
    try:
        measured=json.loads(Path(path).read_text())
    except (ValueError,OSError):
        return [f"续跑验收 {item} 的实测文件不能读取"]
    if measured.get("item")!=item or "observed" not in measured or "expected" not in measured:
        return [f"续跑验收 {item} 的文件缺少 observed/expected"]
    if isinstance(measured["observed"],bool) or isinstance(measured["expected"],bool):
        return [f"续跑验收 {item} 必须包含状态、计数或产物记录，不能只填布尔值"]
    if measured["observed"]!=measured["expected"]:
        return [f"续跑验收 {item} 实测结果与期望不一致"]
    return []


def resume_binding_problems(item,record,code_fingerprint=None,hands=None):
    """Recovery evidence must come from the code that built this dataset and exercise its hand layout.

    These are applicability problems, not failed recoveries: the label they justify is evidence-insufficient.
    Evidence written before hands were recorded came from the one-hand fixture.
    """
    if code_fingerprint is None and hands is None:
        return []
    try:
        measured=json.loads(Path(record["evidence_path"]).read_text())
    except (TypeError,KeyError,ValueError,OSError):
        return []                                  # resume_item_problems reports unreadable evidence
    problems=[]
    if code_fingerprint is not None and measured.get("code_fingerprint")!=code_fingerprint:
        problems.append(f"续跑验收 {item} 的记录来自另一版本代码（{str(measured.get('code_fingerprint'))[:12]}），"
                        f"不是构建本数据集的 {str(code_fingerprint)[:12]}")
    recorded=list(measured.get("hands") or ["right"])
    if hands is not None and recorded!=list(hands):
        problems.append(f"续跑验收 {item} 的记录用 {recorded} 手配置，本数据集是 {list(hands)}")
    return problems


def episode_hands(episode):
    source=(episode or {}).get("source") or {}
    hands=source.get("hands") or ([source["hand"]] if source.get("hand") else [])
    return [str(h) for h in hands]


def dataset_declaration_problems(cfg,manifest):
    """Compare what layer 1 declares with the released dataset's own manifest: (contradictions, unverifiable).

    The layer-1 claim names the LeRobot commit, so the commit the dataset was written with must match it.
    The declared stored view and hands must match every episode. Undeclared fields are not checked.
    """
    failed,missing=[],[]
    manifest=manifest or {}
    declared=str(cfg.get("interfaces.lerobot_commit") or "").strip().lower()
    actual=str(manifest.get("lerobot_commit") or "").strip().lower()
    if not actual:
        missing.append("合并库清单没有记录写入时的 LeRobot 版本，无法核对 interfaces.lerobot_commit")
    elif len(declared)<7 or not actual.startswith(declared):
        failed.append(f"冻结声明的 LeRobot {declared or '（空）'} 与数据集实际写入用的 {actual} 不一致")
    episodes=manifest.get("episodes") or []
    view,hands=cfg.get("interfaces.dataset_view"),cfg.get("scope.hands")
    if (view is not None or hands is not None) and not episodes:
        missing.append("合并库清单没有 episode，无法核对 interfaces.dataset_view 与 scope.hands")
        return failed,missing
    if view is not None:
        views={str((e.get("versions") or {}).get("view") or "").split("+",1)[0] for e in episodes}
        if "" in views:
            missing.append("有 episode 没有记录 view 版本，无法核对 interfaces.dataset_view")
        elif views!={str(view)}:
            failed.append(f"冻结声明的 dataset_view {view} 与数据集实际的 {sorted(views)} 不一致")
    if hands is not None:
        actual_hands={tuple(episode_hands(e)) for e in episodes}
        if () in actual_hands:
            missing.append("有 episode 没有记录手配置，无法核对 scope.hands")
        elif actual_hands!={tuple(hands)}:
            failed.append(f"冻结声明的 hands {list(hands)} 与数据集实际的 {[list(h) for h in sorted(actual_hands)]} 不一致")
    return failed,missing


TRAINING_INTERFACE_DEFAULTS={
    "policy":"trajectory_mlp_cnn","batch_size":32,"lr":1e-3,"weight_decay":1e-4,
    "hidden_dim":128,"history_frames":2,"horizons_frames":[1,15,30],"image_size":[64,64],
    "sample_stride":3,"eval_stride":3,"checkpoint_rule":"last","validation_samples":128,
    "eval_batch_size":64,"grad_clip":1.0,"stats_max_samples":None,
    "state_input":["relative_tcp","gripper_width"],
}
ENGINEERING_BUDGET_KEYS={"steps","checkpoint_interval","num_threads","device","seed","umi_steps","finetune_steps","subsets"}


def training_interface_problems(smoke,registered,overrides=None):
    """Compare actual training interfaces while allowing engineering run budgets.

    Defaults exactly match the implemented baseline trainer. Missing state_input
    therefore means relative TCP history plus gripper width, never an arbitrary
    interpretation inferred from a checkpoint's dimension alone.
    """
    from ..pipeline.state import fingerprint
    actual=(smoke or {}).get("config")
    if not isinstance(actual,dict) or (smoke or {}).get("config_fp")!=fingerprint(actual):
        return ["冒烟记录缺少与内容指纹绑定的实际训练配置"]
    def canonical(config):
        merged={**TRAINING_INTERFACE_DEFAULTS,**config}
        if merged.get("state_input") is None:
            merged["state_input"]=TRAINING_INTERFACE_DEFAULTS["state_input"]
        return {k:v for k,v in merged.items() if k not in ENGINEERING_BUDGET_KEYS}
    expected=canonical({**registered,**(overrides or {})})
    measured=canonical(actual)
    differences=[k for k in sorted(set(expected)|set(measured)) if expected.get(k)!=measured.get(k)]
    if differences:
        return ["冒烟训练接口与冻结配置不一致："+"、".join(differences)]
    return []
