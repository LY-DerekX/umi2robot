"""切分清单（v0.3）。第 3 层按会话切分。切分清单单独存放、绑定验收配置版本，不改发布清单。

步骤：
1. 只取发布清单里纳入训练的行，每行必须有会话键。
2. 跨场景留出：同一任务族出现在至少 min_scenes 个房间时，留出一个房间作为 test_scene
   （默认有效时长最短的房间，可在 overrides 里指定）。和留出行同一会话的其他行不进训练，记为 leak_guard。
3. 会话数不少于 min_sessions_per_task 的任务整会话分配：先按任务（会话少的先）各保证一个测试会话和一个验证会话，
   剩下的会话按哈希顺序贪心分配，让每个任务的时长比例接近目标。会话跨任务时整个会话一起走。
4. 会话不够的任务：录制时间在统一时钟上时按时间切块，块与块之间至少隔 gap_s，落在间隔里的行不用（gap）。
   否则这个任务只进训练集（train_only），在汇总里列出。
5. 近重复：给了片段签名时，评估集里和训练集近重复的片段不参与评估（near_duplicate）。
6. 泄漏检查：整会话分配的行，一个会话只能在一个切分里。时间切块的行，同一会话里训练和评估之间至少隔 gap_s。
   检查不过直接报错。

同分布（test）、跨场景（test_scene）和各切分方法的结果在报告里分开报。
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from ..pipeline.state import fingerprint

SPLITS = ("train", "val", "test", "test_scene", "unused")
EVAL_SPLITS = ("val", "test", "test_scene")
METHOD_SPLITS = {                     # 每种方法允许落到的切分
    "session": ("train", "val", "test"),
    "time_block": ("train", "val", "test"),
    "scene_holdout": ("test_scene",),
    "train_only": ("train",),
    "leak_guard": ("unused",),
    "gap": ("unused",),
    "near_duplicate": ("unused",),
}


@dataclass
class SplitRow:
    segment_id: str
    task: str
    task_family: str
    scene: str
    session_key: str
    split: str
    method: str
    acceptance_version: str
    release_fingerprint: str = ""
    split_policy_fp: str = ""


def release_binding(row) -> str:
    keys = ("segment_id", "recording_id", "source_file", "source_fp", "segment_fp", "session_key", "session_method",
            "task", "task_family", "scene", "chunk", "t_start_ns", "t_end_ns", "merged_version", "merged_episode", "included")
    return fingerprint({k: getattr(row, k, None) for k in keys})


def _h(seed, key: str) -> str:
    return hashlib.sha1(f"{seed}|{key}".encode()).hexdigest()


# ---------------------------------------------------------------- 近重复
def dhash64(img: np.ndarray) -> int:
    """差值哈希：灰度图按块均值缩成 8×9，相邻像素比大小得到 64 位。只用来找近重复，不做别的判断。"""
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(axis=2)
    if a.shape[0] < 8 or a.shape[1] < 9:
        raise ValueError("图像太小")
    rows = np.array_split(np.arange(a.shape[0]), 8)
    cols = np.array_split(np.arange(a.shape[1]), 9)
    small = np.array([[a[np.ix_(r, c)].mean() for c in cols] for r in rows])
    bits = (small[:, 1:] > small[:, :-1]).astype(np.uint8).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount64(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.uint64)
    return _POP8[x.view(np.uint8)].reshape(*x.shape, 8).sum(axis=-1)


def near_duplicates(signatures: dict, train_ids: list[str], eval_ids: list[str], max_hamming: int,
                    chunk: int = 4096) -> set[str]:
    """评估片段里，任何一个签名和训练集任何一个签名的汉明距离不超过 max_hamming 的，返回其编号。"""
    required = set(train_ids) | set(eval_ids)
    if any(i not in signatures or len(signatures[i]) == 0 for i in required):
        raise ValueError("近重复检查缺少签名，不能假定无泄漏")
    if isinstance(max_hamming,bool) or not isinstance(max_hamming,(int,np.integer)) or not 0<=max_hamming<=64 or chunk<1:
        raise ValueError("近重复距离或分块参数无效")
    for i in required:
        values=signatures[i]
        if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) or not 0<=int(v)<2**64 for v in values):
            raise ValueError("近重复签名必须是非空 uint64 整数序列")
    train = [np.asarray(signatures[i], dtype=np.uint64).ravel() for i in train_ids]
    if not train:
        return set()
    T = np.concatenate(train)
    flagged = set()
    for sid in eval_ids:
        x = np.asarray(signatures[sid], dtype=np.uint64).ravel()
        for k in range(0, len(T), chunk):
            d = _popcount64(x[:, None] ^ T[None, k:k + chunk])
            if (d <= max_hamming).any():
                flagged.add(sid)
                break
    return flagged


# ---------------------------------------------------------------- 切分
def build_split(rows: list, cfg_split: dict, acceptance_version: str, unix_clock_recordings=None,
                signatures: dict | None = None) -> tuple[list[SplitRow], dict]:
    """rows 是发布清单的行（ReleaseRow）。返回 (切分清单, 汇总)。"""
    rows = [r for r in rows if r.included]
    if not rows:
        raise ValueError("没有纳入训练的片段")
    ids = [r.segment_id for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("segment_id 重复")
    no_key = [r.segment_id for r in rows if not r.session_key]
    if no_key:
        raise ValueError(f"{len(no_key)} 个片段没有会话键，例如 {no_key[:3]}")
    fr, seed = cfg_split["fractions"], cfg_split["seed"]
    fam = lambda r: r.task_family or r.task
    assign: dict[str, tuple[str, str]] = {}
    summary = {"held_out_scenes": {}, "session_tasks": [], "time_block_tasks": [], "train_only_tasks": [],
               "near_duplicates": 0}

    # 2. 跨场景留出
    sh = cfg_split.get("scene_holdout") or {}
    if sh.get("enabled"):
        dur = defaultdict(lambda: defaultdict(float))
        for r in rows:
            if r.scene:
                dur[fam(r)][r.scene] += r.duration_s
        held_sessions = set()
        for family, sd in sorted(dur.items()):
            if len(sd) < sh.get("min_scenes", 2):
                continue
            pick = (sh.get("overrides") or {}).get(family)
            if pick is None:
                pick = min(sorted(sd), key=lambda s: (sd[s], s))
            elif pick not in sd:
                raise ValueError(f"{family} 指定留出的房间 {pick} 不存在")
            summary["held_out_scenes"][family] = pick
            for r in rows:
                if fam(r) == family and r.scene == pick:
                    assign[r.segment_id] = ("test_scene", "scene_holdout")
                    held_sessions.add(r.session_key)
        for r in rows:
            if r.segment_id not in assign and r.session_key in held_sessions:
                assign[r.segment_id] = ("unused", "leak_guard")

    # 3. 整会话分配
    remaining = [r for r in rows if r.segment_id not in assign]
    sess_rows, task_sessions = defaultdict(list), defaultdict(set)
    for r in remaining:
        sess_rows[r.session_key].append(r)
        task_sessions[r.task].add(r.session_key)
    eligible = {t for t, ss in task_sessions.items() if len(ss) >= cfg_split.get("min_sessions_per_task", 3)}
    sess_split: dict[str, str] = {}
    for t in sorted(eligible, key=lambda t: (len(task_sessions[t]), t)):
        ss = sorted(task_sessions[t], key=lambda s: _h(seed, s))
        for target in ("test", "val"):
            if fr.get(target, 0) <= 0 or any(sess_split.get(s) == target for s in ss):
                continue
            free = [s for s in ss if s not in sess_split]
            has_train = any(sess_split.get(s) == "train" for s in ss)
            if len(free) >= (1 if has_train else 2):      # 至少给训练集留一个会话
                sess_split[free[-1]] = target
    done = defaultdict(lambda: defaultdict(float))       # 任务 → 切分 → 已分配时长
    for s, sp in sess_split.items():
        for r in sess_rows[s]:
            done[r.task][sp] += r.duration_s
    targets = [k for k in ("train", "val", "test") if fr.get(k, 0) > 0]
    rest = sorted({s for t in eligible for s in task_sessions[t]} - set(sess_split), key=lambda s: _h(seed, s))
    for s in rest:
        d = defaultdict(float)
        for r in sess_rows[s]:
            if r.task in eligible:
                d[r.task] += r.duration_s

        def deficit(sp):
            return sum(dt * (fr[sp] * (sum(done[t].values()) + dt) - done[t][sp]) for t, dt in d.items())

        best = max(targets, key=lambda sp: (deficit(sp), -targets.index(sp)))
        sess_split[s] = best
        for r in sess_rows[s]:
            done[r.task][best] += r.duration_s
    for s, sp in sess_split.items():
        for r in sess_rows[s]:
            assign[r.segment_id] = (sp, "session")
    summary["session_tasks"] = sorted(eligible)

    # 4. 会话不够的任务：按时间切块，或只进训练集
    tb = cfg_split.get("time_block") or {}
    gap_ns = int(float(tb.get("gap_s", 60)) * 1e9)
    unix = set(unix_clock_recordings or ())
    left = defaultdict(list)
    for r in remaining:
        if r.segment_id not in assign:
            left[r.task].append(r)
    bounds = (fr.get("train", 0), fr.get("train", 0) + fr.get("val", 0))
    for t, rs in sorted(left.items()):
        usable = (tb.get("enabled") and len(rs) >= tb.get("min_segments", 6)
                  and all(r.recording_id in unix for r in rs))
        if not usable:
            for r in rs:
                assign[r.segment_id] = ("train", "train_only")
            summary["train_only_tasks"].append(t)
            continue
        rs = sorted(rs, key=lambda r: (r.t_start_ns, r.segment_id))
        total, cum, max_end = sum(r.duration_s for r in rs), 0.0, {}
        for r in rs:
            mid = (cum + r.duration_s / 2) / total
            cum += r.duration_s
            sp = "train" if mid < bounds[0] else ("val" if mid < bounds[1] else "test")
            if any(other != sp and r.t_start_ns - end < gap_ns for other, end in max_end.items()):
                assign[r.segment_id] = ("unused", "gap")
                continue
            assign[r.segment_id] = (sp, "time_block")
            max_end[sp] = max(max_end.get(sp, r.t_end_ns), r.t_end_ns)
        summary["time_block_tasks"].append(t)

    # 5. Near-duplicate checks must actually run; absence is not a negative result.
    nd = cfg_split.get("near_duplicate") or {}
    enabled = nd.get("enabled", bool(nd))
    train_ids = [k for k, (sp, _) in assign.items() if sp == "train"]
    eval_ids = [k for k, (sp, _) in assign.items() if sp in EVAL_SPLITS]
    summary["near_duplicate_checked"] = False
    if enabled and eval_ids:
        if signatures is None:
            raise ValueError("近重复检查已启用但没有图像签名")
        required = set(train_ids + eval_ids)
        count = int(nd.get("frames_per_segment", 1))
        if any(k not in signatures or len(signatures[k]) < count for k in required):
            raise ValueError("近重复签名覆盖不足，不能发布评估切分")
        flagged = near_duplicates(signatures, train_ids, eval_ids, int(nd.get("max_hamming", 6)))
        vals = [k for k, (sp, _) in assign.items() if sp == "val" and k not in flagged]
        tests = [k for k, (sp, _) in assign.items() if sp in ("test", "test_scene")]
        if vals and tests:
            flagged |= near_duplicates(signatures, vals, tests, int(nd.get("max_hamming", 6)))
        for k in flagged:
            assign[k] = ("unused", "near_duplicate")
        summary["near_duplicates"] = len(flagged)
        summary["near_duplicate_checked"] = True
        summary["signatures_fp"] = fingerprint({k: [int(x) for x in signatures[k]] for k in sorted(required)})
    policy_fp = fingerprint(cfg_split)
    out = [SplitRow(r.segment_id, r.task, fam(r), r.scene, r.session_key, *assign[r.segment_id], acceptance_version,
                    release_binding(r), policy_fp) for r in rows]
    problems = check_split(out, rows, gap_ns)
    if problems:
        raise ValueError("切分清单没通过泄漏检查：" + "，".join(problems[:5]))
    summary["coverage"] = coverage(out, rows)
    return out, summary


def check_split(split_rows: list[SplitRow], rows: list, gap_ns: int, acceptance_version=None, policy_fp=None) -> list[str]:
    """切分清单的独立检查，build_split 之后必跑，也可以对外部给的清单跑。"""
    p = []
    included = {r.segment_id: r for r in rows if r.included}
    got = [x.segment_id for x in split_rows]
    if len(got) != len(set(got)):
        p.append("切分清单里有重复片段")
    if set(got) != set(included):
        p.append(f"切分清单与纳入训练的片段不一致（缺 {len(set(included) - set(got))}，多 {len(set(got) - set(included))}）")
    if len({x.acceptance_version for x in split_rows}) > 1:
        p.append("切分清单混用了多个验收配置版本")
    for x in split_rows:
        row = included.get(x.segment_id)
        if not x.acceptance_version or (acceptance_version is not None and x.acceptance_version != acceptance_version):
            p.append(f"{x.segment_id}：切分验收版本已过期")
        if not x.split_policy_fp or (policy_fp is not None and x.split_policy_fp != policy_fp):
            p.append(f"{x.segment_id}：切分策略绑定缺失或过期")
        if row is not None:
            if x.release_fingerprint != release_binding(row):
                p.append(f"{x.segment_id}：切分绑定的发布数据或会话已过期")
            if (x.task, x.task_family, x.scene, x.session_key) != (row.task, row.task_family or row.task, row.scene, row.session_key):
                p.append(f"{x.segment_id}：切分的会话/任务元数据被修改")
        if x.split not in METHOD_SPLITS.get(x.method, ()):
            p.append(f"{x.segment_id}：方法 {x.method} 不能落到 {x.split}")
    by_sess = defaultdict(list)
    for x in split_rows:
        if x.split != "unused" and x.segment_id in included:
            by_sess[x.session_key].append(x)
    for s, xs in by_sess.items():
        splits = {x.split for x in xs}
        if len(splits) < 2:
            continue
        if any(x.method != "time_block" for x in xs):
            p.append(f"会话 {s} 同时出现在 {sorted(splits)} 里")
            continue
        for i, a in enumerate(xs):
            ra = included[a.segment_id]
            for b in xs[i + 1:]:
                if a.split == b.split:
                    continue
                rb = included[b.segment_id]
                if max(rb.t_start_ns - ra.t_end_ns, ra.t_start_ns - rb.t_end_ns) < gap_ns:
                    p.append(f"会话 {s} 里 {a.split} 和 {b.split} 的间隔不足")
    return p


def coverage(split_rows: list[SplitRow], rows: list) -> dict:
    """每个任务各切分的会话数和小时数，以及用到的方法。"""
    dur = {r.segment_id: r.duration_s for r in rows}
    out: dict = {}
    for x in split_rows:
        c = out.setdefault(x.task, {"sessions": defaultdict(set), "hours": defaultdict(float), "methods": set()})
        c["sessions"][x.split].add(x.session_key)
        c["hours"][x.split] += dur[x.segment_id] / 3600
        c["methods"].add(x.method)
    return {t: {"sessions": {k: len(v) for k, v in c["sessions"].items()},
                "hours": {k: round(v, 4) for k, v in c["hours"].items()}, "methods": sorted(c["methods"])}
            for t, c in sorted(out.items())}


def write_split(split_rows: list[SplitRow], path: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [asdict(x) for x in split_rows]
    pq.write_table(pa.table({k: [r[k] for r in rows] for k in rows[0]}), path)


def read_split(path: str) -> list[SplitRow]:
    import pyarrow.parquet as pq

    rows = [SplitRow(**r) for r in pq.read_table(path).to_pylist()]
    if not rows or any(not r.release_fingerprint or not r.split_policy_fp for r in rows):
        raise ValueError("旧切分缺少输入绑定，请重新生成")
    return rows
