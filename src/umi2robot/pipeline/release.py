"""发布清单（v0.3）。

QC 结论要能跟着数据进到合并后的训练库。中间片段的 meta.json 不会自动成为训练器的筛选条件，
合并子库还会改变 episode 编号，所以用一份清单把每一段从来源追到训练：

    segment_id → 来源文件及时间范围 → L0、L1、L2 各自的结论、规则版本和所检查产物的指纹
               → 子库与子库 episode → 合并库版本与合并库 episode → 证据项与证据级别 → 本次训练是否纳入

训练用的 episode 清单只从这里生成（training_episodes），并且同时核对：
- 三个放行点都放行（可直接使用或可用有注意项）
- 三个放行点的规则版本都是本次要求的版本，用途一致
- 每个放行点检查的就是当前的产物：L0 查的源文件、L1 查的已对齐片段、L2 查的合并库都没有换过
- 合并库版本一致，episode 编号齐全且不重复
任何一条不满足都报错，不静默跳过。

v0.3：每行带上会话键、会话键来源、房间、任务族和 chunk，第 3 层的切分清单由此生成。切分清单单独存放、
绑定验收配置版本，发布清单本身不随验收配置变化。
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field, fields

RELEASABLE = ("pass", "warn")
LEVELS = ("format", "semantics", "accuracy")


def make_segment_id(source: str, recording_id: str, hand: str, t_start_ns: int, t_end_ns: int) -> str:
    """稳定编号：同一录制、同一手、同一时间范围永远得到同一个编号，与代码版本无关（版本另记）。

    键用录制身份而不是源文件：SO-101 一个数据集文件里有多个 episode，且各自从 t=0 计时。
    """
    key = f"{source}|{recording_id}|{hand}|{int(t_start_ns)}|{int(t_end_ns)}"
    return hashlib.sha1(key.encode()).hexdigest()[:16]


@dataclass
class ReleaseRow:
    segment_id: str
    recording_id: str
    source: str
    source_file: str
    device_version: str
    hand: str
    task: str
    t_start_ns: int
    t_end_ns: int
    duration_s: float
    purpose: str                      # QC 依据的数据源与训练用途
    source_fp: str                    # 当前源文件指纹
    segment_fp: str                   # 当前已对齐片段指纹
    l0_verdict: str
    l0_rule_version: str
    l0_input_fp: str                  # L0 检查时的源文件指纹
    l1_verdict: str
    l1_rule_version: str
    l1_input_fp: str                  # L1 检查时的已对齐片段指纹
    l2_verdict: str = "incomplete"
    l2_rule_version: str = ""
    l2_input_version: str = ""        # L2 检查的合并库版本
    shard_id: str = ""
    shard_episode: int = -1
    merged_version: str = ""
    merged_episode: int = -1
    evidence_items: list = field(default_factory=list)
    evidence_level: str = "format"
    included: bool = False            # 本次训练是否纳入
    exclude_reason: str = ""
    session_key: str = ""             # 会话键（pipeline.sessions），第 3 层按它切分
    session_method: str = ""          # device_time 或 chunk
    scene: str = ""                   # 房间，目录里没有就留空
    task_family: str = ""             # 去掉房间后的任务，跨场景留出用
    chunk: str = ""


def evidence_level(items: list[str], device_version: str, source: str, requirements: dict) -> str:
    """由具体证据项推出证据级别。只有覆盖到的内容才能升级。

    requirements 来自 configs/qc/thresholds.yaml 的 evidence，项目名里的 {device_version}、{source}
    会换成本行的值，所以 V3 的 TCP 参数核实过，不会让 V4 的片段也升级。
    """
    have = set(items)
    need = lambda lvl: {s.format(device_version=device_version, source=source) for s in requirements.get(lvl, [])}
    if not need("semantics") <= have:
        return "format"
    if not need("accuracy") <= have:
        return "semantics"
    return "accuracy"


def write_manifest(rows: list[ReleaseRow], path: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    ids = [r.segment_id for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("发布清单里有重复的 segment_id")
    cols = {f.name: [getattr(r, f.name) for r in rows] for f in fields(ReleaseRow)}
    cols["evidence_items"] = pa.array([list(r.evidence_items) for r in rows], type=pa.list_(pa.string()))
    pq.write_table(pa.table(cols), path)


def read_manifest(path: str) -> list[ReleaseRow]:
    import pyarrow.parquet as pq

    return [ReleaseRow(**r) for r in pq.read_table(path).to_pylist()]


def release_problems(r: ReleaseRow, merged_version: str, purpose: str, rule_versions: dict) -> list[str]:
    """一行纳入训练前必须满足的条件，返回不满足的项。"""
    p = []
    if "by_device" in rule_versions:
        # A combined release keeps each parent’s L0/L1 policy and rechecks L2 on the merged bytes.
        if purpose != rule_versions.get("purpose"):
            return ["Combined release purpose does not match the requested training purpose"]
        policy = rule_versions["by_device"].get(r.device_version)
        if not policy:
            return [f"No parent release policy for device {r.device_version}"]
        purpose = policy["purpose"]
        rule_versions = {"L0": policy["L0"], "L1": policy["L1"], "L2": rule_versions["L2"]}
    if r.purpose != purpose:
        p.append(f"用途为 {r.purpose}，本次要求 {purpose}")
    for st in ("l0", "l1", "l2"):
        v, rv = getattr(r, f"{st}_verdict"), getattr(r, f"{st}_rule_version")
        if v not in RELEASABLE:
            p.append(f"{st.upper()} 结论为 {v}")
        want = rule_versions.get(st.upper())
        if not want or rv != want:
            p.append(f"{st.upper()} 规则版本为 {rv or '空'}，本次要求 {want or '未指定'}")
    if r.l0_input_fp != r.source_fp:
        p.append("L0 检查的源文件与当前源文件不一致")
    if r.l1_input_fp != r.segment_fp:
        p.append("L1 检查的片段与当前片段不一致")
    if r.l2_input_version != r.merged_version:
        p.append("L2 检查的合并库与当前合并库版本不一致")
    if r.merged_version != merged_version:
        p.append(f"合并库版本为 {r.merged_version or '空'}，本次要求 {merged_version}")
    if r.merged_episode < 0:
        p.append("没有合并库 episode 编号")
    return p


def training_episodes(rows: list[ReleaseRow], merged_version: str, purpose: str, rule_versions: dict) -> list[int]:
    """生成本次训练用的 episode 清单。rule_versions 形如 {"L0": ..., "L1": ..., "L2": ...}。"""
    chosen = [r for r in rows if r.included]
    bad = {r.segment_id: release_problems(r, merged_version, purpose, rule_versions) for r in chosen}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        first = "，".join(f"{k}（{v[0]}）" for k, v in list(bad.items())[:3])
        raise ValueError(f"{len(bad)} 个纳入训练的片段不满足放行条件，例如 {first}")
    eps = sorted(r.merged_episode for r in chosen)
    if len(eps) != len(set(eps)):
        raise ValueError("合并库 episode 编号重复")
    return eps


def effective_hours_by_task(rows: list[ReleaseRow], included_only: bool = True) -> dict:
    """按任务统计有效时长。按任务均衡抽的是文件数，不等于训练时长均衡，所以要单独报告。"""
    out: dict[str, float] = {}
    for r in rows:
        if included_only and not r.included:
            continue
        out[r.task] = out.get(r.task, 0.0) + r.duration_s / 3600
    return dict(sorted(out.items()))


def as_dicts(rows: list[ReleaseRow]) -> list[dict]:
    return [asdict(r) for r in rows]
