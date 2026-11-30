"""处理状态与续跑（v0.2，按外部评审修订）。

只记“完成”不够，要防住两种情况：
1. 写了一半、finalize 之前退出：产物先写临时目录，finalize 并校验通过后才原子改名发布，最后登记完成。
   临时目录里的东西永远不算完成。
2. 改了 TCP 标定、时间偏移或代码后重跑：完成记录绑定输入指纹、配置指纹和代码版本，任何一个变了就不算完成。

恢复时还要核对实际产物（存在且摘要一致），不假设 SQLite 和文件系统处在同一个事务里。

v0.2.1 补上“已发布、未登记”的情况：每个产物目录里带一份出处文件（_provenance.json，记 item、step、输入指纹、
配置指纹、代码版本），在发布之前写好。恢复时按 recover() 的顺序判断：出处与当前一致且产物校验通过就补登记，
不一致就把旧产物改名隔离后重建，永远不覆盖、不静默沿用。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sqlite3
import time
import uuid

from ..configuration import is_filesystem_metadata

PROVENANCE = "_provenance.json"


def fingerprint(*parts) -> str:
    """任意可 JSON 序列化的内容 -> 摘要。配置、输入文件清单都用它。"""
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:20]


def digest_path(path: str, fast: bool = False) -> str:
    """文件或目录的摘要。fast=True 只用相对路径、大小和修改时间，适合很大的视频目录。"""
    h = hashlib.sha256()
    if os.path.isfile(path):
        files = [("", path)]
    else:
        # Genuine AppleDouble companions and .DS_Store are volume metadata, not artifact content.
        files = sorted((os.path.relpath(os.path.join(r, f), path), os.path.join(r, f))
                       for r, _, fs in os.walk(path) for f in fs if not is_filesystem_metadata(os.path.join(r, f)))
    for rel, full in files:
        st = os.stat(full)
        h.update(f"{rel}\0{st.st_size}\0".encode())
        if fast:
            h.update(str(st.st_mtime_ns).encode())
        else:
            with open(full, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
    return h.hexdigest()[:20]


class StepStore:
    """state.sqlite：每个 (item, step) 一行，记录输入指纹、配置指纹、代码版本、产物路径和摘要。"""

    def __init__(self, path: str):
        self.path = path
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS steps (
                item TEXT, step TEXT, input_fp TEXT, config_fp TEXT, code_version TEXT,
                output_path TEXT, output_fp TEXT, fast INTEGER, finished REAL, PRIMARY KEY (item, step))""")

    @contextlib.contextmanager
    def _conn(self):
        c = sqlite3.connect(self.path)
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def record(self, item: str, step: str, input_fp: str, config_fp: str, code_version: str,
               output_path: str, fast: bool = False) -> None:
        """产物已经发布到 output_path 之后再调用。同一 (item, step) 覆盖旧记录，不会重复。"""
        if not os.path.exists(output_path):
            raise FileNotFoundError(f"产物不存在，不能登记完成：{output_path}")
        out_fp = digest_path(output_path, fast)
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO steps VALUES (?,?,?,?,?,?,?,?,?)",
                      (item, step, input_fp, config_fp, code_version, output_path, out_fp, int(fast), time.time()))

    def is_done(self, item: str, step: str, input_fp: str, config_fp: str, code_version: str) -> bool:
        with self._conn() as c:
            row = c.execute("SELECT input_fp, config_fp, code_version, output_path, output_fp, fast FROM steps "
                            "WHERE item=? AND step=?", (item, step)).fetchone()
        if row is None:
            return False
        r_in, r_cfg, r_code, out_path, out_fp, fast = row
        if (r_in, r_cfg, r_code) != (input_fp, config_fp, code_version):
            return False                                   # 输入、配置或代码变了，旧结果作废
        if not os.path.exists(out_path):
            return False                                   # 记录还在，产物没了
        return digest_path(out_path, bool(fast)) == out_fp  # 产物被改过也不算完成

    def lookup(self, item: str, step: str):
        """返回 (input_fp, config_fp, code_version, output_path, output_fp, fast) 或 None。"""
        with self._conn() as c:
            return c.execute("SELECT input_fp, config_fp, code_version, output_path, output_fp, fast FROM steps "
                             "WHERE item=? AND step=?", (item, step)).fetchone()

    def invalidate(self, item: str, step: str | None = None) -> None:
        with self._conn() as c:
            if step is None:
                c.execute("DELETE FROM steps WHERE item=?", (item,))
            else:
                c.execute("DELETE FROM steps WHERE item=? AND step=?", (item, step))


@contextlib.contextmanager
def staging(final_path: str):
    """在 final_path 旁边建临时目录，产物先写进去。出异常时清掉临时目录，final_path 不受影响。

    用法：
        with staging(dst) as tmp:
            写入 tmp、finalize、校验
            publish(tmp, dst)
    """
    tmp = f"{final_path}.tmp-{uuid.uuid4().hex[:8]}"
    os.makedirs(tmp)
    try:
        yield tmp
    finally:
        if os.path.exists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)


def write_provenance(tmp_dir: str, item: str, step: str, input_fp: str, config_fp: str, code_version: str) -> None:
    """在发布之前把出处写进产物目录。"""
    with open(os.path.join(tmp_dir, PROVENANCE), "w", encoding="utf-8") as f:
        json.dump({"item": item, "step": step, "input_fp": input_fp, "config_fp": config_fp,
                   "code_version": code_version}, f, ensure_ascii=False)


def read_provenance(path: str) -> dict | None:
    try:
        with open(os.path.join(path, PROVENANCE), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def publish(tmp_path: str, final_path: str) -> None:
    """原子改名发布。产物里必须已有出处文件。目标已存在时拒绝覆盖，交给 recover() 处理。"""
    if read_provenance(tmp_path) is None:
        raise ValueError(f"产物缺少出处文件 {PROVENANCE}，不能发布：{tmp_path}")
    if os.path.exists(final_path):
        raise FileExistsError(f"目标已存在，不覆盖：{final_path}")
    os.replace(tmp_path, final_path)


def quarantine(final_path: str) -> str:
    """把旧产物改名隔离（不删除），腾出原路径。返回隔离后的路径。"""
    dst = f"{final_path}.stale-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    os.replace(final_path, dst)
    return dst


def recover(store: "StepStore", item: str, step: str, input_fp: str, config_fp: str, code_version: str,
            final_path: str, validate=None, fast: bool = False) -> str:
    """恢复协议。返回 "done"、"registered"、"absent" 或 "quarantined"：

    1. 记录与当前指纹一致，产物在 final_path 且摘要一致：done，跳过。
    2. 产物不存在：作废旧记录，absent，需要重建。
    3. 记录与当前指纹一致但产物摘要不符（被改过）：隔离，quarantined，需要重建。
    4. 记录与当前指纹一致、摘要和出处也一致，只是登记的路径不同（run 目录整体搬动或改名）：
       改登记到新路径，registered。内容与登记时逐字节相同，不重新校验、不重建。
    5. 没有一致的记录（发布后、登记前退出，或配置变了）：读产物里的出处。
       出处与当前指纹一致且 validate(产物) 通过：补登记，registered。
       否则隔离旧产物，quarantined，需要重建。
    """
    if not os.path.exists(final_path):
        store.invalidate(item, step)
        return "absent"
    row = store.lookup(item, step)
    same_fp = row is not None and tuple(row[:3]) == (input_fp, config_fp, code_version)
    prov = read_provenance(final_path)
    prov_ok = prov is not None and (prov.get("item"), prov.get("step"), prov.get("input_fp"), prov.get("config_fp"),
                                    prov.get("code_version")) == (item, step, input_fp, config_fp, code_version)
    if same_fp:
        recorded_path, recorded_digest, recorded_fast = row[3], row[4], bool(row[5])
        intact = digest_path(final_path, recorded_fast) == recorded_digest
        if intact and os.path.abspath(recorded_path) == os.path.abspath(final_path):
            return "done"
        if intact and prov_ok:
            # The registered path is gone or elsewhere, but these are the registered bytes: a moved run directory.
            store.record(item, step, input_fp, config_fp, code_version, final_path, recorded_fast)
            return "registered"
    if not same_fp and prov_ok and (validate is None or validate(final_path)):
        store.record(item, step, input_fp, config_fp, code_version, final_path, fast)
        return "registered"
    quarantine(final_path)
    store.invalidate(item, step)
    return "quarantined"
