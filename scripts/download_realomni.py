#!/usr/bin/env python3
"""RealOmni-Open 子集下载（简智 genrobot2025/10Kh-RealOmin-OpenData）

用法（Mac 终端）：
    caffeinate -i python3 download_realomni.py "/Volumes/你的SSD/目标文件夹"

可选参数：
    --budget-gb 100        总量，默认 100（十进制 GB）。目标文件夹已有清单时，给更大的值就是扩充：
                           已下载的文件全部保留，按任务均衡补到新总量，例如 --budget-gb 500
    --workers 4            并行下载数
    --chunks-per-task 6    每个任务最多抽几个分块目录作候选（每个分块约 1000 个 MCAP）
    --dry-run              只生成清单并打印分布，不下载
    --reselect             忽略已有清单，重新挑选

前提：已在数据集页面同意条款，并在本机登录 Hugging Face（同一账号）。

仓库结构（2026-10 核对）：顶层任务组 / 任务 / 编号分块目录 / *.mcap，单个 MCAP 约 58 MB。
共 6 个顶层文件夹、约 60 个任务、约 670 个分块目录、约 37 TB。

挑选方式：
    - 逐层列目录到任务一级，不全量列出 60 多万个文件。每个任务随机抽至多 3 个分块目录作候选。
    - 按任务均衡：任务按顶层文件夹交错排序，每轮每个任务取一个文件，直到达到预算。
      所以最先下载的约 1 GB 覆盖全部 6 个顶层文件夹，可作试验方案阶段 1 的样本，前 10 GB 对应阶段 2。
    - 总是包含 README.md 和 DAS_Gripper_V3.zip（TCP 变换要用夹爪 URDF）。
    - 固定在当前版本（commit），清单写入目标文件夹 realomni_manifest.csv。
    - 可随时 Ctrl-C 中断，重跑同一命令会沿用清单并跳过已完成的文件。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")   # 并行下载时不刷逐文件进度条

REPO = "genrobot2025/10Kh-RealOmin-OpenData"
ALWAYS = ("README.md", "DAS_Gripper_V3.zip")
MIN_DATA_BYTES = 1_000_000          # 小于 1 MB 的视为附带的小文件，不单独参与挑选
STAGE1_BYTES, STAGE2_BYTES = 1e9, 10e9
MANIFEST, INFO, FAILED = "realomni_manifest.csv", "realomni_manifest_info.json", "realomni_failed.txt"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fsize(e):
    lfs = getattr(e, "lfs", None)
    return int(lfs.size if lfs else e.size)


# ---------------------------------------------------------------- listing
def walk(api, revision, workers=8):
    """逐层列目录。返回 (根目录文件, {任务目录: [分块目录]}, 非分块目录里的文件)。纯数字名的目录视为分块目录，不往下列。"""
    from huggingface_hub.hf_api import RepoFolder
    root_files, tasks, loose = [], defaultdict(list), []
    level, n_dirs = [""], 0

    def ls(p):
        return p, list(api.list_repo_tree(REPO, path_in_repo=p or None, repo_type="dataset", revision=revision))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        while level:
            nxt = []
            for p, items in ex.map(ls, level):
                n_dirs += 1
                for e in items:
                    name = e.path.rsplit("/", 1)[-1]
                    if isinstance(e, RepoFolder):
                        (tasks[p].append(e.path) if name.isdigit() else nxt.append(e.path))
                    elif p == "":
                        root_files.append((e.path, fsize(e)))
                    else:
                        loose.append((e.path, fsize(e)))
            level = nxt
            log(f"已扫描 {n_dirs} 个目录，发现 {len(tasks)} 个任务")
    return root_files, dict(tasks), loose


def gather(api, revision, tasks, chunks_per_task, seed, workers=8):
    """每个任务随机抽至多 chunks_per_task 个分块目录，列出其中的文件。"""
    from huggingface_hub.hf_api import RepoFile
    rng = random.Random(seed)
    picks = []
    for t in sorted(tasks):
        ch = sorted(tasks[t])
        rng.shuffle(ch)
        picks += ch[:chunks_per_task]

    def ls(c):
        return [(e.path, fsize(e)) for e in api.list_repo_tree(REPO, path_in_repo=c, repo_type="dataset", revision=revision)
                if isinstance(e, RepoFile)]

    files = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, fl in enumerate(ex.map(ls, picks), 1):
            files += fl
            if i % 25 == 0 or i == len(picks):
                log(f"已列出 {i}/{len(picks)} 个分块目录，候选文件 {len(files)} 个")
    return files


# ---------------------------------------------------------------- selection
def task_of(path):
    """(顶层文件夹, 任务)。分块目录（纯数字）不算任务的一部分。"""
    parts = path.split("/")
    dirs = parts[1:-1]
    if dirs and dirs[-1].isdigit():
        dirs = dirs[:-1]
    return parts[0], "/".join(dirs)


def select(files, budget, seed=0):
    """files: [(path, size)] -> 有序清单 [(path, size)]，累计不超过 budget。

    任务按顶层文件夹交错排序，每轮每个任务取一个数据文件，同目录下的小文件随之带上。
    """
    rng = random.Random(seed)
    always = [f for f in files if f[0] in ALWAYS]
    tree = defaultdict(lambda: defaultdict(list))
    small_by_dir = defaultdict(list)
    for p, s in files:
        if p in ALWAYS or "/" not in p:
            continue
        if s < MIN_DATA_BYTES:
            small_by_dir[p.rsplit("/", 1)[0]].append((p, s))
            continue
        top, task = task_of(p)
        tree[top][task].append((p, s))

    per_top = {}
    for top in sorted(tree):
        names = sorted(tree[top])
        rng.shuffle(names)
        per_top[top] = names
        for t in names:
            group = sorted(tree[top][t])
            rng.shuffle(group)
            tree[top][t] = group
    seq = []                                   # 交错：A1 B1 C1 … A2 B2 …
    while any(per_top.values()):
        for top in sorted(per_top):
            if per_top[top]:
                seq.append((top, per_top[top].pop(0)))
    iters = [iter(tree[top][t]) for top, t in seq]

    order = list(always)
    total = sum(s for _, s in order)
    seen_dirs = set()
    active = list(range(len(iters)))
    while active and total < budget * 0.995:
        for i in list(active):
            picked = False
            for p, s in iters[i]:
                d = p.rsplit("/", 1)[0]
                extra = [] if d in seen_dirs else sorted(small_by_dir.get(d, []))
                add = s + sum(x for _, x in extra)
                if total + add <= budget:
                    order.append((p, s))
                    order.extend(extra)
                    seen_dirs.add(d)
                    total += add
                    picked = True
                    break
            if not picked:
                active.remove(i)
            if total >= budget * 0.995:
                break
    return order


def stage_of(cum_after):
    return 1 if cum_after <= STAGE1_BYTES else (2 if cum_after <= STAGE2_BYTES else 3)


def summarize(order):
    by_top = defaultdict(lambda: [0, 0, set()])
    for p, s in order:
        top, task = task_of(p) if "/" in p else ("(根目录)", "")
        by_top[top][0] += 1
        by_top[top][1] += s
        by_top[top][2].add(task)
    total = sum(s for _, s in order)
    log(f"清单共 {len(order)} 个文件，{total / 1e9:.1f} GB")
    for top in sorted(by_top):
        n, s, ts = by_top[top]
        print(f"    {top:<42s} {len(ts):>3d} 个任务 {n:>6d} 个文件 {s / 1e9:7.1f} GB")
    cum, n1, n2, tops1 = 0, 0, 0, set()
    for p, s in order:
        cum += s
        if cum <= STAGE1_BYTES:
            n1 += 1
            if "/" in p:
                tops1.add(p.split("/")[0])
        if cum <= STAGE2_BYTES:
            n2 += 1
    print(f"    阶段 1（前 1 GB）{n1} 个文件，覆盖 {len(tops1)} 个顶层文件夹。阶段 2（前 10 GB）{n2} 个文件", flush=True)


def write_manifest(target, order, revision, budget, seed):
    cum = 0
    with open(os.path.join(target, MANIFEST), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["order", "stage", "size_bytes", "path"])
        for i, (p, s) in enumerate(order, 1):
            cum += s
            w.writerow([i, 1 if p in ALWAYS else stage_of(cum), s, p])
    with open(os.path.join(target, INFO), "w", encoding="utf-8") as f:
        json.dump({"repo": REPO, "revision": revision, "budget_bytes": budget, "seed": seed,
                   "files": len(order), "total_bytes": sum(s for _, s in order),
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")}, f, ensure_ascii=False, indent=1)


def read_manifest(target):
    with open(os.path.join(target, INFO), encoding="utf-8") as f:
        info = json.load(f)
    with open(os.path.join(target, MANIFEST), encoding="utf-8") as f:
        order = [(r["path"], int(r["size_bytes"])) for r in csv.DictReader(f)]
    return info, order


# ---------------------------------------------------------------- download
def done_locally(target, path, size):
    lp = os.path.join(target, path)
    return os.path.isfile(lp) and os.path.getsize(lp) == size


def download_all(target, order, revision, workers):
    from huggingface_hub import hf_hub_download
    todo = [(p, s) for p, s in order if not done_locally(target, p, s)]
    total = sum(s for _, s in order)
    have = total - sum(s for _, s in todo)
    log(f"已完成 {len(order) - len(todo)} 个文件（{have / 1e9:.1f} GB），待下载 {len(todo)} 个（{(total - have) / 1e9:.1f} GB）")
    if not todo:
        return []

    need = sum(s for _, s in todo) * 1.03 + 2e9
    free = shutil.disk_usage(target).free
    if free < need:
        sys.exit(f"磁盘空间不足：需要约 {need / 1e9:.0f} GB，目标盘剩余 {free / 1e9:.0f} GB")

    lock, state, failed = threading.Lock(), {"n": len(order) - len(todo), "bytes": have}, []
    t0 = time.time()
    stop = threading.Event()

    def one(p, s):
        err = None
        for attempt in range(3):
            if stop.is_set():
                return p, s, RuntimeError("已停止")
            try:
                hf_hub_download(REPO, p, repo_type="dataset", revision=revision, local_dir=target)
                if not done_locally(target, p, s):
                    raise IOError("文件大小与清单不符")
                return p, s, None
            except Exception as e:  # noqa: BLE001
                if type(e).__name__ in ("GatedRepoError", "RepositoryNotFoundError"):
                    return p, s, e
                err = e
                time.sleep(5 * (attempt + 1))
        return p, s, err

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, p, s) for p, s in todo]
        for fut in as_completed(futs):
            p, s, err = fut.result()
            with lock:
                if err is None:
                    state["n"] += 1
                    state["bytes"] += s
                    el = max(time.time() - t0, 1)
                    rate = (state["bytes"] - have) / el
                    eta = (total - state["bytes"]) / rate / 60 if rate > 0 else 0
                    log(f"[{state['n']}/{len(order)}] {state['bytes'] / 1e9:6.1f}/{total / 1e9:.1f} GB "
                        f"{rate / 1e6:6.1f} MB/s 约剩 {eta:5.0f} 分钟  {p}")
                elif not stop.is_set():
                    failed.append((p, f"{type(err).__name__}: {err}"))
                    log(f"失败：{p}  {type(err).__name__}: {err}")
                    if type(err).__name__ in ("GatedRepoError", "RepositoryNotFoundError"):
                        log("没有访问权限：确认已在数据集页面同意条款，且本机登录的是同一个 Hugging Face 账号。")
                        stop.set()
                        for f in futs:
                            f.cancel()
    return failed


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="下载 RealOmni-Open 约 100 GB 子集")
    ap.add_argument("target", help="SSD 上已存在的目标文件夹")
    ap.add_argument("--budget-gb", type=float, default=100.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunks-per-task", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reselect", action="store_true")
    ap.add_argument("--list-file", help="离线测试用：本地 JSON 文件列表 [[path, size], ...]")
    a = ap.parse_args()

    target = os.path.abspath(os.path.expanduser(a.target))
    if not os.path.isdir(target):
        sys.exit(f"目标文件夹不存在：{target}\n请先在 SSD 上建好文件夹（或确认 SSD 已接上）。")
    budget = a.budget_gb * 1e9

    if a.list_file:                                  # 离线测试，不联网
        with open(a.list_file, encoding="utf-8") as f:
            files = [tuple(x) for x in json.load(f)]
        order = select(files, budget, a.seed)
        write_manifest(target, order, "offline-test", budget, a.seed)
        summarize(order)
        return

    try:
        from huggingface_hub import HfApi
    except ImportError:
        sys.exit("缺少 huggingface_hub：先运行 pip install -U huggingface_hub")

    have_manifest = all(os.path.exists(os.path.join(target, x)) for x in (MANIFEST, INFO))
    if have_manifest and not a.reselect:
        info, order = read_manifest(target)
        revision = info["revision"]
        cur = sum(s for _, s in order)
        if budget <= cur + 1e9:
            log(f"沿用已有清单（版本 {revision[:10]}，{len(order)} 个文件）")
        else:                                        # 扩充：已有文件全部保留，按任务均衡补到新预算
            log(f"已有清单 {len(order)} 个文件 {cur / 1e9:.1f} GB，扩充到 {budget / 1e9:.0f} GB，已有文件全部保留（版本 {revision[:10]}）")
            api = HfApi()
            try:
                root_files, tasks, loose = walk(api, revision)
                files = root_files + loose + gather(api, revision, tasks, a.chunks_per_task, a.seed)
            except Exception as e:  # noqa: BLE001
                sys.exit(f"无法读取仓库：{type(e).__name__}: {e}")
            have = {p for p, _ in order}
            extra = select([f for f in files if f[0] not in have], budget - cur, a.seed)
            order = order + extra
            write_manifest(target, order, revision, budget, a.seed)
            log(f"新增 {len(extra)} 个文件 {sum(s for _, s in extra) / 1e9:.1f} GB，清单已更新")
    else:
        api = HfApi()
        try:
            revision = api.dataset_info(REPO).sha
            log(f"仓库版本 {revision[:10]}，开始扫描目录")
            root_files, tasks, loose = walk(api, revision)
            files = root_files + loose + gather(api, revision, tasks, a.chunks_per_task, a.seed)
        except Exception as e:  # noqa: BLE001
            sys.exit(f"无法读取仓库：{type(e).__name__}: {e}\n"
                     "请确认已在数据集页面同意条款，并已在本机登录同一个 Hugging Face 账号。")
        order = select(files, budget, a.seed)
        write_manifest(target, order, revision, budget, a.seed)
        log(f"清单已写入 {os.path.join(target, MANIFEST)}")
    summarize(order)
    if a.dry_run:
        return

    failed = download_all(target, order, revision, a.workers)
    fp = os.path.join(target, FAILED)
    if failed:
        with open(fp, "w", encoding="utf-8") as f:
            f.writelines(f"{p}\t{e}\n" for p, e in failed)
        log(f"{len(failed)} 个文件失败，原因见 {fp}。重跑同一命令会自动补下。")
    else:
        if os.path.exists(fp):
            os.remove(fp)
        log("全部完成。")


if __name__ == "__main__":
    main()
