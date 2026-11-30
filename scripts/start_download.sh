#!/bin/bash
# RealOmni-Open 子集下载：一键启动（在 Mac 终端运行）
#   bash ~/data/umi2robot/scripts/start_download.sh                     自动找名为 "RealOmni UMI data" 的 SSD 或文件夹，默认 100 GB
#   bash ~/data/umi2robot/scripts/start_download.sh --budget-gb 500     扩充到总共 500 GB，已下载的保留
#   bash ~/data/umi2robot/scripts/start_download.sh "<目标文件夹>" [选项]  指定文件夹
# 文件夹之后的选项原样传给 download_realomni.py。
# 做的事：找目标文件夹，建独立 Python 环境并装 huggingface_hub，检查 Hugging Face 登录与访问权限，
# 然后用 caffeinate 防休眠运行 download_realomni.py。日志写到本目录 realomni_download.log。
set -uo pipefail
TOOLS="$(cd "$(dirname "$0")" && pwd)"
LOG="$TOOLS/realomni_download.log"
VENV="$HOME/.venvs/realomni"
NAME="RealOmni UMI data"
SUB="RealOmni-Open_100GB"
EXPECT_USER="${HF_EXPECTED_USER:-有该数据集访问权限的账号}"
REPO="genrobot2025/10Kh-RealOmin-OpenData"

say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
say "==== 启动 ===="

# 1. 目标文件夹 ---------------------------------------------------------------
TARGET=""
if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ]; then TARGET="$1"; shift; fi   # 之后 "$@" 只剩要传给下载脚本的选项
if [ -z "$TARGET" ]; then
  found=()
  while IFS= read -r d; do found+=("$d"); done < <(find /Volumes -maxdepth 3 -type d -iname "$NAME" 2>/dev/null)
  if [ "${#found[@]}" -ne 1 ]; then
    say "没有唯一找到名为“${NAME}”的 SSD 或文件夹（找到 ${#found[@]} 个）。已接上的磁盘："
    ls /Volumes | tee -a "$LOG"
    [ "${#found[@]}" -gt 1 ] && printf '  %s\n' "${found[@]}" | tee -a "$LOG"
    say "请把目标文件夹拖进终端作为参数重跑：bash \"$0\" \"<文件夹>\""
    exit 1
  fi
  TARGET="${found[0]}"
  case "$TARGET" in
    /Volumes/*/*) ;;                                   # SSD 里的文件夹，直接用
    *) TARGET="$TARGET/$SUB"; mkdir -p "$TARGET" ;;    # 找到的是 SSD 本身，在里面建子文件夹
  esac
fi
[ -d "$TARGET" ] || { say "目标文件夹不存在：$TARGET"; exit 1; }
say "目标文件夹：$TARGET"
df -h "$TARGET" | tail -1 | tee -a "$LOG"

# 2. Python 环境 ---------------------------------------------------------------
PY=""
for c in python3 "$HOME/miniforge3/bin/python3" "$HOME/miniconda3/bin/python3" /opt/homebrew/bin/python3 /usr/local/bin/python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
[ -n "$PY" ] || PY="$(command -v python3 || true)"
[ -n "$PY" ] || { say "找不到 python3"; exit 1; }
if [ ! -x "$VENV/bin/python" ]; then
  say "创建独立环境 ${VENV}（$("$PY" --version 2>&1)）"
  "$PY" -m venv "$VENV" || { say "创建环境失败"; exit 1; }
fi
say "安装或更新 huggingface_hub"
"$VENV/bin/python" -m pip install -q -U pip huggingface_hub 2>&1 | tail -3 | tee -a "$LOG"
"$VENV/bin/python" -c "import huggingface_hub as h; print('huggingface_hub', h.__version__)" 2>&1 | tee -a "$LOG"

# 3. Hugging Face 登录与访问权限 ------------------------------------------------
check() {
  "$VENV/bin/python" - "$REPO" <<'PY'
import sys
from huggingface_hub import HfApi
api = HfApi()
try:
    name = api.whoami()["name"]
except Exception:
    print("NOLOGIN"); sys.exit()
try:
    if hasattr(api, "auth_check"):
        api.auth_check(sys.argv[1], repo_type="dataset")
    print("OK " + name)
except Exception as e:
    print("NOACCESS " + name + " " + type(e).__name__)
PY
}
st="$(check)"
if [ "${st%% *}" != "OK" ]; then
  case "$st" in
    NOLOGIN*)  say "本机还没有登录 Hugging Face。" ;;
    NOACCESS*) say "本机登录的账号（${st#NOACCESS }）没有该数据集的访问权限。" ;;
  esac
  say "请用账号 $EXPECT_USER 在浏览器打开 https://huggingface.co/settings/tokens 新建一个 Read 类型的 token，复制后粘贴到下面并回车（输入不显示）。"
  "$VENV/bin/python" - <<'PY' || { say "登录失败"; exit 1; }
from huggingface_hub import login
try:
    login(add_to_git_credential=False, skip_if_logged_in=False)
except TypeError:
    login(add_to_git_credential=False)
PY
  st="$(check)"
  [ "${st%% *}" = "OK" ] || { say "仍然无法访问数据集：$st"; exit 1; }
fi
say "Hugging Face 账号：${st#OK }，已有访问权限"

# 4. 下载 ----------------------------------------------------------------------
say "开始下载。窗口请保持打开，可随时 Ctrl-C，重跑本命令会续传。"
[ "$#" -gt 0 ] && say "参数：$*"
caffeinate -i "$VENV/bin/python" -u "$TOOLS/download_realomni.py" "$TARGET" "$@" 2>&1 | tee -a "$LOG"
say "==== 结束 ===="
