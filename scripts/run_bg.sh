#!/usr/bin/env bash
# 以"低优先级 + 限线程 + 可脱离会话"的方式启动一个长时间任务。
# 用法: scripts/run_bg.sh <run_name> <命令...>
# 效果:
#   - 日志写到 logs/<run_name>.out，PID 写到 logs/<run_name>.pid
#   - nice 15，OMP/MKL/TORCH 线程数 = $RAID_THREADS (默认 8)
#   - setsid + nohup，关闭终端/Claude 会话结束后进程仍然继续
#   - 结束后把退出码写到 logs/<run_name>.exit
set -euo pipefail
if [ $# -lt 2 ]; then echo "usage: $0 <run_name> <cmd...>"; exit 2; fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="$1"; shift
THREADS="${RAID_THREADS:-8}"
mkdir -p "$ROOT/logs"
OUT="$ROOT/logs/$NAME.out"; PIDF="$ROOT/logs/$NAME.pid"; EXITF="$ROOT/logs/$NAME.exit"
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "run '$NAME' 已在运行 (pid $(cat "$PIDF"))，拒绝重复启动"; exit 3
fi
rm -f "$EXITF"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" TORCH_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
# 如果存在虚拟环境则自动使用
if [ -x "$ROOT/.venv/bin/python" ]; then export PATH="$ROOT/.venv/bin:$PATH"; fi
echo "[run_bg] $(date '+%F %T') start '$NAME' threads=$THREADS cmd: $*" | tee -a "$OUT"
setsid nohup bash -c "cd '$ROOT' && nice -n 15 \"\$@\"; echo \$? > '$EXITF'" _ "$@" >> "$OUT" 2>&1 < /dev/null &
echo $! > "$PIDF"
echo "[run_bg] pid $(cat "$PIDF"), log: $OUT, exit code file: $EXITF"
