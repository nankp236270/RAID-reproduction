#!/usr/bin/env bash
# 查看后台任务状态。用法: scripts/check_run.sh <run_name> [tail行数]
# 输出: RUNNING / FINISHED(exit=N) / NOT_FOUND，并打印日志尾部与资源占用。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${1:?usage: $0 <run_name> [tail_lines]}"; N="${2:-30}"
OUT="$ROOT/logs/$NAME.out"; PIDF="$ROOT/logs/$NAME.pid"; EXITF="$ROOT/logs/$NAME.exit"
if [ -f "$EXITF" ]; then echo "STATUS: FINISHED exit=$(cat "$EXITF")";
elif [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "STATUS: RUNNING pid=$(cat "$PIDF") since $(ps -o lstart= -p "$(cat "$PIDF")")"
  echo "RESOURCES (整棵进程树):"; ps --forest -o pid,ni,%cpu,rss,etime,cmd -g "$(cat "$PIDF")" 2>/dev/null | head -8
else echo "STATUS: NOT_FOUND (没有 pid/exit 文件，或进程已不存在且未写退出码，可能被杀)"; fi
echo "--- 日志尾部 ($OUT) ---"; [ -f "$OUT" ] && tail -n "$N" "$OUT" || echo "(无日志)"
echo "--- 机器负载 ---"; uptime; free -g | sed -n '2p'; df -h "$ROOT" | tail -1
