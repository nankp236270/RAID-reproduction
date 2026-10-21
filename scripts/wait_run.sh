#!/usr/bin/env bash
# 阻塞等待某个后台任务结束（供 Monitor/后台等待使用）。用法: scripts/wait_run.sh <run_name> [轮询秒数]
# 结束时打印退出码并以该退出码退出。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${1:?usage: $0 <run_name> [poll_sec]}"; P="${2:-300}"
EXITF="$ROOT/logs/$NAME.exit"; PIDF="$ROOT/logs/$NAME.pid"
while true; do
  if [ -f "$EXITF" ]; then C=$(cat "$EXITF"); echo "run '$NAME' finished, exit=$C"; exit "$C"; fi
  if ! { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }; then echo "run '$NAME' 进程消失且无退出码"; exit 97; fi
  sleep "$P"
done
