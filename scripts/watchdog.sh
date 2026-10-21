#!/usr/bin/env bash
# 后台看门狗：监视若干 run，出现下列任一情况即打印原因并退出（退出 = 通知执行者）。
#   1) run 结束（无论成功与否）；2) 进程消失但没有 .exit；3) 日志超过 STALL_MIN 分钟没更新；
#   4) loss.csv 出现 nan/inf；5) 可用内存 < 3 GB；6) 磁盘可用 < 8 GB；7) 每 epoch 耗时比首个 epoch 的中位数慢 2 倍以上（需 >=3 个 epoch）
# 用法: scripts/watchdog.sh <run_name>[:<run_dir>] ... ；环境变量 STALL_MIN(默认30) POLL_SEC(默认300)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STALL_MIN="${STALL_MIN:-30}"; POLL="${POLL_SEC:-300}"
while true; do
  for spec in "$@"; do
    name="${spec%%:*}"; dir="${spec#*:}"; [ "$dir" = "$spec" ] && dir=""
    out="$ROOT/logs/$name.out"; pidf="$ROOT/logs/$name.pid"; exitf="$ROOT/logs/$name.exit"
    if [ -f "$exitf" ]; then echo "WATCHDOG: $name 已结束 exit=$(cat "$exitf")"; exit 0; fi
    if [ -f "$pidf" ] && ! kill -0 "$(cat "$pidf")" 2>/dev/null; then echo "WATCHDOG: $name 进程消失且无 .exit（被杀或崩溃）"; exit 1; fi
    if [ -f "$out" ]; then
      age=$(( ( $(date +%s) - $(stat -c %Y "$out") ) / 60 ))
      [ "$age" -ge "$STALL_MIN" ] && { echo "WATCHDOG: $name 日志 ${age} 分钟无更新（疑似卡死）"; exit 2; }
    fi
    if [ -n "$dir" ] && [ -f "$ROOT/$dir/loss.csv" ]; then
      tail -n +2 "$ROOT/$dir/loss.csv" | grep -qiE "nan|inf" && { echo "WATCHDOG: $name loss.csv 出现 nan/inf"; exit 3; }
      python3 - "$ROOT/$dir/loss.csv" <<'PY' || { echo "WATCHDOG: $name 每 epoch 耗时明显变慢"; exit 7; }
import csv,sys,statistics
r=[float(x["seconds"]) for x in csv.DictReader(open(sys.argv[1]))]
sys.exit(1 if len(r)>=4 and r[-1]>2*statistics.median(r[:3]) else 0)
PY
    fi
  done
  mem=$(free -g | awk '/Mem/{print $7}'); [ "$mem" -lt 3 ] && { echo "WATCHDOG: 可用内存仅 ${mem}GB"; exit 4; }
  disk=$(df -BG "$ROOT" | awk 'NR==2{gsub("G","",$4);print $4}'); [ "$disk" -lt 8 ] && { echo "WATCHDOG: 磁盘可用仅 ${disk}GB"; exit 5; }
  sleep "$POLL"
done
