#!/usr/bin/env bash
# bash scripts/ui_round/sealed.sh start <scratch folder> [port] | stop [port]
#
# The workstation of this checkout on 127.0.0.1:<port> (default 8151) for testers. It shows the real runtime, but every
# write (feedback, paper orders, jobs, locks) lands in <scratch folder>. Without that seal it does not start.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNTIME="$(realpath "${QUANTAGENT_HOME:-$ROOT/runtime}")"
PYTHON="${PYTHON:-python3}"
stop() {
  local pid
  for pid in $(pgrep -f "services.quant_api --runtime $RUNTIME --port $1" || true); do
    if [ "$(readlink "/proc/$pid/cwd")" = "$ROOT" ]; then kill "$pid"; fi
  done
}
case "${1:-}" in
  start)
    layer="$(realpath -m "$2")"; port="${3:-8151}"
    mkdir -p "$layer/changes" "$layer/work"
    stop "$port"; sleep 0.5
    sectors="$RUNTIME/data/v7/silver/sector_map/sector_map.parquet" # what scripts/run_quant_ui.sh gives the paper account
    if [ -f "$sectors" ]; then export QUANTAGENT_PAPER_SECTOR_MAP="${QUANTAGENT_PAPER_SECTOR_MAP:-$sectors}"; fi
    export ROOT RUNTIME PYTHON layer port PYTHONPATH="$ROOT/src:$ROOT"
    setsid unshare --user --map-root-user --mount bash -ec '
      mount -t overlay overlay -o "lowerdir=$RUNTIME,upperdir=$layer/changes,workdir=$layer/work" "$RUNTIME"
      cd "$ROOT"; exec "$PYTHON" -m services.quant_api --runtime "$RUNTIME" --port "$port"' > "$layer/server.log" 2>&1 < /dev/null &
    for _ in $(seq 60); do
      if curl -s -o /dev/null "http://127.0.0.1:$port/health"; then echo "http://127.0.0.1:$port, writes go to $layer/changes"; exit 0; fi
      sleep 0.5
    done
    tail -5 "$layer/server.log"; exit 1 ;;
  stop) stop "${2:-8151}" ;;
  *) sed -n '2,5p' "$0"; exit 2 ;;
esac
