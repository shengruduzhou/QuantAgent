#!/usr/bin/env bash
# bash scripts/ui_round/sealed.sh start <scratch folder> [port] | stop <scratch folder>
#
# The workstation of this checkout on 127.0.0.1:<port> (default 8151) for testers. It shows the real runtime, but every
# write (feedback, paper orders, jobs, locks) lands in <scratch folder>. Without that seal it does not start.
# The folder also holds the process id: `stop` ends that one server and no other, and says so when there is none.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNTIME="$(realpath "${QUANTAGENT_HOME:-$ROOT/runtime}")"
PYTHON="${PYTHON:-python3}"
if [ $# -lt 2 ] || [[ "$1" != start && "$1" != stop ]]; then sed -n '2,6p' "$0"; exit 2; fi
layer="$(realpath -m "$2")"
stop() {
  local pid
  pid="$(cat "$layer/server.pid" 2>/dev/null)" || return 1
  rm "$layer/server.pid"
  grep -qa "services.quant_api" "/proc/$pid/cmdline" 2>/dev/null || return 1 # ended, or the number is another program's by now
  kill "$pid"
  for _ in $(seq 100); do [ -d "/proc/$pid" ] || break; sleep 0.1; done
  echo "stopped process $pid"
}
if [ "$1" = stop ]; then
  stop || { echo "nothing to stop: no server runs from $layer"; exit 1; }
  exit 0
fi
port="${3:-8151}"
stop || true
if curl -s -o /dev/null "http://127.0.0.1:$port"; then echo "port $port is taken; stop that server or name another port"; exit 1; fi
mkdir -p "$layer/changes" "$layer/work"
sectors="$RUNTIME/data/v7/silver/sector_map/sector_map.parquet" # what scripts/run_quant_ui.sh gives the paper account
if [ -f "$sectors" ]; then export QUANTAGENT_PAPER_SECTOR_MAP="${QUANTAGENT_PAPER_SECTOR_MAP:-$sectors}"; fi
export ROOT RUNTIME PYTHON layer port PYTHONPATH="$ROOT/src:$ROOT"
setsid unshare --user --map-root-user --mount bash -ec '
  echo $$ > "$layer/server.pid"
  mount -t overlay overlay -o "lowerdir=$RUNTIME,upperdir=$layer/changes,workdir=$layer/work" "$RUNTIME"
  cd "$ROOT"; exec "$PYTHON" -m services.quant_api --runtime "$RUNTIME" --port "$port"' > "$layer/server.log" 2>&1 < /dev/null &
for _ in $(seq 60); do
  sleep 0.5
  if curl -s -o /dev/null "http://127.0.0.1:$port/health"; then echo "http://127.0.0.1:$port, writes go to $layer/changes"; exit 0; fi
  if [ ! -d "/proc/$(cat "$layer/server.pid" 2>/dev/null)" ]; then break; fi # it has given up
done
tail -5 "$layer/server.log"; exit 1
