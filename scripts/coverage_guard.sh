#!/bin/bash
# 08:00 guard: waits for the 06:00 chain, drops a last session that was fetched before
# its close (scripts/partial_bar_guard.py), rebuilds the scores if it did, and writes
# the morning's health record. All output -> runtime/paper/fresh_blind/coverage_guard.log
set -u
cd /home/shanhefu/QuantAgent
PY=AI_quant_venv/bin/python3
exec >> runtime/paper/fresh_blind/coverage_guard.log 2>&1

echo "=== coverage guard start $(date -Is) ==="
exec 9>runtime/paper/fresh_blind/.catchup_supervisor.lock
flock 9                                    # never while the chain writes the panel
echo "lock acquired $(date -Is)"

timeout 900 $PY scripts/partial_bar_guard.py
rc=$?
echo "partial-bar guard rc=$rc"
if [ $rc -eq 9 ]; then
  timeout 14400 $PY scripts/fresh_blind_daily.py --rescore
  echo "paper run rc=$?"
fi
$PY scripts/fresh_blind_healthcheck.py
echo "healthcheck rc=$?"

# A dropped session leaves a copy of the panel (~480 MB); keep the three newest.
ls -1t runtime/data/v7/silver/market_panel/market_panel.pre_*.parquet 2>/dev/null \
  | tail -n +4 | while read -r old; do
      echo "pruning stale panel backup: $(basename "$old")"; rm -f "$old"
  done
echo "=== coverage guard end $(date -Is) ==="
