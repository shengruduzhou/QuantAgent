#!/bin/bash
# 06:00 chain: dated evidence, prices, hole repair, scores, paper run, health record.
#
# The vendor allows 10 requests a minute, so one pass over ~3,600 names takes hours.
# catchup_panel_chunked.py keeps what it fetched and resumes; this script re-enters it
# until the panel reaches the latest published close (recomputed every iteration), at
# most MAX_ITERS times, each with its own time limit.
# All output -> runtime/paper/fresh_blind/catchup_supervisor.log
set -u
cd /home/shanhefu/QuantAgent
PY=AI_quant_venv/bin/python3
LOG=runtime/paper/fresh_blind/catchup_supervisor.log
MAX_ITERS=${MAX_ITERS:-8}
ITER_TIMEOUT=${ITER_TIMEOUT:-10800}
exec >> "$LOG" 2>&1

# single-instance lock: concurrent catch-ups would race on _staging_catchup/
LOCK=runtime/paper/fresh_blind/.catchup_supervisor.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "=== catchup supervisor SKIP $(date -Is): another instance holds the lock ==="
  exit 0
fi

echo "=== catchup supervisor start $(date -Is) (max_iters=$MAX_ITERS timeout=${ITER_TIMEOUT}s) ==="

# Dated evidence from the exchanges, read by the catch-up, the hole repair, the
# runner and the healthcheck. None of it uses the TickFlow quota. A failed refresh
# keeps the previous files; the healthcheck reports it from the manifests.
refresh_evidence() {
  timeout 1800 $PY scripts/u0_pit_intervals.py "$@" --allow-network >> "$EVIDENCE_LOG" 2>&1
  local rc=$?
  echo "evidence refresh $1 rc=$rc"
  [ $rc -eq 0 ] || echo "evidence refresh $1 FAILED (see $EVIDENCE_LOG) -- what was not read stays as it was"
}
EVIDENCE_LOG=runtime/paper/fresh_blind/evidence_refresh.log
echo "=== $(date -Is) ===" >> "$EVIDENCE_LOG"
refresh_evidence calendar          # first: the ST register below reads it

# Dated ST evidence (ENG_ST30). catchup_panel_chunked.py reads the published
# table by default; a failed refresh keeps the previous one, whose as-of date
# then makes the catch-up refuse sessions it does not cover. The register needs
# www.szse.cn, which at times refuses this machine (2026-12-23): while a source
# does not answer (rc 75), ask again every half hour. cninfo refuses too, since
# 2026-12-30, with an answer (rc 77): that is not asked again before the next day,
# and the backup below needs cninfo as well. The last attempt must have
# ended by ST_DEADLINE: one day's fetch takes ~7 h and has to finish before 16:30.
ST_LOG=runtime/data/u0/pit/_st_announcements/refresh.log
ST_RETRY_WAIT=${ST_RETRY_WAIT:-1800}
ST_DEADLINE=${ST_DEADLINE:-9000}   # seconds after the start of this script
ST_ATTEMPT_MIN=600                 # a normal refresh takes ~7 minutes
# ENG_ST33, off unless configs/st_sz_backup.json turns it on: if the Shenzhen register stays
# silent, one last attempt may use the forward register, for at most ten sessions. Its
# time is taken from the ordinary attempts, so that it too ends by ST_DEADLINE.
unset ST_SZ_BACKUP                 # only that last attempt may carry it
ST_BACKUP_TIME=0
# ENG_ST36, off unless configs/st_two_lists.json turns it on: after the last attempt the state
# comes from the two name lists of each session. It asks no site, and ENG_ST33 is then not used.
TWO_LISTS=0
if $PY scripts/u0_st_two_lists.py enabled; then
  TWO_LISTS=1
else
  $PY scripts/u0_st_sz_backup.py enabled && ST_BACKUP_TIME=1500
fi
ST_LAST=$((ST_DEADLINE - ST_BACKUP_TIME))
while :; do
  timeout $((ST_LAST - SECONDS)) bash scripts/u0_st_register_refresh.sh >> "$ST_LOG" 2>&1
  rc=$?
  [ $rc -eq 0 ] && break
  if [ $rc -ne 75 ] || [ $((SECONDS + ST_RETRY_WAIT + ST_ATTEMPT_MIN)) -gt "$ST_LAST" ]; then
    echo "ST register refresh FAILED rc=$rc (see $ST_LOG) -- continuing with the last published table"
    break
  fi
  echo "ST register refresh: a source did not answer $(date -Is) (see $ST_LOG) -- asking again in ${ST_RETRY_WAIT}s"
  sleep "$ST_RETRY_WAIT" 9>&-       # or the sleep would keep the lock of a run that was killed
done
if [ $rc -eq 75 ] && [ "$ST_BACKUP_TIME" -gt 0 ]; then
  ST_SZ_BACKUP=1 timeout $((ST_DEADLINE - SECONDS)) bash scripts/u0_st_register_refresh.sh >> "$ST_LOG" 2>&1
  echo "ST register refresh, backup allowed: rc=$? (see $ST_LOG)"
fi
if [ "$TWO_LISTS" = 1 ] && { [ $rc -eq 75 ] || [ $rc -eq 77 ]; }; then     # refused or not answered, nothing else
  timeout 600 $PY scripts/u0_st_two_lists.py publish >> "$ST_LOG" 2>&1
  echo "ST state from two name lists: rc=$? (see $ST_LOG)"
fi

refresh_evidence delistings
refresh_evidence halts --start 2026-04-01 --max-minutes 20

# The target is the newest published session of the local calendar refreshed above
# (one rule, in quantagent.data.ashare.calendar_notices). A calendar that ends
# before today stops the chain: guessing weekdays would fetch for hours for a
# holiday, and the vendor calendar has no rows for a new year until it begins.
read_target() {
  local out
  # last line only: an imported library may print to stdout first
  if out=$($PY scripts/catchup_panel_chunked.py --print-target); then
    read -r pmax target state <<< "${out##*$'\n'}"
  else
    state=""
  fi
  if [ "$state" != CURRENT ] && [ "$state" != BEHIND ]; then
    echo "TARGET_UNKNOWN -- no newest session to catch up to (calendar expired or unreadable; got: '$out')"
    echo "=== catchup supervisor ABORT $(date -Is) ==="
    exit 6
  fi
}

for i in $(seq 1 "$MAX_ITERS"); do
  read_target
  echo "--- iter $i $(date -Is): panel_max=$pmax target=$target state=$state"
  if [ "$state" = "CURRENT" ]; then
    echo "panel is current -> catch-up converged"
    break
  fi
  timeout "$ITER_TIMEOUT" $PY scripts/catchup_panel_chunked.py
  rc=$?
  echo "iter $i catchup rc=$rc $(date -Is)"
  # rc=75: fetch incomplete (some seed symbols failed); panel NOT written,
  # staging kept -> next iteration retries only the failed symbols.
  if [ $rc -eq 75 ]; then
    echo "FETCH_INCOMPLETE rc=75 -- retrying failed symbols next iteration"
    sleep $((60 * i))   # escalating back-off lets vendor throttling clear
    continue
  fi
  if [ $rc -ne 0 ] && [ $rc -ne 124 ]; then
    echo "CATCHUP_HARD_ERROR rc=$rc (not a timeout) -- stopping, staging preserved"
    echo "=== catchup supervisor ABORT $(date -Is) ==="
    exit 3
  fi
  # rc=124 (timeout) is EXPECTED and benign: staging persists, next iter resumes
done

read_target
echo "--- post-loop $(date -Is): panel_max=$pmax target=$target state=$state"
if [ "$state" != "CURRENT" ]; then
  echo "NOT_CONVERGED after $MAX_ITERS iters (panel_max=$pmax target=$target)"
  echo "last FETCH_INCOMPLETE report (unfetched symbols block the merge; fix or register an evidenced exclusion):"
  grep FETCH_INCOMPLETE_RETRY "$LOG" | tail -1
  echo "=== catchup supervisor end-incomplete $(date -Is) ==="
  exit 4
fi

# Holes inside the window: the catch-up only appends after the panel's last date.
# Before the rescore, so scores and books see the added bars.
echo "--- hole repair $(date -Is)"
timeout 3600 $PY scripts/repair_panel_holes.py --allow-network --apply
echo "hole repair rc=$?"

# Added bars change the scores of earlier sessions, so the window is scored again.
echo "--- rescore and paper run $(date -Is)"
timeout 14400 $PY scripts/fresh_blind_daily.py --rescore
echo "paper run rc=$?"
$PY scripts/fresh_blind_healthcheck.py
echo "healthcheck rc=$?"
echo "=== catchup supervisor end $(date -Is) ==="
