#!/bin/bash
# Daily refresh of the risk-warning (ST) evidence that the fresh-window catch-up
# reads: runtime/data/u0/pit/st_pit_evidence.parquet.
#
#   SZSE      exchange short-name register (ENG_ST30 publish, unchanged).
#   SSE/BSE   ENG_ST31 forward-anchored register: a new TickFlow full-universe
#             name snapshot (anchor), cninfo announcements and per-company dated
#             short names. Rows are written only if the one-shot validation
#             passed AND today's SZSE monitor holds (ENG_ST31 §6–§7).
#
# Only month windows still open when last fetched are fetched again. A failed
# snapshot or name fetch is tolerated (the register runs on what it has); a
# failed crawl or publish aborts and leaves the previous table in place, whose
# as-of date then stops short of new sessions, so the catch-up fails closed.
# Exit 75: one of the four steps that ask a site failed; asking again later can
# help. Exit 77: cninfo refuses this machine (HTTP 403, 429, 555), and was asked once;
# asking again today would only make that last longer, and the supervisor does not.
# A failed build or publish will not go away by itself.
# Every request passes quantagent.data.ashare.cninfo_door, where this chain has a count of
# its own and goes before every other program of this machine.
# cninfo's refusal is not www.szse.cn's: an attempt that ends at cninfo still asks Shenzhen for
# its register (ENG_ST36 §3.3), one download, not again that day once it is stored. It is only
# stored; the exit code stays cninfo's.
# Whatever ends this script short of a kill -9, the log says so and with which code.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-AI_quant_venv/bin/python3}
C=runtime/data/u0/pit/_st_announcements
END=$(TZ=Asia/Shanghai date +%F)
echo "=== ST register refresh start $(date -Is) end=$END ==="
export CNINFO_CALLER=morning
finished=0
trap 'rc=$?; [ $finished = 1 ] || echo "=== ST register refresh stopped $(date -Is) rc=$rc ==="' EXIT
trap 'exit 143' TERM               # how `timeout` ends an attempt; without it the line above shows a wrong code
ask_cninfo() {
  local rc=0
  $PY scripts/u0_st_announcements.py "$@" || rc=$?
  [ $rc -eq 0 ] && return
  # --foreground: what ends this script must end the download too
  timeout --foreground 300 $PY scripts/u0_st_announcements.py refresh-szse --alone --cache "$C" \
      || echo "WARN: the Shenzhen register was not read either"
  [ $rc -eq 77 ] && exit 77
  exit 75
}
# First: a day's name list cannot be fetched later, whatever the other sites answer.
# The 06:00 job starts at 05:00 in China; every list so far was taken after 05:00:45,
# and nobody knows whether an earlier one already holds that day's new listings.
while [ "$(TZ=Asia/Shanghai date +%H%M)" = 0500 ]; do sleep 5; done
# Up to three tries a minute apart; none is begun again from 05:59 on, as a list taken at
# 06:00 or later no longer speaks for the session before it (ENG_ST36 §3.1).
for try in 1 2 3; do
  $PY scripts/u0_st_forward.py snapshot && break
  clock=$(TZ=Asia/Shanghai date +%H%M)
  if [ $try = 3 ] || [[ $clock < 0500 ]] || [[ $clock > 0558 ]]; then
    echo "WARN: instrument snapshot failed after $try tries; no new anchor today"
    break
  fi
  sleep 60
done
# Backup rows (ENG_ST33) are in force for one day only: they leave the table here, whatever
# happens below, and come back if `publish` finds every condition to hold today as well.
$PY scripts/u0_st_sz_backup.py begin || echo "WARN: ST backup: begin failed; publish will refuse"
ask_cninfo crawl --cache "$C" --end "$END"
ask_cninfo keyword-crawl --cache "$C" --end "$END"
ask_cninfo pdf --cache "$C"
backup=0
if ! $PY scripts/u0_st_announcements.py refresh-szse --cache "$C"; then
    # ENG_ST33: only on the supervisor's last attempt, and only while switched on
    [ "${ST_SZ_BACKUP:-0}" = 1 ] || exit 75
    backup=1
fi
$PY scripts/u0_st_announcements.py build --cache "$C"
$PY scripts/u0_st_forward.py company-names --mode production \
    || echo "WARN: some company name lists failed; older lists are used"
if [ $backup = 1 ]; then
    $PY scripts/u0_st_sz_backup.py publish     # a refused condition leaves the table as it was
else
    $PY scripts/u0_st_forward.py publish
    $PY scripts/u0_st_sz_backup.py reconcile \
        || echo "WARN: backup rows were not compared with the register; see the health record"
fi
finished=1
echo "=== ST register refresh end $(date -Is) ==="
