# ENG_ST33 — time-limited backup for the Shenzhen ST register: PRE-REGISTRATION

Status: PRE-REGISTERED 2026-12-24 (JST), committed before any backup row is computed
or compared. Switched off. Turning it on needs both audits and the owner's decision
(EXPERIMENT_LEDGER D-F6). Rules, windows and thresholds do not change after a result is seen.

## 1. Why

Shenzhen's dated ST evidence is the short-name register of www.szse.cn. Shanghai and
Beijing use the forward register of ENG_ST31, published only while its daily comparison
with the Shenzhen register holds. One site that does not answer therefore stops new
prices for every market: www.szse.cn has refused this machine since the night of
2026-12-22, and the last read is from 2026-12-22 05:00 China time.

ENG_ST31 already computes the same forward register for Shenzhen every day. This study
asks whether those rows may stand in for the register for a few sessions.

## 2. What was known before this commit

* ENG_ST31's results: 235,036 validated Shenzhen rows without an error, 19 of 19
  changes on the day; and the published manifest of 2026-12-22: 290,298 rows from
  2026-07-27 to 2026-12-21, 0 wrong, 0 UNKNOWN. **That comparison uses everything known
  at the end.** So the replay of §5 is new only in what it withholds: each row is
  computed from what was available the morning after its session.
* Name lists exist from 2026-11-24 23:14, one each weekday morning at 05:00 until
  2026-12-22, then one at 16:06 on 2026-12-23. No list was taken on the morning of
  2026-12-23. I knew this when I wrote condition 2 of §3.
* File sizes of the 22 stored register reads (some grew between 2026-11-27 and
  2026-12-22). No content of a read, and no backup row, was looked at.

## 3. Rule

**Last complete read** = the newest stored register read, provided it still contains
every name change of the read before it. It settles sessions up to its own day if taken
at or after 09:25 China time, otherwise up to the session before. Later sessions are
the **interruption**, counted 1, 2, ….

While the register cannot be read, the row of a Shenzhen security for a session of the
interruption may come from the ENG_ST31 forward register (its code unchanged), if **all**
of these hold. Otherwise nothing is published and the table of the last complete read
stays in force, so the catch-up refuses new sessions as it does today.

1. **Limit.** Session number ≤ **N = 10**, and the session is not after **2027-03-31**.
2. **Name list.** A full name list was taken on the day of the run, after the pre-open
   (09:25) of the last session to be published. A security missing from it gets no row.
3. **Announcements.** Every cninfo query (category and three keywords, three
   exchanges) for the months from the last settled session to the day of the run is
   marked complete and was read that day, or after its month had closed. The text of
   every risk-warning notice published since then was fetched without an error.
4. **Agreement at the start.** On all sessions from 2026-07-27 to the last settled one,
   no Shenzhen row of the forward register contradicts the last complete read, and every
   change that read already lists for a later session appears in the backup rows.
5. **No second thoughts.** Today's computation reproduces every backup row published
   earlier in this interruption. Rows published once are kept as published.
6. **Not ended** (see below).

UNKNOWN rows of ENG_ST31 stay without evidence. The backup adds no security that the
register did not cover. Company name lists are used as in ENG_ST31, where a failed
fetch is tolerated; condition 2 observes every security anyway.

**Provenance.** Backup rows carry their own `source` and the `evidence_id`
`sz_backup_ENG_ST33`; each is also kept in a journal with the time of publication, the
name list and the register read it relies on. The manifest and the health record say
that the backup is in use, and for how many sessions.

**Shanghai and Beijing.** ENG_ST31 §7 compares with "that day's register", which does
not exist during an interruption. Their rows may be published for the same sessions
under the same six conditions; the comparison up to the last complete read stands in for
the daily one. After session N all three exchanges stop. This departs from ENG_ST31 §7
only while the backup is in use. On the day the register answers, §7 applies unchanged.

**When the register answers again.** The evidence table is built from the register
alone, as always. Every journal row is compared with it.
* No difference: the journal is closed. A later interruption counts from its own read.
* Any difference: it is listed (security, session, both states), the backup has
  **ended**, and it stays unusable until a new registration replaces this one. Panel
  rows already written with the wrong state are corrected by one listed command, and the
  health record is FAIL until they are.

## 4. Why N = 10

* **Need.** Two trading weeks: one to notice and decide, one to arrange another source.
  A shorter limit would stop the chain again before anybody could act.
* **Harm.** No comparison is possible meanwhile, so a wrong row stays for up to N
  sessions. Since 2026-07-06 a wrong ST state no longer changes a price limit; it changes
  which stocks a book may pick or buy. Ten sessions are about 7% of the window so far.
* **Evidence.** If S replayed sessions show no wrong change, the rate of wrong changes
  is below 3/S per session (95%). An interruption of n sessions then expects at most
  3n/S of them. I accept 0.5, so n ≤ S/6. With the roughly 100 sessions since 2026-07-27
  this allows about 17, which leaves room above 10.
* **Season.** Most warnings start with annual reports in late April. The replay covers
  July to December only, so the registration ends on 2027-03-31. Extending it needs a
  dated amendment with a new replay.

The measurement can lower N to ⌊S/6⌋; it cannot raise it.

## 5. Measurement on stored data

* **Replays.** For every session d from 2026-07-27 on, the register is taken as read
  completely for d and unreadable afterwards. The backup rows for the next N sessions
  are compared with the last stored read (2026-12-22, settled to 2026-12-21).
* **What was known.** The row of session s uses announcements and dated names published
  up to s, and name lists taken before 09:25 of the next session. Notices dated on the
  next session's day were mostly visible at 05:00 too; adding them is a reported variant.
* **Two parts.** From s = 2026-11-24 on a name list exists after every session: this is
  the rule as it would run. Before that there is none, so condition 2 fails and the
  rule would not have run. Those sessions test the announcements alone and are reported
  separately.

Rows of different d for the same s are the same computation. Counts are therefore given
for distinct rows and distinct sessions, as well as for replays.

**Acceptance (all must hold, over both parts):**

| id | condition |
|----|-----------|
| B1 | no backup row contradicts the register |
| B2 | at most 0.5% of the register's rows have no backup row |
| B3 | every register change in a replayed session appears on that session, or the row is UNKNOWN |
| B4 | condition 5 of §3 holds in every replay: no row is withdrawn by a later run |

If one fails, the backup is not offered to the owner and this file records why.

**Also reported, without a threshold:** changes per part and how many were caught on
the day; the longest interruption without an error; S/6 for both parts and for the
name-list part alone; the wrong rows if the last known state were simply carried on (what
the method has to beat); the result with all Shenzhen notices removed, to see whether the
name list alone turns a missed notice into UNKNOWN rather than a wrong row; for each
change, the first name list and the first stored register read that show it; whether a
stored read ever lost a change of the read before.

## 6. Limits stated now

* If a notice is missing and the vendor's list is late by a session or more, the row is
  wrong and nothing shows it until the register answers.
* Notices that cninfo adds later with an earlier date cannot be seen in the replay: the
  crawl keeps only the last version of a month.
* One UNKNOWN row of a security the catch-up needs still stops the whole market, by the
  existing coverage check. This study does not relax that check.

## Amendment A1 — 2026-12-24, with the code and before any measurement

1. **Correcting the panel.** The listed command writes a corrected copy of the panel and
   refuses the live path; putting it in place is a manual step after review, as for the
   earlier ST correction.
2. **When the backup is asked.** Only after the 06:00 job has used up its attempts to read
   the register (one every half hour), in one last attempt that asks the register again.
3. **Which companies' names the replay may use.** Company name lists are stored for every
   company that became relevant by December. For the row of session s only those of the
   companies ENG_ST31 would have selected with the information of s are used.

## Amendment A2 — 2026-12-24, after the result below was seen

Clarifies what the code does; no replayed row depends on it.

1. **Complete read.** A read must contain the changes of **every** earlier stored read, not
   only of the one before. Otherwise two equally incomplete reads in a row would pass.
2. **Shanghai and Beijing.** Conditions 1–4 and 6 are checked once for the run. Condition 5
   and the "missing from the list" rule are checked on Shenzhen rows only; Shanghai and
   Beijing rows are what ENG_ST31 computes.

## Amendment A3 — 2026-12-24, after both audits and before any use

Every point makes the rule stricter. **Point 2 of A2 is withdrawn**: it had loosened §3 for
Shanghai and Beijing after the result was seen. Where A3 and §3 differ, A3 holds.

1. **Name lists decide with (condition 2, all exchanges).** A new row needs the name lists to
   show its state, both for its own session and for the last session of the run. The lists of a
   session are all those taken from its 09:25 to the next session's 09:25; if there are none,
   the first list after it. A security that one of them lacks, names blank or shows otherwise
   gets no row, and neither does an UNKNOWN last state. Before, a list that said "ST" did not
   stop a row "not ST": the forward register accepts a list that fits the next session.
2. **Shanghai and Beijing.** Condition 5 and point 1 hold for all three exchanges, and every
   row goes into the journal. Two further checks: the spans that the table of the last
   complete read holds for them are computed again today, and ENG_ST31's status at that read
   was PUBLISHED and its §7 checks hold today up to the last settled session.
3. **What is in force.** The rows are added to a kept copy of the table of the last complete
   read. Each refresh first puts that table back, so backup rows are in force only on a day
   on which every condition was found to hold. After a refusal, a kill or a failed crawl the
   table of the last complete read is in force.
4. **Announcements (condition 3)** are checked for every month from July 2026 on. Refused is:
   a stored answer without a count (the crawl calls an empty answer complete); a month in
   which every query says there are none; a month that lacks a notice an earlier run had
   stored, even if the count is the same; and a day on which no record of the earlier
   notices was made.
5. **Comparison.** Shenzhen rows are compared with the register. Shanghai and Beijing have no
   register: their rows are compared with what ENG_ST31 publishes on the day the Shenzhen
   register answers. That is the same method with later information. It finds late notices
   and contradicting names, not an error the method keeps making. A row for which it gives no
   state, or that it withholds, stays uncompared. While a settled row is uncompared, the
   backup publishes nothing and the health record is FAIL. A difference on any exchange ends
   the backup.
6. **Time.** The last attempt ends by the same deadline as the ordinary ones (1,500 s are
   reserved for it).

## Amendment A4 — 2026-12-24, after a dry run of A3, before any use and before its code

1. **Evening captures are evidence of their session.** Since 2026-12-22 the evening price capture
   (ENG_EOD4, `scripts/u0_eod_snapshot.py`, another vendor than the name lists) keeps the short name of
   every listed security as shown after the close, with a quote time of that day. A published
   capture whose files match their hashes counts for the securities it names, on all exchanges. A
   name that is blank or shows another state than the computed one: no row.
   * The session has name lists of its own: they and the capture must all agree. Stricter than A3.
   * It has none: for the securities the capture names, the capture decides instead of the first
     later list. An observation of the session itself replaces one of a later session.
   * Securities the capture does not name are judged as in A3.
   A damaged publication refuses the run. The full name list from the day of the run
   (condition 2) is required as before; a capture never replaces it.
2. **What I knew when writing this.** A3 withholds one row the catch-up needs, 603360.SH on 2026-12-22,
   because no list was taken on the morning of 2026-12-23. The capture of 12-22 (23:40 China
   time) shows it as 百傲化学, halted; that of 12-23 shows ST百傲. So this amendment releases that row.
   The error A3 was written for (a late notice, while the next morning's list already says ST)
   stays closed: a capture or list that shows ST still stops a row "not ST".
3. **What it does not prove.** Two captures exist so far, with one change between them. When the
   vendor switches a name before midnight, or late, the row is withheld, not wrong.

## Result — 2026-12-24 (code commit 07d7617)

Register read of 2026-12-22, settled to 2026-12-21; 2,894 Shenzhen securities.
Files: `runtime/archives/audits/cycle33/sz_fallback/replay_{rule,variants}/replay.json`.

| | sessions | rows | wrong | no row | changes | on the day |
|---|---|---|---|---|---|---|
| all | 100 | 289,400 | 0 | 3 | 25 | 25 |
| with a name list (the rule as it would run) | 20 | 57,880 | 0 | 3 | 9 | 9 |
| without (announcements alone; the rule would refuse) | 80 | 231,520 | 0 | 0 | 16 | 16 |

* **B1–B4 hold.** 99 interruptions were replayed, 90 of them ten sessions long. None shows a
  wrong row, a contradiction at its start or a withdrawn row.
* **N stays 10.** S/6 is 16 for all sessions. For the 20 sessions with a name list alone it
  is **3**. The longest stretch without an error is the whole replay: 100 sessions, 20 with a list.
* **Notices dated on the next session's day** added: every count is the same.
* **What the method has to beat.** Carrying the last known state on gives a wrong row in 80 of
  the 99 interruptions: median 10, at most 60 rows in ten sessions.
* **Missed notices.** With every Shenzhen notice from 2026-11-24 on removed, the six later
  changes all became UNKNOWN and no first-published row was wrong. If company names are kept
  while notices are missing, later runs withdraw rows and contradict the past, which
  conditions 4 and 5 refuse.
* **Three rows without a state** (2026-12-03): the vendor's list of 2026-12-04 lacked 163
  Shenzhen securities, almost all delisted. The three listed ones are not in the FRESH
  panel, so the catch-up would have run.
* **Timing of the sources.** Each of the six later changes appears first in the name list, and
  first in the register read, of the morning **after** its session. A register read at 05:00
  never contained that day's change, which supports §3's reading of "settled". No stored
  read (21) lost a change.

**What this does not show.**
* 25 changes without a miss leave a 95% lower bound of 0.89 for the share caught; the nine
  with a name list leave 0.72.
* The comparison over the same period was already known to be free of errors (§2). The replay
  adds the timing, not new securities or new notices.
* 11 of the 20 interruptions that lie wholly within the name-list period contain no change.
  The last change is from 2026-12-04.
* Nothing about the annual-report season, nor about notices that cninfo dates back.

## Repeated with the code of A3 — 2026-12-24 (code commit d0c2238)

`runtime/archives/audits/cycle33/sz_fallback/replay_a3_{rule,variants}/replay.json`, by
`scripts/u0_st_sz_backup_replay.py` on the same register read. In all four variants every number
(per session, per interruption, per change) **equals the first run**: 100 sessions, 289,400
Shenzhen rows, 0 wrong, 3 without a state, 25 of 25 changes on the day; B1–B4 hold.

**All three exchanges** on the 20 sessions with a name list
(`…/sz_fallback/all_exchanges.{py,json}`): 111,760 rows published, 26 withheld, 0 because a list
contradicted the state. Withheld were securities the list lacked: 920305.BJ on all 20 sessions,
688121.SH on three, three Shenzhen ones on 2026-12-03. None is in the FRESH panel, so none would
have stopped the catch-up. No later run withdrew a row or changed the older table. For Shanghai
and Beijing this shows a steady method, not a correct one: nothing independent judges them.

**What A3 costs in the present interruption.** No list was taken on the morning of 2026-12-23, so
the rows of 2026-12-22 are judged by the list of 2026-12-23 16:06. 603360.SH became ST on
2026-12-23 by a notice of 12-22; that list shows "ST", its row of 12-22 says "not ST", so it is
withheld. It is in the FRESH panel, and one missing security stops the catch-up. Under A3, switching the
backup on would therefore bring no prices until the register answers (A4 changes this). In a dry run on a copy
of the data (12-22 and 12-23) it was the only such row; the row itself looks right. The rule stays:
the same pattern with a late notice is the error found in the audit.

**What the empty-month rule costs.** In 6 of the 23 months from February 2025 to December 2026 no
notice was dated on the 1st. In the first days of such a month the backup refuses.

## Dry run with A4 — 2026-12-24 (code commit 73d007a)

Real data, read only, nothing published: the interruption as it stood that day, sessions 2026-12-22 and
2026-12-23, last register read of 2026-12-22 05:00 China time
(`runtime/archives/audits/cycle33/sz_fallback/dry_run_a4.py`).

| | rows | under a warning | withheld | withheld in the FRESH panel |
|---|---|---|---|---|
| A3, name lists only | 11,154 | 399 | 3 | 1 (603360.SH, 12-22) |
| A4, with both captures | 11,154 | 399 | 2 (920305.BJ) | 0 |

The captures name 5,568 of the securities with a row on each session, on all three exchanges. Their state equals the
computed one in **all** of them on both days. For Shanghai and Beijing this is the first comparison with a source that
neither the method nor the name lists use. The replay is unchanged: it ends before the first capture.

So the backup, if the owner switched it on, would let the catch-up fetch 12-22 and 12-23.

A morning list that already shows a name changing that day would withhold the row of the session before, and with it
stop the catch-up. On the 10 change days with a stored morning list (2026-11-26 to 12-15, taken 05:00 China time)
every list still showed the old name.
