# ENG_ST35 — the notice reading of ENG_ST34 once more, with windows that hold the whole halt: PRE-REGISTRATION

Status: PRE-REGISTERED 2026-12-26, revised the same day after the statistician's review, before any window of the new sample was read. No return, IC or strategy result is computed.
Tested object: the table of ENG_ST34, unchanged (`second_source/st34/rows.SH.parquet`, sha256 `62460fb2a550e1e6…`; `check` refuses any other). Sources, rules and all
other limits (B1, B2, A2, A5, A6, A7, V1, V2) are those of ENG_ST34 and are computed again in the same run.

## 1. Why a second reading
ENG_ST34 was **not accepted**: A3 found 116 of 120 ends (0.967) where 0.98 within one session was required. That result stands. All four misses are warnings that took
effect during a long halt, before the window given to the reader began. The table shows such a change on the first session with trade; the window was drawn
as 60 days around that session and not around the change, so the reader, who answered correctly that the window holds no change, could not see it. The notices:

| id | stock | in force from | table (first trade) | window of ENG_ST34 | notice |
|---|---|---|---|---|---|
| 6 | 600339.SH | 2016-04-19 | 2016-09-22 | 2016-09-12..11-11 | `finalpage/2016-04-18/1202192934.PDF` |
| 74 | 600581.SH | 2016-03-30 | 2016-07-05 | 2016-05-29..07-28 | `finalpage/2016-03-29/1202094625.PDF` |
| 87 | 600319.SH | 2016-03-29 | 2016-04-15 | 2016-04-06..06-05 | `finalpage/2016-03-28/1202085725.PDF` |
| 111 | 600636.SH | 2017-03-30 | 2017-08-04 | 2017-06-29..08-28 | `finalpage/2017-03-29/1203217679.PDF` |

The other 116 ends were exact, and none of the 20 windows without a change held one. The cause lies in how the windows were drawn. But it was found after the result, so
it is not used to turn that result: the test is run again on other spells, by another reader, with the same limits.

**This is the third form of the reading limit** (ENG_DATA34 compared calendar dates, 0.949; ENG_ST34 above). A table with 5 % wrong ends would pass one such test with
probability 0.06, at least one of three with about 0.16; with 3 % wrong ends 0.30 and 0.66. One more pass is therefore weaker evidence than the first would have been.
A3e and the pooled count are reported for that reason; they do not make up for it.

## 2. Windows
Seed 36. 168 windows in random order, two for each of 84 stocks. The list says stock, first and last day, nothing else.
- 60 spells, drawn one after the other at random, a stock only once: both ends each, 120 windows. They come from the 139 spells (of 128 stocks) that neither ENG_DATA34 nor
  ENG_ST34 drew, of the 238 with both ends inside 2016-01-04..2026-07-24; the four stocks above are left out.
- A window holds every day on which the change can have taken effect, from the day after the last session with trade in the old state to the first in the new one,
  and 60 days more, split at random (5 to 54 before, the rest after). Without a halt that is 60 days as before; with one it is longer.
- The four ends above once more, with new windows (**A3e**). The reader is not told.
- 44 windows without a change, inside stretches of unchanged state of stocks that were ST at some time: two in each of 20 stocks with no other window, one in each of the four
  stocks above. They lie where the two windows of a further spell would lie, drawn like the 60 but not on the list (for the four stocks: as far apart and as long).
  So neither the number of a stock's windows nor their place or length tells the reader anything.

The first list of this registration (144 windows) gave the windows without a change away: 19 of the 21 stocks listed once were such. Nobody read it; it is replaced.
ENG_ST34's list had the same fault (its 13 stocks with one window were all without a change), so its A3d was not blind.

## 3. Reader
A new reader, an AI agent that took no part in ENG_ST34 or in building the table. It gets the rule sheet (`second_source/st35/reader/RULES.md`: that of ENG_ST34 with the number of
windows and the sentences on their number and length changed), the list, and cninfo through the two commands of `u0_st_sse_history.py`; no table, no price, no earlier reading.
The sha256 of `windows.csv`, `RULES.md` and `key.parquet` are written here and committed before the reader starts; that of `readings.csv` is committed before `check` is run.
If the reader breaks off, only windows without an answer are read further, before any comparison; no window is answered twice. `check` is run once on the readings; a fault of
the program found afterwards is reported beside the first result and does not turn it.

| file | sha256 |
|---|---|
| `reader/windows.csv` | `05e4a599b13a257536d6ce02437f67f109f72f17c6d9f3e00f134c3c35f83cab` |
| `reader/RULES.md` | `50dfa545a75501cbd6de21e07d3263133d9da9420de8965c5a09010fcdae62e2` |
| `key.parquet` | `eca2bd09ab25cc50765e0ddab981d271003ae724e179e444c3f55640bf509b3a` |
| `reader/readings.csv` | `d73a664caaba81b10ee2a0775237b4254f9286559624305dcf08a133129f31c6` |

Closed on 2026-12-26 with 168 answers, one for each window; only their form was looked at before this line was committed. The reader's own remarks, made before any comparison:
153 (600530) was hard: the notice of 2020-04-29 gives 2020-04-30, its supplement moves the new name to 2020-05-06, the day trading resumed, and 05-06 was taken; for 150 (600593)
there is no notice of the change itself, the day comes from one of 2021-07-31 that quotes the exchange; the notices for 115 (600701) and 137 (600321) print one day with two
different years, and 2018 was taken. Windows without a change rest on the printed names and titles, not on every notice opened. The reader's session began with the project's
`CLAUDE.md`, an index of notes and the titles of recent commits, which speak of work on ST registers in general terms and of no single stock.

## 4. Limits (as in ENG_ST34, on the new windows)
| id | measure | limit |
|---|---|---|
| A3 | exact; within 1 traded session; readable (a date read counts as the first session with trade on or after it) | ≥ 0.95; ≥ 0.98; ≥ 0.80 |
| A3d | windows without a change in which the reader finds one; `UNREADABLE` (the name changed, the day not found) is a find | ≤ 1 of 44 |
| A3e | the four ends missed before: read, and exact | 4 of 4 |
| A3f | changes read that the table lacks, in windows with a change that are not misses of A3 or A3e, in force after the stock's first row of the table (2016-01-04 or later) and not after its last (2026-07-24 or earlier); a further `UNREADABLE` counts | 0 |

For A3d and A3f changes within one halt are taken together: the table can only show the states before and after it, so a stock that enters and leaves ST while halted is no fault of it.

Reported without a limit: every miss with its notice; exact and within one session over all 120 ends, `UNREADABLE` counted as a miss; the share of exact ends over all 240 ends
of both samples, once with the four misses as misses and once with their A3e reading.

## 5. Decision
Every limit of §4 and every other limit of ENG_ST34 holds ⇒ the evidence is written as ENG_ST34 §6 says, under the id ENG_ST35, and goes to both reviews; applying it is the owner's decision.
One fails ⇒ nothing is written and Shanghai stays blocked **on this pair of sources for good: no third sample, no other window, no other reader.**

**What a pass does not show.** (i) 110 of the 348 changes into ST and 29 of the 267 out of it belong to spells without both ends in the table and cannot be drawn; 30 of the 110 are
of stocks delisted since. (ii) Windows without a change come only from the 315 stocks the table calls ST at some time; a stock both sources miss altogether can show only in A5 C2 and
A7. (iii) No find in 44 windows still allows 6.6 % of such windows to hold a missed change (95 %). (iv) A3 passes with up to 6 of 120 ends wrong, 4 of them by one session, so `is_st`
and the 5 % price limit may be wrong on single days. (v) A date anywhere inside a halt counts as exact: the test speaks for traded sessions only.

## 6. Result: ACCEPTED (2026-12-26, one run of `check`)
| id | found | limit |
|---|---|---|
| A3 | 120 of 120 ends read, 120 exact | ≥ 0.95 exact, ≥ 0.98 within one session, ≥ 0.80 readable |
| A3d | 0 of 44 windows without a change | ≤ 1 |
| A3e | 4 of 4 read and exact | 4 of 4 |
| A3f | 0 | 0 |

All other limits of ENG_ST34 hold as before, on the same table. No miss, no `UNREADABLE`, no further change. Over the 240 ends of both samples 236 are exact as first read (0.983), 240 with
the A3e reading. By the binomial bound 0 misses in 120 still allow 2.5 % wrong ends (95 %); the 120 ends belong to 60 spells, and counted by spell 0 of 60 still allows 4.9 %. §5 (i)
to (v) stay true. 4 of the 120 dates lie inside a halt: "exact" there means the first session with a trade. `check` ran with one uncommitted edit, `bool(...)` around the verdict of A3e
so that it is stored as true and not as the text "True"; it changes no number and is in the commit of this result.
`check.json` sha256 `079b2b6f038e62a41c1f553ab4e6dfbb22b5c6b44e9f0a72e7b0251fc6d613c4`; evidence `st_evidence_sse.parquet` sha256
`7fa0f9be88089e9593dc3653547fc9e098dd88f018050866d3f5408a9950070e`, 3,029 intervals, 2016-01-04 to 2026-07-24, 4 traded rows left unknown. Nothing reads it yet.
