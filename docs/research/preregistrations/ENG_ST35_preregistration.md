# ENG_ST35 — the notice reading of ENG_ST34 once more, with windows that hold the whole halt: PRE-REGISTRATION

Status: PRE-REGISTERED 2026-12-26, committed before any window of the new sample is read. No return, IC or strategy result is computed.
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
probability 0.06, all three with at most 0.16; with 3 % wrong ends 0.30 and 0.66. One more pass is therefore weaker evidence than the first would have been;
A3e and the pooled count of §4 are there for that reason.

## 2. Windows
Seed 36. 60 spells drawn from the 178 that ENG_ST34 did not draw (238 have both ends inside 2016-01-04..2026-07-24), both ends each: 120 windows.
- A window holds every day on which the change can have taken effect, from the day after the last session with trade in the old state to the first in the new one,
  and 60 days more, split at random (5 to 54 before, the rest after). Without a halt that is 60 days as before; with one it is longer.
- 20 windows without a change, inside different stretches of unchanged state of stocks that were ST at some time; their lengths are drawn from those of the windows with a change.
- The four ends above once more, with the new windows (**A3e**). The reader is not told.

144 windows in random order. The list says stock, first and last day, nothing else.

## 3. Reader
A new reader, an AI agent that took no part in ENG_ST34 or in building the table. It gets the rule sheet (`second_source/st35/reader/RULES.md`: that of ENG_ST34 with the number of
windows and the sentence on their length changed), the list, and cninfo through the two commands of `u0_st_sse_history.py`; no table, no price, no earlier reading.
The answers are closed when every window has one. Their sha256 is written below before `check` is run. No answer is changed afterwards.

## 4. Limits (as in ENG_ST34, on the 120 and 20 new windows)
| id | measure | limit |
|---|---|---|
| A3 | exact; within 1 traded session; readable (a date read counts as the first session with trade on or after it) | ≥ 0.95; ≥ 0.98; ≥ 0.80 |
| A3d | windows without a change in which the reader finds one | ≤ 1 |
| A3e | the four ends missed before: read, and exact | 4 of 4 |

Reported without a limit: every miss with its notice; the pooled share of exact ends over the new sample and the 116 ends of ENG_ST34 whose change lay in the window.

## 5. Decision
Every limit of §4 and every other limit of ENG_ST34 holds ⇒ the evidence is written as ENG_ST34 §6 says, under the id ENG_ST35, and goes to both reviews; applying it is the owner's decision.
One fails ⇒ nothing is written and Shanghai stays blocked **on this pair of sources for good: no third sample, no other window, no other reader.**
