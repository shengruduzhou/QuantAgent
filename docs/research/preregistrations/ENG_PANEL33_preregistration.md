# ENG_PANEL33 — a new version of the certified panel (r33): PRE-REGISTRATION

Status: PRE-REGISTERED 2026-12-26, before r33 or any part of it is built; revised the same day with the lead's answers (§7) and the statistician's conditions C1 to C8 (§8), still before any build. No return, IC or strategy result has been
computed. Known before this was written: counts of rows by state (all below) and step 0 (§4). Base: the statistician's report on `cycle33/second-source`, sections 2, 3 and 5.

## 1. Why
r29 (`runtime/data/gold/full_universe_r29/`) takes Shanghai's unknown ST state for "not ST", keeps Shenzhen stocks ST one day too long, blocks stocks whose price limit is unknown only
because the ST state is, and lets stocks in their delisting period be bought. Dated ST evidence for Shanghai was accepted on 2026-12-26 (ENG_ST35). r29 stays as it is, byte for byte.

## 2. Decisions (the lead, 2026-12-26, before any result)
1. **Folder** `runtime/data/gold/full_universe_r33/`; same first and last day (2016-01-04, 2026-07-24) and same input files as r29. The manifest holds the sha256 of every input and the code commit.
   Nothing outside the folder is written, no reader of r29 is switched.
2. **ST** comes from one table of half-open spells (`start` first day in the state, `end` first day out of it) with three states. Shenzhen's `effective_end` is already the first day out; Shanghai's
   `end_date` is the last day in, so one day is added. A Shanghai row without a spell is UNKNOWN, a Shenzhen row without one FALSE (its register is complete), Beijing UNKNOWN throughout.
   Suspensions keep today's inclusive end: 1,323 of the 2,157 intervals last one day and would vanish under the other rule.
3. **UNKNOWN ST fails closed**: no training row and not bought, in a strategy and in the equal-weight benchmark alike. So Beijing drops out of both; its rows stay in the panel, marked.
4. **Delisting period**: rows on or after the first day of an announced period are no training rows and not bought, in strategy and benchmark alike. Evidence in §3, never the delisting date alone. The row tables carry
   `in_delisting_period` (true = announced by then). UNKNOWN stands only in `delisting_periods.parquet`: which stocks it concerns is known only from their later delisting, so in a table used to choose stocks it would tell the future.
5. **The evaluator** learns of 3 and 4 from `buy_excluded` (true/false) and `buy_excluded_reason` in the execution panel. `baseline_protocol._target_weights(eligible_only=True)` drops such rows when the
   column is there; if the panel has `buy_excluded` and a scored row has no value for it, the evaluator stops. As for ST today, the state of the signal day decides, and a stock already held is sold. Results on r29 stay bit-identical (test). Costs, impact and every other rule are untouched.
6. **Price limits**: 5 % without being ST for stocks that had not finished the share reform: 600182.SH (all sessions with state FALSE) and 600733.SH (to 2018-09-26; its first session after the reform is
   2018-09-27), dated by the names "S佳通", "S前锋" printed on cninfo notices. For 600182.SH from 2026-07-06, when the ST limit became 10 %, 5 % is kept and marked as not verified. On the 42 ex-dates of `factor_errata.csv` both limit flags are UNKNOWN; prices, factors and returns are not changed.
   The rule for a limit that stays UNKNOWN (blocked) is not changed, only counted.
7. **Turnover**: `measured_turnover.parquet` fills only rows that are empty, with `amount_source`. No existing value is replaced.
8. **Volumes** of the bars are not changed (for the factors see 12). The 2,652 rows of Shanghai and Shenzhen that differ from the second source and Beijing's 2,110 are listed with the size of the difference.
9. **B shares** stay out, as the builder does since round 31.
10. **A table for scoring**, `scoring_panel.parquet`: every A-share row traded that day with the 15 base features and the state columns, nothing dropped for what is known only later. `dataset.parquet`
    drops rows for what happens at t+1 and must never be used to choose stocks. The libraries alpha101 and gtja191 are computed on the rows of this table. It holds no column that is known only later (no listing status of today, no UNKNOWN delisting period).
11. **Reading rule**: E1_ECON_C32 stays FAIL / undecidable whatever its rerun gives. The rerun is a new baseline, not a selection; no trial count goes down.
    ALPHA_C33 and FUND_C33 each name one panel version before any return is computed.
12. **Average price** in the libraries: `amount × adjust_factor / volume` (column `adjusted_vwap`), on the scale of the other prices; gtja070 reads the amount itself and keeps it. Until now both libraries divided the traded amount
    by the volume and set it beside adjusted prices, an error of the files: the factor is above 1.01 on 90 % of traded rows, 2.8 at the median. The manifest names the factors that read the average price and says that they differ from the files
    E1_ECON_C32 used; `docs/DATA.md` says which results used the old files. Those keep their verdicts.
    Where the turnover is missing the average price is empty, never the close (42,106 A-share rows in r29, 1,320 now). It is also empty on Beijing's rows with a wrong volume: those where it would lie more than twice outside the day's
    range, 2,125 rows (the 2,110 known ones, and 15 of the same fault on 2022-04-12 to 14; none lies between 2 and 5 times).
    36 factors read the average price (31 of alpha101, 5 of gtja191). A corrected factor is a new factor: every reading of it counts as a new trial, and no old IC or verdict is carried over to it.
    **Volume**: both libraries and `volume_ratio_5_20` read `adjusted_volume = volume / adjust_factor` (a column of `scoring_panel`), so price × volume = amount and amount / volume is the adjusted average price. Raw `volume` stays unchanged
    for execution. This is a step of its own, after the average price. The 74 factors that read volume (alpha094 names it, but only in a sign that is always 1) are named in the manifest and are new factors too.
    *Corrected 2026-12-26, after the build:* **75** factors read volume (55 of alpha101, 20 of gtja191). alpha094 was left out of the list by mistake: its volume rank does not change its values, but decides where it is missing.
    alpha094 on r33 is a new factor too, and every reading of it counts as a new trial.
13. **No label or strategy return after 2025-08-29 is computed** (`ret_1d` is a feature and stays on later rows). A label exists only where its exit lies on or before that day; before the division, later prices are taken out. Later rows keep features, states and `label_end_*`, their label cells
    (and `entry_close_t1`, if the entry is later) are empty and `label_withheld` is true if at least one of the three labels is withheld.
    `folds.json` ends on the last day whose 20-day label exits by 2025-08-29.
14. **Source terms** of Shanghai's ST evidence ("仅供个人研究，不得再分发") stand in the manifest and in `docs/DATA.md`. Using it for the blinded period stays a separate question to the owner.

## 3. Inputs and evidence
| input (under `runtime/data/u0/`) | sha256 | change against r29 |
|---|---|---|
| `panel/daily_bars_raw.parquet` | `1cc3c817c5d81583…` | none (the 255 bars of ENG_DATA34 are already in r29, identical) |
| `panel/session_gaps.parquet` | `776663fb967527fd…` | none |
| `security_master.parquet` | `d0bd61a7b4d2f7be…` | none |
| `pit/adjust_factors.parquet` / `pit/corporate_actions.parquet` | `e7a949ab8a9b4010…` / `4ddf92bb6b408cf5…` | none |
| `pit/suspension_intervals.parquet` / `pit/st_intervals.parquet` | `d73fb82641adb02f…` / `da1bf34575391c6e…` | none |
| `pit/st_manifest.json` / `u0_strict_pit_certificate.json` | `26ca44a9e0ff38f6…` / `fb7d55c4ad4be333…` | none |
| `second_source/st35/st_evidence_sse.parquet` | `7fa0f9be88089e95…` | new: Shanghai's ST |
| `second_source/measured_turnover.parquet` / `factor_errata.csv` | `32da9db6f5aa92a3…` / `018bdca8f0c02ac6…` | new |
| `second_source/bar_differences_certified.parquet` | `29f4becde4801326…` | new, for the list only |
| `pit/_st_announcements/events.parquet` | `2526a49417714bc7…` | new: delisting-period notices |
| `pit/_st_announcements/szse_name_history_20261225.parquet` | `a9df660858384b74…` | new: Shenzhen names with 退 |

**Delisting periods**, found before the build: 149 stocks, every period exactly 15 or 30 sessions long. Shenzhen 89 (first day of the name with 退; the first day read from the company's notice is the same in 88 of 88;
300372.SZ has no cached notice). Shanghai 60 (first day read from the notice). Check from another source: all 2,655 rows since 2016 of the exchanges' unusual-trading list with the wording "退市整理" (132 stocks) lie
inside these periods. No stock traded on the session before the first day of its period (0 of 149), so the
state of the signal day loses nothing. **UNKNOWN**: 41 delisted Shanghai stocks without such a notice, their last 30 traded rows each (30 sessions is the longest period): 1,230 rows, marked in `delisting_periods.parquet` and counted, **not** excluded.
Two Beijing stocks have a notice too (920680, 920305); Beijing is excluded in any case.

Expected counts, A shares, traded rows (all days / to 2025-08-29):
| | all | to 2025-08-29 |
|---|---|---|
| Shenzhen TRUE → FALSE (end day); 79 of them are first days of a delisting period | 376 | 314 |
| Shanghai TRUE / FALSE / UNKNOWN | 131,731 / 4,430,940 / 4 | 117,775 / 3,949,329 / 4 |
| Beijing UNKNOWN | 256,800 | 193,147 |
| in a delisting period, Shanghai / Shenzhen | 1,140 / 1,770 | 1,005 / 1,650 |
| turnover filled; empty rows left (Beijing 1, Shanghai 4, Shenzhen 1,315) | 40,786; 1,320 | 40,786; – |
| rows leaving `dataset.parquet`: Shanghai ST / unknown / period without ST | 131,401 / 4 / 988 | 117,562 / 4 / 871 |
| rows leaving: Shenzhen period / Beijing | 1,504 / 255,889 | 1,414 / 192,651 |

r29's `dataset.parquet` has 10,542,844 A-share rows. Rows can also come in (Shenzhen end days: at most 297) or leave when a limit at t+1 that was UNKNOWN becomes TRUE; both are listed by reason.
The delisting-period rows to 2025-08-29 are 1,005 and 1,650. The report's 1,035 and 1,665 held B shares (900951.SH 30, 200152.SZ 15, 200160.SZ 30) and missed 300372.SZ (30 rows, no cached notice); its 20,925 empty turnovers include B shares and rows without trade.

## 4. Order: one change at a time
Step 0 rebuilds r29 with r29's own rules from today's inputs and today's code. Then, each on top of the last: (1) Shenzhen's end day; (2) Shanghai's ST; (3) the 5 % limit of the two S shares and UNKNOWN limits on the 42
ex-dates; (4) delisting periods; (5) UNKNOWN ST fails closed, `buy_excluded`; (6) turnover; (7) scoring table, withheld labels, average price; (8) adjusted volume. The libraries are computed after 7 and after 8. Each step is compared with the one before.
Step 0 is done (its first half before this was first committed): after the B shares are taken out (20,440 rows of the execution panel, 18,401 of the dataset) every row and column of the execution panel,
dataset, labels, eligibility, adjusted prices and missingness masks is identical to r29's, as are the folds; the added `label_end_*` equal the certified `label_end_dates.parquet`. **S0 holds.**

## 5. Comparisons and limits
To 2025-08-29. For later days: counts, states and equality of columns only; no statistic of a return is printed or used. "Identical" means bit for bit.
| id | what | limit |
|---|---|---|
| S0 | step 0 against r29 | no difference but the B shares and the columns `label_end_*` (added to the builder later) |
| R | rows of `dataset.parquet` in and out, by reason, exchange and year | every row has a reason; rows with several reasons are counted per combination; the sums are exact |
| P | prices, volume, factors, corporate-action and gap columns of the execution panel | identical |
| L | labels on common keys with an exit on or before 2025-08-29; `label_end_*` on all common keys | identical |
| W | labels with an exit after 2025-08-29 | none in any file |
| T1 | Shenzhen's ST states that differ from r29 | the 376 traded rows (383 with gap rows), nothing else |
| T2 | Shanghai's ST states against the evidence | 0 differ |
| T3 | rows UNKNOWN in r29 and FALSE in r33 without a dated spell | 0 |
| T4 | limit states, old against new, by exchange, state and year (r29 has 16,051 up / 14,979 down UNKNOWN Shanghai rows to 2025-08-29) | a Shanghai or Shenzhen row with known ST state is UNKNOWN only if it has no reference price or is one of the 42 ex-dates; every other reason is listed row by row. TRUE or FALSE in r29 changes only through steps 1 to 3 |
| C1 | high or low outside the 5 % band on ST rows before 2026-07-06, measured as C1 of ENG_ST34 (earlier: 0 of 126,542) | ≤ 0.0005 |
| C2 | the two S shares while their state is FALSE, outside ex-dates | 0 rows beyond 5 % plus one tick |
| F1 | the 15 base features on common keys | `turnover_20d` and `amihud_20d` change only within 20 rows of a filled turnover; `volume_ratio_5_20` changes only within 20 rows of a change of `adjust_factor` ; these three are equal to 1e-9 relative elsewhere (a division and running sums leave the last bits different), nothing else changes |
| A | average price between the day's low and high, one tick of slack, on traded rows, by exchange and year; the builder stops at a breach | Shanghai, Shenzhen ≥ 0.997 in 2016 and 2017, ≥ 0.999 from 2018; filled turnovers 100 % inside; more than 10 % outside: only 300657.SZ (one row, 2017). Beijing counted |
| F2 | both libraries on the scoring table before and after step 6, with the old average price, and before and after step 8 (r29 has no library of its own; the existing files belong to `full_universe`) | only factors that read the turnover change; with the old average price only those that read it; in step 8 only those that read volume. *2026-12-26: FAILED with the registered list of 74 (alpha094 changed as well); holds with the corrected list of 75. The rule is the same, the files were not rebuilt (§9)* |
| D | no future: data cut at 2020-12-31 and at 200 sessions before the end; features, libraries, ST, limits, periods and `buy_excluded` | 0 values change; labels identical where the exit is before the cut |
| U | stocks per day by exchange and year, r29 and r33; bought value with unknown ST in R0 | table; the last is 0 and is read with E |
| B | `_target_weights` and one stored evaluation on r29, old and new code | identical; compares hashes and prints no figure |
| E | R0 (the equal-weight benchmark): same signal days, same code; old, new and the paired difference with its interval | reported, no limit; last, after r33 is accepted or rejected in writing |

## 6. Decision
**r33 is rejected if** one limit above fails; if step 0 differs from r29 beyond S0; if a price, factor or common label differs without a listed cause; if an UNKNOWN became FALSE without evidence; if a return with an exit after 2025-08-29
was computed; or if one of the choices in §2 was made after seeing R0, E1 or any factor's IC. A fault of the program may be mended and the step run again; the first result is reported beside it.
**Order**: r33 is accepted or rejected on every other comparison, in writing, before E is run. ALPHA_C33 and FUND_C33 name their panel version before E is read. R0's change is no reason to choose, change or drop r33.
If it passes: both reviews (statistics, code), then the lead switches readers one by one. The trust class stays "st_incomplete": Beijing has no dated register.

**Files**: the names of r29, and `st_spells.parquet`, `delisting_periods.parquet`, `price_limit_exceptions.csv`, `scoring_panel.parquet`, `factors_alpha101.parquet`, `factors_gtja191.parquet`,
`known_volume_differences.parquet`, `comparison.json` (every table of §5).

## 7. Answers of the lead (2026-12-26, before any build)
- Average price: corrected (§2.12). Labels after 2025-08-29: not written (§2.13). 600182.SH: 5 %, marked. The research panel needs no new question to the owner. `_interval_mask` keeps its inclusive end for suspensions; only the ST rule changes.
- E1 is **not** rerun here: it took features and universe from `full_universe`, not from r29, so its rerun would mix that change with r33's. Only R0 is compared.
- **Limit A** is not the 0.999 for every exchange and year the lead had named: counted on r29's own rows before any build, the share outside is 0.0018 to 0.0025 in 2016 and 2017 (Shanghai, Shenzhen; mostly new listings sealed at the
  limit, where our volume lacks the odd lots), at most 0.0005 from 2018 on; in Beijing 0.198 in 2020 and 0.094 in 2021 (the known wrong volumes). With 0.999 everywhere the build would stop on faults already known and listed.
- The state of the signal day decides for a delisting period, as for ST (0 of 149 stocks traded on the session before): the statistician agrees.

## 8. The statistician's conditions (2026-12-26, before any build; all accepted by the lead)
C1 adjusted volume and C2 empty average price (§2.12), C3 new trials (§2.12), C4 the evaluator stops without a value (§2.5), C5 folds and wording (§2.13), C6 tighter limits C1, C2, A, T4, D and R (§5), C7 order of acceptance (§5, §6),
C8 the two counts (§3), and the empty average price on Beijing's wrong-volume rows (§2.12).
Measured by the statistician: on 4,256 share ex-dates with a ratio of 0.3 or more the mean volume of the 20 days after is 1.54 times that before (median), 1.006 after dividing by the ratio; 75 library functions read volume.
Old verdicts stand for the features as filed and say nothing about the corrected factors.

## 9. After the build (2026-12-26)
Built at `6c4cd7ab`. Every limit but F2 held in the comparison of 07:05, the first in which all were measured. Before it, C1 and C2 had compared no row, and at 06:28 T4 failed on four rows without a reason (below); its passing rests on the corrected label, not on a changed state.
- **F2 failed as registered.** In step 8, 55 factors of alpha101 changed and the list named 54. The 55th is alpha094: 59,369 of 10,879,227 cells, 26,747 values gone and 32,622 new; where both exist none differs. The formula takes a correlation
  with the four-day rank of the mean volume; where that rank stands still for 18 days the correlation is not defined and the factor is missing. The sentence of §2.12 on "a sign that is always 1" was wrong about this.
- **Judgement.** The statistician, independent of the engineer, ran all 165 functions on made-up data and recomputed alpha094 on all 10.88 million rows (as reported by the lead). The project lead then **accepted r33 as built**, in writing, before E was run:
  the list is corrected to 75, the rule stays, no file of the panel or the libraries is rebuilt, and the failure with the list of 74 stays on record.
- **T4, labels of the rows listed one by one.** No limit state is touched by any of this: all rows below are UNKNOWN in r33, so they are blocked. The comparison program first gave four of them "NO REASON" (001323.SZ 2026-06-08, 002056.SZ 2017-04-26,
  600191.SH 2020-07-16, 603885.SH 2024-09-26): it compared unrounded prices within 0.0151. `3b3b77be`, written after that result was seen, widened this to 0.0206 (one tick 0.01, and the rounding of the limit 0.005 and of the reference 0.0055
  at 10 %). The four became "one tick from the limit on an ex-date", which is true: in whole cents each is exactly one tick inside its limit. But 300444.SZ 2017-08-01 changed its label as well, from "close beyond every limit", and that was wrong:
  it closed at 23.18, two ticks above its limit of 23.16. A width is the wrong tool; the program now counts in whole cents, as the builder does. `comparison.json` keeps the labels of all three runs.
- **Faults of the comparison program mended on the way** (no rule and no limit changed): it stopped at a block of stocks without Shanghai; C1 and C2 at first compared no row, because an empty text was taken for a missing value; bars without a trade
  were compared with a limit state they do not have. The output file of the first complete run, the one without C1 and C2, was overwritten by the next run; its other tables were the same but for the wording of T4.
- **How E is run** (written before the run; nothing of it had been read). R0 is the one of E1: its stored signal rows (`cycle32_e1/run1/predictions_r0.parquet`, 323 signal days from 2019-01-08 to 2025-08-27) go unchanged to `baseline_protocol.evaluate`, once with r29's and once with r33's
  execution panel: variant C, every eligible stock at equal weight, 1 billion CNY, 8 bps, end 2025-08-29. So only the panel differs. 198 rows that r33 scores on these days and E1 did not are left out (0.01 %). Computed: the yearly net return of both, their difference with the 95 % interval of
  E1's paired stationary bootstrap (2,000 draws, seed 0), and the share of the bought value whose ST state is unknown. The run on r29 must give E1's stored daily values again. ALPHA_C33 names r33 and FUND_C33 names r29 on this day.
  Added 2026-12-26, before the run, on the word of the lead: the figures stand only in `comparison_e/` beside the panel, to be read by the statistician only until ALPHA_C33 is registered; here and in every report stands only which limits hold.
- **Accepted** (2026-12-26): the statistician and the code auditor approved this record and the code at `a5276651`; their conditions on wording are met here, the code auditor's on the merge in the merge itself. For ALPHA_C33 the statistician set the terms of use: returns only up to 2025-08-29; stocks are chosen from `scoring_panel.parquet`,
  never from `dataset.parquet`; `buy_excluded` is obeyed; no Beijing; an unknown limit stays blocked; each corrected factor is a new trial; E influences no choice.
- **E was run on 2026-12-26**, on the code of `47f98a5d` (exit code 0, up to 21.4 GB). The bought value with unknown ST on r33 is 0: holds. The run on r29 gives E1's stored daily values again: holds. R0 on both panels and the paired difference with its interval: computed; they have no limit.
  The figures stand in `runtime/data/gold/full_universe_r33/comparison_e/` only, to be read by the statistician only until ALPHA_C33 is registered.
  Opened the same day, after ALPHA_C33 had been registered (`d247eaa0`) and started: R0 earned 14.54 % a year net on r29 and 14.28 % on r33, a difference of −0.26 points with a 95 % interval of [−1.78, +0.85]; of the bought value 46.2 % had an unknown ST state on r29.
- **After the code review** (`3b3b77be..a5276651`): the frozen candidates of the blinded test keep the close for a missing turnover, by a named argument; r33 and its libraries never use it.
