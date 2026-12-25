# ENG_ST34 — the dated ST state of Shanghai's A shares, 2016-01-04..2026-07-24, with a source that keeps delisted names: PRE-REGISTRATION

Status: PRE-REGISTERED 2026-12-25, committed before any new comparison. No limit, window or rule changes after a result is seen.
No return, IC or strategy result is computed. Successor of ENG_DATA34 (a), which failed.

## 1. Sources
| id | what | version |
|---|---|---|
| `bao` | zsm2245/quant_data (Hugging Face), `quant.duckdb`: table `st_daily`, filled from Baostock's `isST` for every stock listed in or after 2014, delisted ones included (last run 2026-11-21: 5,485 stocks, 0 errors) | revision `8f1cc2dd21975fb7c7aec92114026f0c5c5933ee`, sha256 `dbfa12e32a77c3f9f65c5b3e6be4933daf474bdfaa2b71c5a86b43e418d73f5c`, 4,209,520,640 bytes |
| `jx` | as in ENG_DATA34: Tushare's `stock_st` | as there |
| notices | cninfo, collection of 2026-11 in `pit/_st_announcements`, classifier and pre-filters unchanged | as there |
| `bill` | the exchange's daily list of unusual trading, `u0/flows/v1/unusual.parquet` (Eastmoney), up to 2025-08-29 | sha256 in the report |

`cry` (ENG_DATA34) is Baostock too and is replaced by `bao`; the two never count as two sources. Eastmoney's data centre was searched
for a dated table of short names: none of 29 plausible table names exists, and the tables that do carry a name repeat today's for every past date.
`RPT_F10_BASIC_ORGINFO.FORMERNAME` lists former names without dates. **Licence:** the card of `bao` says "source-terms", data for the
owner's personal research, not to be redistributed. The file is not redistributed here; whether it may be used is the project owner's decision.

## 2. What is known before this commit
* ENG_DATA34 on Shanghai (4,562,675 rows, 131,736 ST by either): A1 0.3239 (42,665 rows absent in `cry`, 1 contradiction), A2 0.1413, A3 0.949
  literally and 117/117 on traded rows, A5 C1 0 and C2 0.125, A6 0 of 1,966. On 2026-05-19..07-24 `cry` and `jx` agree on all but 15 rows
  (600636.SH, absent in `cry`), all settled by a notice; a what-if there changed `is_st` on 254 rows of 13 stocks, each with its notice.
* ENG_DATA34 on Shenzhen: no contradiction between `cry` and `jx` where both have the row; settled table against the register: precision 1.000,
  recall 0.99955, unknown 0.103; its 77 wrong rows came from notices, `jx` had them right. `cry` against the register since 2014: one wrong row.
* **Not seen:** `jx` alone or `bao` alone against the Shenzhen register; any flag of `bao` against anything; `bill` against any flag. Of `bao` only the
  schema, the row and stock counts, the first and last day and the run log were read; of `bill` only the wordings and their dates.

## 3. Procedure
Rows, meaning of the flag (short name starts with ST or *ST; a delisting period "XX退" is not ST) and settlement by dated notices: ENG_DATA34 §3 (a), unchanged.
`bao` has a row where its price table or its ST table has (stock, day). **Both have the row and agree ⇒ that state.** Every other row is a difference:
settled by a dated notice or UNKNOWN; UNKNOWN gives no evidence row. A session without trade between two different states is UNKNOWN.

## 4. Limits on Shanghai
"ST rows" = rows on which either source says ST.

| id | measure | limit |
|---|---|---|
| B1 | ST rows on which both have the row and agree / ST rows | ≥ 0.995 |
| B2 | rows on which both have the row and differ, before settlement / ST rows | ≤ 0.001 |
| A2 | rows left UNKNOWN (also where the one source says not ST) / ST rows | ≤ 0.005 (as before) |
| A3 | 60 random ST spells with both ends inside the window (`default_rng(35)`), read by a second reader: exact; within 1 traded session; readable | ≥ 0.95; ≥ 0.98; ≥ 0.80 |
| A3d | 20 windows of the same kind in which the table has no change: windows in which the reader finds one | ≤ 1 |
| A5 | ENG_ST30's band checks on main-board rows before 2026-07-06: C1 ST rows trading outside 5 % (high/low, one tick; days after a halt and ex-dates left out); C2 months stopped at exactly 5 % at least twice, never outside, not flagged | ≤ 0.005; ≤ 0.05 (as before, never above twice Shenzhen's) |
| A6 | state on 2026-07-24 against ENG_ST31's 2026-07-27, names that differ without a dated event | 0 (as before) |
| A7 | rows of `bill` whose wording names the state, state known: contradicting | ≤ 0.01 |

**Why two limits change (argued before any new number).** A1 added up two different things. A row a source does not have is no agreement, but no
contradiction either: B1 demands coverage, B2 limits contradiction and is stricter than A1 was (0.001 against 0.02). A3 compared calendar dates; a
warning that takes effect inside a suspension has no traded row on that date. The panel holds traded sessions, so an end is
judged on **the first session with trade on or after the date read**; the sample is new. The 6 misses of ENG_DATA34 were all of this kind, which is why the point came up.

**A3, the reading.** The reader gets 140 windows in random order: stock and 60 calendar days, the change at a random place in them. They are not told which
windows hold a change or of which kind, see no table, and report every change with its effective date and notice id by the rule sheet
(`runtime/data/u0/second_source/st34/reader/`). A window counts as exact if one of the changes read has the kind and the first traded session of the table.
**A7, the wordings.** "ST、*ST证券…" and "ST、*ST和S证券…" = ST (600182.SH and 600733.SH left out: unreformed "S" stocks); "非ST、*ST和S证券…" and "退市整理的证券" = not ST.
Other wordings say nothing. The list is neither Baostock nor Tushare.

## 5. Validation of the procedure on Shenzhen (register = truth), for names still listed and for names delisted by today **separately**
| id | measure, in each of the two groups | limit |
|---|---|---|
| V1 | the table of §3: precision and recall of its ST rows; UNKNOWN / ST rows | ≥ 0.995 each; ≤ 0.005 |
| V2 | `bao` alone, `jx` alone, on the rows they have: precision and recall | ≥ 0.995 each |

Reported without a limit: rows on which both agree and the register says otherwise (what agreement cannot find).

## 6. Decision
All of §4 and §5 hold ⇒ the evidence is written in the contract of `st_pit` and rehearsed on a private copy of the live panel with the 255 bars of ENG_DATA34;
applying it is the owner's decision. One fails, or A3 has not been read ⇒ nothing is written and Shanghai stays blocked.
**Limits of the design.** Tushare may take its Shenzhen flags from the same register, so V2 can flatter `jx`; Shanghai publishes no such register. The parts that test
Shanghai itself and depend on neither vendor are A3 (notices), A5 (prices) and A7 (the exchange's list). The rows of a spell missing in both sources
can only show in A5 C2, A7 and A3d. Beijing is not touched.

## 7. Factors (list only)
For the 35 ex-dates on which ENG_DATA34 found our step off by more than 0.5 % while `inv` and `cry` agree, and the 7 that we lack: the terms of the
corporate action and the step they imply, against the three steps. Nothing is corrected.
