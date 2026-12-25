# ENG_DATA34 — a second source for prices, turnover, factors and Shanghai's ST flags: PRE-REGISTRATION

Status: PRE-REGISTERED 2026-12-25, committed before any check of §3 was run. No limit, window or rule below changes after
a result is seen. No return, IC or strategy result is computed anywhere in this work.

## 1. Sources (pinned; `scripts/u0_second_source.py fetch` verifies every sha256)

| id | what | version | sha256 | licence as declared |
|---|---|---|---|---|
| `inv` | chenditc/investment_data, `qlib_bin.tar.gz`; Tushare, merged with other vendors before 2020 | release 2026-12-21 | `3d90ff535eba8ce16ba46e257d2345ff886cd0d93da5a8a3a4aa6d596e90aa69` | Apache-2.0 |
| `cry` | CryUshio/ashare-market-base (Hugging Face): `valuation` (`is_st`), `adj_factor` | `7943d4c4460117f7e6e933384e286b5e52c88afa` | `1b4ac265…9b9270`, `021a6c8a…ef08b8` | "other" (no terms) |
| `jx` | joshuaxql/qlib_data, `cn_data.zip`; Tushare (`stock_st` for the ST intervals) | `ee0fa6b2299cb5e927d2df491888c84f6c9c027a` | `50d6fbb35634eb858f0e665e4811cbcbdcaccfba1d1e0084e8b7227deae17757` | MIT |
| `min` | neigezhu/china-a-share-1min-ohlcv; providers **not named** | `ba589a11534825044fe5a6b84838f50ba8d8d188` | per file, `minute_1m/raw/manifest.json` | see DATA.md |

**Independence, read off the cards.** `cry.is_st` is baostock's flag from 2021-05-17; for 2014-01..2021-05-14 it comes from
zsm2245/quant_data, which declares Baostock; for 2010..2013 it **is** `jx`'s own ST file, so agreement there would prove nothing.
Window (a) starts in 2016 and is not circular. `inv` and `jx` are both Tushare and never count as two sources.

## 2. What has been seen before this commit

* `inv` against our blinded-period panel 2026-05-19..12-21: 538,220 rows equal in all six fields; 240 rows of five `.SH` names
  that we lack (600037, 601958, 603156, 603366, 605116; 48 sessions each, 2026-05-19..07-24).
* `cry.is_st` against Shenzhen's register: one wrong row in about 160,000 ST rows since 2014 (002529, 2021-06-22); against
  ENG_ST31's Shanghai register since 2026-07-27: 8,063 ST rows, none wrong.
* `min` against the certified panel, 80 stocks: volume and turnover equal wherever `amount_measured` is true.
* ENG_ST30 with its results, which are known for Shenzhen and for the Shanghai checks C1-C3.
* `jx`: the card and the repository index only. No ST row, price or factor of `jx` has been read; `inv` and `cry` have not been
  compared with our factors, nor `inv` with `min`, nor any source with Shanghai's flags before 2026-07-27.

## 3. Checks and acceptance limits

### (a) Shanghai's ST flag, 2016-01-04..2026-07-24
Rows: Shanghai A shares with volume > 0 in the certified execution panel. Meaning of the flag: that of the Shenzhen register,
i.e. the short name in force that session starts with ST or *ST; the name "XX退" of a delisting period is **not** ST.
Where `cry` and `jx` agree, that is the state. A row that one of them does not have is a difference. A **difference span** is
a run of traded sessions of one stock with constant, differing values; it is settled only by dated cninfo evidence:
1. an event of the frozen ENG_ST30 classifier (with ENG_ST31's two pre-filters) whose effective session was **read in the body**
   and lies between the first session of the span and the session after its last: IMPLEMENT = not ST before, ST from then;
   REVOKE and DELIST_PERIOD = ST before, not ST from then; TRANSITION = ST;
2. else the short names cninfo printed on notices dated inside the span, if there is one and all say the same;
3. contradicting events or names, a date only inferred by the fallback rule, or no evidence: **UNKNOWN**, no evidence row.
Evidence is the collection of 2026-11 in `pit/_st_announcements`; for spans still open, the company's own notices from 10 days
before to 10 days after the span (cninfo).

| id | measure | limit |
|---|---|---|
| A1 | rows on which the sources differ / rows on which either says ST | ≤ 0.02 |
| A2 | rows left UNKNOWN / rows on which either says ST | ≤ 0.005 |
| A3 | 60 random ST episodes with both ends inside the window (`numpy.default_rng(34)`, from the settled table), each end read in the notice itself: exact session | ≥ 0.95, and ±1 session ≥ 0.98; at least 80 % of the 120 ends readable |
| A4 | the same procedure on Shenzhen against the exchange register: row precision and recall of emitted ST rows; UNKNOWN | ≥ 0.995 each; ≤ 0.005 |
| A5 | ENG_ST30's price-band checks C1 (ST rows outside the 5 % band) and C2 (months that look like ST but are not flagged) | their limits, unchanged |
| A6 | state on 2026-07-24 against ENG_ST31's first day 2026-07-27: names that differ without a dated event between | 0 |

Reported: every boundary against every body-dated notice, and the rows on which the sources agree but ENG_ST30's episodes do not.
All six hold ⇒ `build` writes Shanghai's dated evidence in the contract of `st_pit`. One fails ⇒ no row; Shanghai stays blocked.
Beijing is not touched.

### (b) The 240 missing rows
Each row of `inv` against the day's minute bars: open, high, low, close equal to the cent; volume within 100 shares; turnover within
1e-4; turnover / volume inside [low, high]. A name of which one row fails is left out whole. Limit for calling the hole closed: 240/240.

### (c) Prices, volume, turnover: certified panel 2016-01-04..2025-08-29 and `panel_ext_2012_2016`, against `inv`
Differences: price by 0.01 or more, volume by more than 0.1 %, turnover by more than 0.1 % (measured rows only). Each is listed with
one class (row absent on one side / price / volume / turnover, serving provider). Limits on traded rows: price ≤ 1e-4, volume and turnover ≤ 1e-3.
The certified files are not changed. An estimated turnover (`amount_measured` false) gets a **measured** value in a separate table only if `inv` and `min`
agree on turnover within 0.1 %, both agree with our volume within 0.1 %, and turnover / volume lies inside [low, high].

### (d) Adjustment factors
The step of the factor across an ex-date (after / before), ours (Sina) against `inv` and `cry`, for ex-dates 2016-01-04..2026-07-24 on which the
stock is in the certified panel. Equal = within 1e-3; a date that a source lacks is a difference unless the step is below 1e-3.
Limit: ≥ 0.995 of our ex-dates equal in both. Ex-dates after 2026-07-24 are accepted only if `inv` and `cry` have the same
date and step (`cry` ends 2026-12-18); the others are listed as `ONE_SOURCE_ONLY`.

## 4. Rehearsal and decision
The rehearsal runs on a private copy: add (b), attach (a), recompute the limit flags with the rule in force, then `panel_integrity()`. It
reports counts of rows and flags only. Applying to the live panel is the owner's decision, with the same command as rehearsed.
Limits of the design: baostock and Tushare may both derive the flag from the same name history; A3 (notices) and A5 (prices)
are the parts independent of both. A3 with one error in 96 readable ends bounds the error rate below 5 % (one-sided 95 %).

## Amendment 1 — 2026-12-25: what (a) showed first, and how (b) to (d) are computed; committed before (b) to (d) were run
1. **A1 fails.** 42,666 of the 131,736 rows on which either source says ST differ (0.324, limit 0.02). One row is a real contradiction
   (600255.SH, 2021-03-16); 42,665 are rows that `cry` does not have: since 2021-05-17 it leaves out names delisted since. §3 counts
   an absent row as a difference, so by §3 **no Shanghai row is written**. No limit is changed. A2 to A6 are still computed with the
   notices we hold, for the record; they cannot change the decision, so the company-by-company crawl for open spans is not run.
2. B shares (900xxx) are no A shares and are left out, as §3 says.
3. (c) A row present on one side only is counted and listed apart; the shares use traded rows present in both.
4. (d) An ex-date on which the stock did not trade is moved to its first traded session after, in every source alike; steps that fall
   on one session are multiplied. `inv` has a factor per bar, so it shows a step only there.

## Amendment 2 — 2026-12-25, committed before the rows below were read
The stock "that stopped without evidence" is **600636.SH**, not 601198.SH (dated 2026-10-19 already): no bar on the 19 sessions 2026-06-01..06-26,
its delisting period (delisted 2026-06-29). The rule of (b), unchanged, is applied to these sessions too and reported apart; 240/240 stays the limit of (b).

## Result — 2026-12-25 (`runtime/data/u0/second_source/check_*.json`, `panel_rehearsal.json`)
**(a) NOT ACCEPTED; no Shanghai ST evidence is written.** 2016-01-04..2026-07-24, 4,562,675 rows.

| | value | limit | |
|---|---|---|---|
| A1 differing share | 0.3239 (42,666 rows; 1 contradiction, 42,665 absent in `cry`) | 0.02 | fail |
| A2 unknown share | 0.1413 (18,612 rows) | 0.005 | fail |
| A3 exact ends, 117 of 120 readable | 0.949; the 6 misses took effect inside a suspension (117/117 on traded rows) | 0.95 | fail |
| A4 Shenzhen against its register | precision 1.000, recall 0.99955 (77 wrong rows), unknown 0.103 | | fail (unknown) |
| A5 C1 / C2 | 0 / 0.125 | 0.005 / 0.05 | pass / fail |
| A6 | 0 of 1,966 names differ | 0 | pass |

**(b) ACCEPTED:** 240/240; 600636.SH 15/15 (2026-06-01..06-22; it was suspended on the other four sessions). The certified panel has the
same 255 bars, so its own bar (TickFlow) is what `missing_bars.parquet` holds, confirmed by the two others.
**(c) ACCEPTED:** 2016-01-04..2025-08-29, 9,502,665 rows: price 1.05e-6, volume 2.8e-4, turnover 3.2e-7; 2012..2016, 2,888,096 rows: 4.5e-6,
5.9e-4, 0. Of the 3,544 distinct rows with another volume, 3,543 have minute bars; these equal `inv` in 3,517 and only us in 1 (within 1.5 shares; recounted 2026-12-26, the first
count was not kept). 64,535 distinct empty turnovers now have a measured value apart.
**(d) NOT ACCEPTED:** 0.9618 of 35,036 ex-dates equal in both (limit 0.995); mostly `inv`'s rounding (its factor is adjusted / raw close).
Ours looks wrong on 35 ex-dates and lacks 7 (`factor_steps.parquet`). Later ex-dates: 749 accepted, 4 different, 2,899 in one source only.
`cry`'s factors end 2026-11-27, not 2026-12-18 as registered: later ex-dates can only be `ONE_SOURCE_ONLY`.

**Rehearsal.** Without dated ST the missing bars are refused, so nothing can be applied under (a). What-if on a private copy with the refused table
(`st_candidate_NOT_ACCEPTED`): +255 rows, 70,224 rows dated, `is_st` true→false on 254 rows of 13 stocks (each with a notice effective on its
first changed session), `is_limit_up` −16, `is_limit_down` −19, integrity INCOMPLETE → COMPLETE. This is no argument for the refused table:
all but 15 of the differing rows lie before the window, but the limits were set for the whole period. Only a new registration can decide on it.
