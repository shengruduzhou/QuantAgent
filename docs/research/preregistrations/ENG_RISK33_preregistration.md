# ENG_RISK33 预注册 — A 股风格因子风险模型 / fundamental-style factor risk model

本文件在任何真实数据估计之前单独提交；提交时间即证据。看到结果后不修改阈值、窗口或参数，
结果无论好坏都写入 RESEARCH.md 与 EXPERIMENT_LEDGER.md。

This study forecasts **risk only**. No return forecast, IC or strategy performance is
computed, and no setting is chosen from returns.

## 1. Hypothesis

H1: a market + seven-style cross-sectional factor model forecasts the variance of
diversified, style-tilted and minimum-variance A-share portfolios (a) with calibrated
level and (b) more accurately than a single-index model and than a Ledoit-Wolf shrinkage
covariance, strictly out of sample. Prior: a few factors capture most of the covariance
structure and models differ little for minimum-variance portfolios, more for relative
risk (Chan, Karceski & Lakonishok 1999). So better relative-risk accuracy is expected and
a lower realised minimum-variance volatility is **not** claimed, only non-inferiority.

## 2. Data

| input | path (under `/home/shanhefu/QuantAgent/runtime/data`) | sha256 (first 16) |
|---|---|---|
| certified r29 execution panel | `gold/full_universe_r29/execution_panel.parquet` | `2dd41e63a883cecf` |
| dated share capital (new; Eastmoney `RPT_F10_EH_EQUITY`, effective date + notice date, delisted names included) | `u0/pit/share_capital/share_capital.parquet` | `457564722f3f1b5a` |
| listing dates | `u0/security_master.parquet` | `d0bd61a7b4d2f7be` |
| 2015 extension panel (same builder, `--start-date 2012-01-01 --end-date 2016-12-30 --phase execution`; **not certified**) | `gold/risk_model_v1/panel_ext_2012_2016/execution_panel.parquet` | `183026a2c512155f` |

- Every read is cut at **2025-08-29** and checked with `quantagent.backtest.quarantine.check_window`.
  A forecast is scored only if its whole horizon ends on or before that date.
- The certified panel starts 2016-01-04, so it **cannot** cover 2015. 2015 is scored in a
  separate, self-contained run on the extension panel, reported as a diagnostic and never gated.
- Share-capital check made before this commit (data quality only): 171 of 171 sampled total-share
  counts (40 names × 6 dates) equal the cninfo register; listed-A counts differ by > 1% on 8.
- Segments: 2016-01-04 → 2017-12-29 burn-in and debugging only (never scored);
  **2018-01-02 → 2025-08-29 scored**. Extension run: 2012 → 2014 burn-in, 2015-01-05 → 2016-12-30 scored.
- Trust class of every number: `walk_forward_oos`, configuration fixed a priori, on
  `research_certified_panel_st_incomplete` data.

## 3. Universe and price treatment

- *Traded* row: `gap_classification == TRADED`. Suspended, unexplained-gap, zero-volume and
  `DELISTED` write-off rows carry no observation; they are missing, never zero.
- *Clean return* on `t`: traded on `t` and on the previous session. Adjusted price =
  raw close × `adjust_factor`. On a resumption day the return spans `k` sessions: it is
  excluded from betas, volatility descriptors and the factor regression, and enters
  specific risk as one observation `(cumulative return − exposures · summed factor returns)/√k`.
- *Limit-locked* close (`limit_up_status` or `limit_down_status` not FALSE): the return is a
  real mark, so it **stays** in the regression (dropping it would delete the market move of
  a crash day); the truncated part spills into later sessions as serial correlation, which
  the Newey-West terms below are there to capture. Locked names are **not** eligible for a
  test portfolio formed that day (no position can be opened at that price).
- *Covered* name: A share, ≥ 126 clean returns in the trailing 252 sessions, positive
  point-in-time share counts, every descriptor finite. The first 20 sessions after listing
  are ignored in all descriptors (no-limit days and post-IPO limit chains).
- *Estimation universe*: covered, traded on `t`, Shanghai or Shenzhen. Beijing names are
  covered but not used in estimation (30% limits, known volume-unit errors). ST names are
  **not** excluded: ST status is unknown for Shanghai before 2026-07-27, and excluding only
  Shenzhen ST names would create an exchange bias. Fewer than 500 names ⇒ error.
- A share record is usable from max(effective date, notice date); bonus/capitalisation
  issues and splits from the effective date (terms are published before the ex-date).

## 4. Model (configuration C1)

Descriptors follow CNE5 (MSCI 2013) unless marked †. Everything at `t` uses data up to the
close of `t`; the risk-free rate is ignored (≈ 1 bp/day).

| factor | definition |
|---|---|
| MARKET | 1 for every name |
| SIZE | ln(total shares × raw close) |
| NLSIZE | cube of standardised SIZE, orthogonalised to SIZE (regression weights) |
| BETA | slope on the *index* = float-cap-weighted (previous close) clean return of all Shanghai/Shenzhen names more than 20 sessions after listing; 252 sessions, half-life 63 |
| MOMENTUM | exponentially weighted (half-life 126) sum of log returns, 252 sessions†, lag 21 (CNE5: 504; the panel is too short) |
| RESVOL | 0.74 DASTD (252, hl 42) + 0.16 CMRA (12×21 sessions) + 0.10 HSIGMA (252, hl 63), each standardised first; orthogonalised to BETA and SIZE† |
| LIQUIDITY | 0.35 STOM + 0.35 STOQ + 0.30 STOA (log share turnover on listed A shares, 21/63/252), each standardised first; orthogonalised to SIZE† |
| STREV† | sum of the last 21 daily log returns (one-month return, Jegadeesh 1990) |

Standardisation: clip at median ± 5 × 1.4826 × MAD, subtract the float-cap-weighted mean,
divide by the equal-weighted standard deviation over the estimation universe, clip to ±3.

- **Factor returns**: daily WLS of clean returns on exposures of the previous session;
  weights √(float cap), capped at their 95th percentile; returns clipped to ±30% in the
  regression only. With industries (C2) the constraint is Σ (industry float cap × industry
  factor return) = 0, solved exactly by restriction; C1 needs no constraint.
- **Factor covariance** for horizon `h`: EWMA, zero mean. Volatilities half-life 84,
  correlations half-life 504; Bartlett/Newey-West terms with lag min(h−1, 5) for
  volatilities and min(h−1, 2) for correlations (Newey & West 1987), so h = 1 has none;
  scaled by `h`; ≥ 252 factor-return days; negative eigenvalues clipped.
- **Volatility regime**: multiply volatilities by √EWMA(half-life 42) of the daily
  cross-sectional mean of (factor return / 1-day forecast volatility)².
- **Specific risk**: EWMA half-life 84 of specific returns; blended with a structural
  forecast (WLS of ln σ on exposures) with weight clip((n_eff − 30)/60, 0, 1) on the time
  series; shrunk to the float-cap-weighted mean of the name's float-cap decile with q = 0.1
  (Bayesian shrinkage); same regime adjustment (float-cap-weighted, half-life 42); horizon
  variance ratio with lag min(h−1, 5) pooled within size decile, bounded to [0.5, 2].
- The half-lives 84 / 504 / 42, the lags 5 / 2 and q = 0.1 are design choices in the style
  of USE4 (Menchero, Orr & Wang 2011). I could confirm that document exists but could not
  open its text, so **no numeric value is attributed to it**. They will not be tuned.
- Not included: eigenfactor adjustment (Menchero, Wang & Orr 2012), value, quality.

**Configuration C2** = C1 + dated Shenwan level-1 industries. Run only if a dated membership
artifact (start/end dates and availability) lands during this cycle and covers ≥ 95% of the
estimation universe in every year 2016–2025; names without a dated industry are uncovered.
The 2026-05-31 `sector_map` snapshot is look-ahead and is refused. Same parameters and gates.
**N = 2 configurations at most, no other variant.** A coding error found after the first
scored run is fixed, disclosed and re-run with the same parameters.

## 5. Baselines

- **SI** single index (Sharpe 1963): the same raw BETA, float-cap-weighted index variance and
  specific variance, with identical half-lives, Newey-West, structural, shrinkage and
  regime steps. Matched machinery isolates the value of the factor structure.
- **LW** Ledoit & Wolf (2004) shrinkage to a scaled identity on the trailing 252 daily
  returns (suspended days 0; sessions before the 21st after listing filled with the index
  return, see amendment A1), × h.
- Reference only, not gated: **HS**, zero-mean EWMA (half-life 84) variance of each
  portfolio's own pro-forma trailing 252 returns. It gives no covariance matrix.

## 6. Test portfolios (formed on `t` from estimation-universe names not limit-locked)

Buy and hold over (t, t+h]; suspended names stay at the carried price; a delisted name stays
at its last price. h = 1 every session, h = 5 every 5th, h = 20 every 20th: windows never
overlap. Random draws use `numpy.default_rng([33, h, date index])`.

| family | content |
|---|---|
| RND | 50 portfolios of 50 names and 50 of 300 names, equal weight |
| STYLE_LO | top and bottom quintile of each of the 7 styles, equal weight (14) |
| STYLE_LS | top minus bottom quintile of each style (7) |
| EW / CW | equal weight / float-cap weight of all eligible names |
| ACT | EW − CW (tracking error) |
| MV | long-only fully invested minimum variance on the 500 largest float caps, solved separately under each model's own covariance (exact NNLS form) |

## 7. Metrics

- Bias statistic b = standard deviation of z = R/σ̂. For a correct forecast SE(b) ≈
  √((κ−1)/(4T)), κ = kurtosis of z.
- QLIKE L = ln σ̂² + R²/σ̂², which ranks forecasts consistently with a noisy variance proxy
  (Patton 2011); family mean per date, then the mean over dates of the difference to a
  baseline (Diebold & Mariano 1995).
- R²: two-fold cross-validated over **names** (split by symbol hash): factor returns are fitted
  on one half and explain the weighted cross-sectional variance of the other half. Comparator:
  market + raw beta under the same split.
- Intervals: 95% stationary bootstrap over dates (Politis & Romano 1994), 2,000 resamples,
  seed 0, block length from `quant_math.performance` (floor 5 for h = 1), all portfolios
  resampled jointly.
- Reported, not gated: variance-forecast R² against each baseline, b with z clipped at ±3,
  mean |12-month rolling b − 1|, unconstrained minimum variance, limit-locked names
  included, results by share of locked/suspended names, regression R², coverage by year.

## 8. Acceptance rule (all of G1–G5; certified run, 2018-01-02 → 2025-08-29)

Tolerances are a 10% volatility error widened only where sampling error demands it:
with T ≈ 1,859 / 371 / 92 and κ ≈ 6 / 5 / 4, SE(b) ≈ 0.026 / 0.052 / 0.090.

- **G1 calibration.** Family-mean b of RND, STYLE_LO, STYLE_LS, EW, CW and ACT each within
  1 ± 0.10 (h = 1), 1 ± 0.12 (h = 5), 1 ± 0.20 (h = 20); and at h = 1 and 5 at least 80% of the
  individual STYLE_LO and of the STYLE_LS portfolios within 1 ± 0.15.
- **G2 accuracy.** Mean QLIKE difference (model − baseline), equal weight on those six families:
  against SI **and** against LW, 95% interval entirely below 0 at h = 1 and h = 5, and point
  estimate ≤ 0 at h = 20. In addition no single family has an interval entirely above 0
  against either baseline at h = 1 or 5.
- **G3 structure.** Cross-validated R² minus market + beta: 95% interval of the mean above 0.
- **G4 optimised portfolios.** b of the model's MV portfolio within 1 ± 0.20 (h = 1, 5) and
  1 ± 0.25 (h = 20); realised daily volatility of the model's MV divided by that of the SI and
  of the LW MV: upper 95% bound ≤ 1.05 for each.
- **G5 stress.** At h = 1, family-mean b of RND, STYLE_LO, EW, CW and ACT at most
  1.25 in 2018-01-02 → 2018-12-28, 1.40 in 2020-01-20 → 2020-04-30, 1.50 in
  2024-01-02 → 2024-02-29 (10% tolerance + 1.96 SE at T ≈ 243 / 66 / 37, κ = 6), and the six-family
  QLIKE difference not significantly above 0 against either baseline in any window.
  2015-06-15 → 2016-02-29 is reported from the extension run, not gated.

## 9. Decision

- All gates pass ⇒ `quantagent.risk` factor model becomes the single source for risk
  forecasts (ARCHITECTURE.md) and its artifact is stamped `ACCEPTED`.
- Any gate fails ⇒ the artifact is stamped `REJECTED`, loading it requires an explicit
  opt-in, nothing consumes it, and the failing numbers are reported.
- C2 replaces C1 only if C2 passes every gate and its six-family QLIKE is significantly below C1's
  at h = 1 and h = 5.
- Nothing here changes costs, metrics or any governed number.

## 10. References (existence checked 2026-12-22)

- MSCI (2013), *Barra China Equity Model (CNE5) Descriptor Details* — text read.
- Menchero, Orr & Wang (2011), *The Barra US Equity Model (USE4): Methodology Notes*, MSCI — listing only.
- Menchero, Wang & Orr (2012), Improving Risk Forecasts for Optimized Portfolios, *FAJ* 68(3), 40–50.
- Sharpe (1963), A Simplified Model for Portfolio Analysis, *Management Science* 9(2), 277–293.
- Ledoit & Wolf (2004), A well-conditioned estimator for large-dimensional covariance matrices, *J. Multivariate Analysis* 88(2), 365–411.
- Chan, Karceski & Lakonishok (1999), On Portfolio Optimization: Forecasting Covariances and Choosing the Risk Model, *RFS* 12(5), 937–974.
- Newey & West (1987), *Econometrica* 55(3), 703–708.
- Patton (2011), Volatility forecast comparison using imperfect volatility proxies, *J. Econometrics* 160(1), 246–256.
- Diebold & Mariano (1995), Comparing Predictive Accuracy, *JBES* 13(3), 253–263.
- Politis & Romano (1994), The Stationary Bootstrap, *JASA* 89(428), 1303–1313.
- Jegadeesh (1990), Evidence of Predictable Behavior of Security Returns, *J. Finance* 45(3), 881–898.
- J.P. Morgan/Reuters (1996), *RiskMetrics Technical Document*, chapter 5 — text read: decay 0.94 for daily data (added with A4).
- Shenwan Hongyuan Research (2021-08-20), 申万行业分类标准 2021 版说明 — abstract read on Sina Finance; the original PDF refused access (added with A3).

## 11. Amendments

- **A1 (2026-12-22, before any model or baseline had been run on a scored date).** The LW fill
  originally covered only the days before listing, which would have left post-IPO limit chains
  in the baseline's window while the model ignores a name's first 20 sessions. The baseline now
  gets the same IPO rule. This can only help the baseline. Up to this point the model code had
  been run once on the burn-in segment (ending 2017-12-29) to check that it executes; no
  portfolio was formed and no forecast was scored.
- **A2 (2026-12-22, after the certified run C1, before any extension-run number).** In the
  2015 crash fewer than 300 names were off their price limit on some days, so a 300-name
  random portfolio could not be drawn and the extension run stopped. RND now draws
  min(300, eligible) names. The certified run never met this case and is unaffected.
- **A3 (2026-12-22, after C1 was scored and rejected; before industry coverage was measured and
  before any C2 score).** Industry history and its use in C2.
  - *Source*: Shenwan's own file `StockClassifyUse_stock.xls` (symbol, inclusion date 计入日期, code,
    last-edit time 更新日期), plus Shenwan's 2014 and 2021 code tables. Rows dated after 2025-08-29
    are dropped.
  - *Availability*: the edit time is refreshed without a change of code (122 rows between the
    2026-09-21 and 2026-12-22 copies, none with a new code), so it is only an upper bound. A row is
    usable from the earlier of its edit time and inclusion date + 31 days. The 31 days are an
    assumption, not evidence. Exception: Shanghai/Shenzhen rows of the 2021-07-30
    reclassification are usable from 2021-07-31, the day Shenwan announced it on its website
    (Shenwan, 2021-08-20 note). First session on the new system: 2021-08-02.
  - *Systems*: the 2014 system applies from 2014-02-21 + 31 days, the 2021 system from
    2021-07-31, for every name at once. Level-1 names carry their system, so one cross-section
    never contains both. A code kept across a switch counts only if the new table contains it.
    Rows before 2014 use a system without a published table here and are not named.
  - *Unknown*: a name with no usable dated industry on a date is **excluded** (uncovered), as
    registered in section 4. No "unknown" factor is created and nothing is filled from a snapshot.
  - *Reclassification*: the old and new industries are different factors, and a new one has no
    history on the day it starts. C2 is therefore two estimation chains with identical
    parameters. A forecast made at `t` comes from the chain of the system in force at `t`; that
    chain re-expresses earlier sessions in its own system. For an earlier session `s`, a name whose
    old level-1 at `s` equals its old level-1 just before the switch takes its own first
    new-system industry; otherwise it takes the most frequent new level-1 among names that held
    the same old code just before the switch (then the same 4-digit, then 2-digit prefix; ties
    to the lowest code; none ⇒ excluded). This uses the new system only in forecasts made after
    its publication, so it is not back-dated. The 2012-2016 diagnostic uses the same rule for the
    2014 switch and stays ungated.
- **A4 — WITHDRAWN 2026-12-23 (see A6): never run, C3 and E0 will not be scored.** Reasons: section 4
  registered N = 2 at most and no other variant; the idea was tuned on windows already scored; its
  trigger omitted G2. Text kept as written:
  **(2026-12-22, same moment). Configuration C3 = C2 + faster volatility regime.** The idea comes
  from **having seen C1 fail in 2020 and early 2024**. Those windows are searched for C3, and so is
  the rest of 2018-2025: C1's worst days there (2024-09-27, 2024-10-08, 2025-04-07 among
  them) and the serial correlation of its squared standardised returns (about 0.2 at lags 1-2,
  near 0.05 at lag 5) were looked at first. Passing G5 is therefore not independent evidence for C3.
  - *Only change*: the half-life of both volatility-regime multipliers, 42 → ln 0.5 / ln 0.94 =
    11.2 sessions, the published RiskMetrics decay for daily data. No other value will be tried.
  - *Run only if* C2 passes G1, G3 and G4 and fails G5. A uniform volatility multiplier cannot
    repair a covariance-structure failure, and if C2 passes every gate C3 is never run.
  - *Evidence outside the search, required first (E0)*: a style-only extension panel, 2005-01-04 →
    2011-12-30, same builder, uncertified; no configuration has been scored on it. Score C1
    with half-life 42 and 11.2 on 2007-01-04 → 2011-12-30. E0 passes if the six-family QLIKE
    difference (fast − base) has its 95% interval entirely below 0 at h = 1 and not entirely
    above 0 at h = 5 and h = 20. The 2008 bias of both is reported. E0 fails ⇒ C3 is dropped unscored.
  - *Acceptance*: E0 **and** G1-G5, every threshold unchanged. The verdict must repeat that
    2018-2025 was searched.
  - *Count*: at most **N = 3** configurations on the certified window (C1, C2, C3; section 4 said 2)
    plus the E0 comparison. No further configuration.
- **A5 (2026-12-22, same moment). What the factor model must add to HS** (EWMA of the portfolio's
  own pro-forma returns). HS needs no covariance matrix, so accuracy on a fixed portfolio is
  the least that complexity must buy. Reported for C2 (and C3), **not gating**; the C1 values of
  item 1 are already known (h = 1: −0.036 [−0.084, −0.001]; h = 20: +0.052 [−0.017, 0.112]).
  1. *Fixed portfolios*: QLIKE model − HS, six-family and per family. Worth it if the six-family
     interval is below 0 at h = 1 and 5 and not above 0 at h = 20.
  2. *Optimised portfolios*: for the model's own MV portfolio, bias of the HS and of the model
     forecast and their QLIKE difference. Here HS is contaminated, because the weights were chosen
     on the same history. Worth it if the interval is below 0 at h = 1.
  - Reading: 1 and 2 hold ⇒ use the model for limits and optimisation. Only 2 ⇒ optimisation and
    attribution only; HS for portfolio-level limits. Only 1 ⇒ no use in an optimiser. Neither ⇒
    recommend against it even if every gate passes. No reading overrides a failed gate.
- **A6 (2026-12-23, after an independent audit confirmed the C1 rejection; before any code change and
  before any C2 number).** The auditor rebuilt regression, covariance, minimum variance and bootstrap
  separately, reproduced the gate numbers and found no look-ahead.
  - *Code defects to fix first, nothing else changes*: (1) an industry that appears or disappears
    mid-sample aborts the estimation; (2) the C2-versus-C1 rule of section 9 is not implemented and
    ACCEPTED could be stamped on G1-G5 alone; (3) a reclassification published late uncovers the name
    from the old end date, which leaks the coming change: the old industry is now carried until the new
    row is usable, and an end date equal to the next start date is legal; (4) minimum-variance
    returns, a portfolio-membership hash and the validator commit are not saved.
    C1 is then re-run; **every gate number must equal run 1**, otherwise work stops.
  - *C2 versus C1 (section 9)*: C1, estimated as always, forecasts exactly C2's portfolios on
    C2's names. Paired six-family QLIKE difference C2 − C1, seed 0; its 95% interval must lie below 0 at
    h = 1 **and** h = 5. ACCEPTED needs this and G1-G5.
  - *G2 is stricter for C2*: at h = 1 and 5, against SI and LW, the seed-0 upper bound **and** the median
    upper bound over bootstrap seeds 0-99 must both be below 0 (C1's h = 5 margin was seed noise: the
    auditor's median is +0.0055, 95 of 100 seeds positive). Pooling, seed 0 and start phase 0 stand.
    The five start phases of h = 5 are reported, not gating.
  - *Reclassification (A3)*: the two chains stand. Clarification: a name's "own first new-system industry"
    is the one in force on the **first session** of the new system; a later one would be look-ahead.
    A cross-section holding two systems is an error. The 2012-2016 diagnostic is not run for C2:
    the table has no named industries before 2014-03-24.
  - *Sensitivities*: C2 is scored once with the 31-day rule, then with 1 and 183 days. These are
    reported and cannot change the verdict.
  - *Count*: N = 2 configurations (C1, C2). A5 applies to C2 only.
  - *Expected beforehand*: C2 probably **fails G5**. The factor volatility multiplier averages over
    all factors, so many industry factors dilute a market-wide shock: with 31 random placebo industries
    the auditor saw the February 2024 multiplier fall from 1.60 to 1.09 and the equal-weight bias rise
    from 1.97 to 2.34. This is the registered design and is not changed.
  - *Recorded opinion*: the auditor considers the 2024 limit of 1.50 too tight for any standard-horizon
    model. The limit does not move.

## 12. Results (final)

Certified window 2018-01-02 → 2025-08-29, T = 1,859 / 371 / 92, N = 2 configurations,
`walk_forward_oos`, `research_certified_panel_st_incomplete`; 95% intervals. After the code
fixes C1 was re-run (run 4): all 3,028 reported numbers are bit-identical to run 1. An
intermediate run 3 differed in the last floating-point bit (≤ 2e-15) through a memory-layout
change in the fix; that was corrected before C2 was built. C2 was scored once.

| | C1 | C2 |
|---|---|---|
| **Verdict** | **REJECTED** (G2, G4, G5) | **REJECTED** (G4, G5, not better than C1) |
| G1 calibration | pass, 1-day bias 0.93-1.01 | pass, 0.94-1.05 |
| G2 vs LW, h = 1 | −0.144 [−0.285, −0.052] | −0.123 [−0.227, −0.052] |
| G2 vs LW, h = 5 | **−0.133 [−0.326, +0.0003]**, seed median +0.0055 | −0.136 [−0.292, −0.013], seed median −0.0148, 0 of 100 seeds ≥ 0: pass |
| G3 cross-validated R² | 0.091 (market + beta 0.031): pass | 0.163: pass |
| G4 realised MV volatility vs SI | **1.071 [0.990, 1.151]** | **0.998 [0.927, 1.072]** |
| G4 realised MV volatility vs LW | **1.135 [1.079, 1.189]** | **1.058 [1.014, 1.098]** |
| G5 bias 2018 / 2020 / 2024, EW | 1.11 / **1.43** / **1.97** | 1.14 / **1.43** / **2.30** |
| C2 − C1, same portfolios, h = 1 | | **+0.022 [−0.007, +0.063]** |
| C2 − C1, same portfolios, h = 5 | | **−0.003 [−0.037, +0.039]** |

- *Industries* add cross-sectional fit and remove more than half of the G4 excess, but forecasts are not
  better. The registered expectation held: the February 2024 factor multiplier peaks at 1.13 instead
  of 1.61, and January-February 2024 accounts for the whole 1-day loss to C1 (+0.0001 without it, post hoc).
- *A5, own-history EWMA (HS)*: fixed portfolios h = 1 −0.014 [−0.038, +0.008], h = 5
  −0.029 [−0.090, +0.019], h = 20 +0.057 [0.007, +0.106] (significantly worse); the model's own
  minimum-variance portfolio, h = 1 −0.086 [−0.205, +0.018]. **Neither condition holds**, so the registered
  reading is to recommend against the model even apart from the gates.
- *Sensitivity to the assumed publication lag* (reported only):

| lag, days | failed | C2 − C1, h = 1 | C2 − C1, h = 5 | vs LW, h = 5 | MV volatility vs LW | 2024 EW bias |
|---|---|---|---|---|---|---|
| 31 (registered) | BETTER_THAN_C1, G4, G5 | +0.022 [−0.007, +0.063] | −0.003 [−0.037, +0.039] | −0.136 [−0.292, −0.013] | 1.058 [1.014, 1.098] | 2.30 |
| 1 | BETTER_THAN_C1, G4, G5 | +0.022 [−0.007, +0.064] | −0.003 [−0.037, +0.039] | −0.136 [−0.292, −0.013] | 1.058 [1.014, 1.098] | 2.30 |
| 183 | BETTER_THAN_C1, G4, G5 | +0.022 [−0.007, +0.064] | −0.003 [−0.037, +0.039] | −0.136 [−0.292, −0.013] | 1.059 [1.015, 1.099] | 2.31 |

- *Which simple estimator is least bad* (from the saved C1 scores, no tuning; mean |bias − 1| over the
  six families at h = 1 / 5 / 20, then the share of the 15 G5 bias checks passed):
  **HS 0.05 / 0.11 / 0.07, 5 of 15**; LW 0.16 / 0.21 / 0.16, 2 of 15; SI 1.05 / 1.18 / 1.24, 4 of 15
  (its bias for dollar-neutral portfolios is about 4). HS still under-forecasts: equal-weight bias
  1.06 at h = 1 overall, 1.52 in early 2020 and 2.32 in early 2024. For reference C1 is 0.02 / 0.04 / 0.02, 6 of 15.
- *Code*: the model was removed from the tree after the rejection. The last version that produced these
  numbers is commit `6bf2555`; it rebuilds the full history in about a minute, so the model artifacts are
  not kept. The reports and daily scores stay in `runtime/reports/risk_model/ENG_RISK33/`. The dated
  industry lookup moved unchanged to `quantagent.data.ashare.industry_sw.industry_codes`.
- *Second check*: the lead recomputed the stress bias, the paired QLIKE differences and the realised
  minimum-variance volatility ratios from the stored daily scores with a separate bootstrap; every point
  estimate agrees and none of the recomputed comparisons changes its verdict.
