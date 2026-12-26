# QuantAgent External Quant Foundations / 外部基础设计与取数来源

> Status: pinned design/research references.  Agents (including Claude/Codex) should
> open the URLs below on the web before changing data contracts, factor fusion,
> model comparison, or the A-share market workbench.  Do not infer current API
> fields from this note when the official contract can be checked directly.

## 1. Fuyao / HiThink — primary official A-share data reference

Read in this order:

1. https://fuyao.aicubes.cn/llms.txt
2. https://fuyao.aicubes.cn/llms-full.txt
3. https://fuyao.aicubes.cn/docs/
4. https://fuyao.aicubes.cn/docs/api-reference/overview/
5. https://fuyao.aicubes.cn/
6. https://github.com/HiThink-Tech/Financial-API (since 2026-12 under `Hithink-Tech-Org`; the old address redirects)
7. https://github.com/HiThink-Tech/Financial-API/tree/main/docs/api
8. https://github.com/HiThink-Tech/Financial-API/tree/main/examples/inspirations
9. https://github.com/HiThink-Tech/Financial-API/tree/main/examples/inspirations/01-stock-overview

Credential contract:

- Environment variable: `HITHINK_FINANCE_API_KEY`.
- REST header: `X-api-key`.
- Never commit, print, persist in Runtime artifacts, or pass the key in prompts.
- Existing TickFlow / Google keys are independent credentials and do not replace
  the HiThink/Fuyao key.

Re-read 2026-12-25 (commit `cb34999d40` of 2026-12-23): money flow by order size (`/api/a-share/capital-flow/*`) is still
reserved for the vendor's own client; the credential leak fixed on 2026-12-18 was in its Python `marketdb` package, which
QuantAgent does not use. Re-read 2026-12-27 (commit `cb8ea21d0a` of 2026-12-25; `llms.txt` `702b6a8f…`, `llms-full.txt`
`734c288e…`): only the vendor's command-line tool and its plug-in changed.

Data responsibility in QuantAgent:

| Capability | Preferred source | Rule |
| --- | --- | --- |
| A-share daily snapshot / per-symbol daily history | TickFlow primary, Fuyao official fallback | raw/unadjusted is canonical market-panel input; adjusted view is separate |
| Full-market ~10y daily history | Fuyao Market Dump | do not loop over ~5000 symbols |
| Full-market recent daily increment | Fuyao `daily-k-10d` dump | UPSERT by `(thscode, date_ms)` |
| Full-market corporate-action events | Fuyao adjustment-factor dump | apply events as-of; do not fabricate daily factors |
| Financial statements | Fuyao / existing PIT providers | `available_at = report_date_ms`, never `period_end_ms` |
| Valuation / index / sector / fund / limit-up / hot-list / abnormal-trade data | Fuyao where public capability exists | capability probe first; retain provenance |
| Minute K / tick / depth | TickFlow | Fuyao public capability currently does not include these |
| News / announcement full text / research reports | existing evidence/news pipeline | Fuyao public capability currently does not include full text |
| Qlib research dataset / handler / workflow baseline | Qlib | fit learnable processors only on the training interval |
| Dated ST / risk-warning state | SZSE short-name register (SZSE); SSE/BSE from 2026-07-27: dated TickFlow full-universe name snapshots + cninfo announcements and dated short names (ENG_ST31) | re-read 2026-11-24: Fuyao K-line, snapshot and Market Dump carry no name, ST flag or limit ratio, and `stock-basics` is "敬请期待"; Qlib has no ST history. Never infer ST from price bands |

Market Dump endpoints currently pinned by the upstream API contract:

- `GET /api/dump/market-dumps/daily-k/download-url`
- `GET /api/dump/market-dumps/daily-k-10d/download-url`
- `GET /api/dump/market-dumps/adjustment-factors/download-url`

The presigned URL is short-lived capability data: obtain it immediately before
streaming the file and never persist or log it.

## 2. Qlib — AI quant workflow / processor reference

- https://github.com/microsoft/qlib
- https://qlib.org.cn/en/latest/
- https://qlib.org.cn/en/latest/reference/api.html

Re-read 2026-12-25 (0.9.8, commit `8a16503731`): changes since October concern loading artifacts and executing code named in a
config. QuantAgent loads no Qlib artifacts or configs. Re-read 2026-12-27: unchanged. ALPHA_C37's GRU takes its settings from
the public example at that commit (`examples/benchmarks/GRU/workflow_config_gru_Alpha360.yaml`, last changed 2023-07-14, MIT
licence): written down one by one in the program, no Qlib code is run.

QuantAgent rules derived from the Qlib workflow:

- Distinguish raw data, inference processors, and learn-only processors.
- Any processor with learned parameters (normalisation, imputation statistics,
  feature selection, PCA, encoding, calibration, etc.) is fit on the training
  interval only, then applied unchanged to validation/test/live rows.
- Dataset segment boundaries do not make a globally pre-fit transformer safe.
- Store fitted processor state with the model artifact so inference uses the
  identical transformation.

## 3. Asset-pricing and factor-model foundations

### Classical pricing / cross-sectional factors

- Sharpe (1964), *Capital Asset Prices: A Theory of Market Equilibrium under Conditions of Risk*  
  https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1964.tb02865.x
- Black & Scholes (1973), *The Pricing of Options and Corporate Liabilities*  
  https://www.cs.princeton.edu/courses/archive/fall09/cos323/papers/black_scholes73.pdf
- Fama & French (1992), *The Cross-Section of Expected Stock Returns*  
  https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1992.tb04398.x
- Carhart (1997), *On Persistence in Mutual Fund Performance*  
  https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1997.tb03808.x

### Formulaic alpha / ML asset pricing / platform workflow

- Kakushadze (2016), *101 Formulaic Alphas*  
  https://arxiv.org/abs/1601.00991  
  https://arxiv.org/pdf/1601.00991
- Gu, Kelly & Xiu (2020), *Empirical Asset Pricing via Machine Learning*  
  https://academic.oup.com/rfs/article/33/5/2223/5758276
- Yang et al. (2020), *Qlib: An AI-oriented Quantitative Investment Platform*  
  https://arxiv.org/abs/2009.11189  
  https://arxiv.org/pdf/2009.11189

### Published predictors on Chinese data (Cycle 33 survey, 2026-12-27)

The hybrid model (ALPHA_C37) takes its published items from two fixed lists, whatever their record: Hou, Xue and Zhang's
anomalies as defined for China in Hou, Qiao and Zhang 2024 (appendix B), and Green, Hand and Zhang's characteristics as defined
for China in Leippold, Wang and Zhou 2022 (appendix C). Links and what each source is used for:
[`ALPHA_C37_preregistration.md`](research/preregistrations/ALPHA_C37_preregistration.md) §11.

## 4. Nonlinear multi-factor model contract

Do **not** call every non-linear optimisation a nonlinear factor model.
QuantAgent keeps these model classes distinct:

1. `linear_additive`: `sum(w_j * x_j)`.
2. `rank_weighted_additive`: `sum(w_j * rank_t(x_j))`; cross-sectional rank is
   nonlinear in each raw value but the factor blend remains additive.
3. `factor_nonlinear_transform`: `sum(w_j * f_j(x_j))`; splines/buckets remain
   additive across factors.
4. `factor_interaction`: explicit `x_i * x_j` or equivalent conditional terms.
5. `regime_interaction`: `x_j * market_state_t`.
6. `nonlinear_learner`: tree / boosted tree / neural learner that can represent
   interactions directly.
7. `ensemble`: combines fitted models; ensembling additive models does not by
   itself create cross-factor interaction.

Research protocol:

- Baseline and nonlinear arms must share identical PIT rows, folds, labels,
  transaction costs, tradability constraints and evaluation windows.
- Pair/interactions are selected **inside each training fold** only.
- Preprocessing statistics are fit **inside each training fold** only.
- Hyperparameters/interaction sets are selected only on selection folds.
- Final holdout is read once and never used to choose an arm.
- Use purged walk-forward with effective gap at least the label horizon and the
  configured embargo.
- Factor lists are fail-closed against `forward_return*`, `future_return*`,
  `label*`, `target*` and equivalent label columns.
- Financial features become observable at disclosure time (`report_date_ms`).
- Report OOS RankIC/ICIR and economic metrics after costs; do not promote an arm
  because of in-sample fit.
- Keep interaction gains incremental versus the additive baseline. Complexity
  must pay for itself out of sample.

Relevant repository implementation:

- `src/quantagent/models/interactions.py`
- `src/quantagent/research/model_comparison.py`
- `src/quantagent/training/splitters.py`
- `src/quantagent/fusion/search.py`
- `src/quantagent/cli/fusion.py`

## 5. A-share market workbench reference

Primary information-architecture reference:

- https://github.com/HiThink-Tech/Financial-API/tree/main/examples/inspirations/01-stock-overview

Use the structure, not another company's branding.  QuantAgent keeps ATLAS/VNext
semantic tokens and A-share red-up/green-down semantics.

Required workbench hierarchy:

- identity + code + data timestamp + source + adjustment basis;
- latest price / change and a compact metric strip;
- dominant candlestick chart with MA20/MA60/MA120;
- linked volume;
- interval return / rolling drawdown / average turnover metrics;
- crosshair, zoom, pan and retained window state;
- evidence / decision / risk inspector beside the dominant chart where relevant;
- explicit unavailable states; no fabricated data.

The research/replay product may add QuantAgent-only layers (trade markers, factor
attribution, model score, decision chain and T+1 analysis), but these should not
obscure the basic market-reading hierarchy above.

## 6. PIT data-flow invariant

For a decision timestamp `t`, every model input row must satisfy:

```text
available_at <= t
```

and every learned transformation/model parameter used at `t` must have been fit
only from observations whose training information set is strictly before the
corresponding validation/test realization after purge + embargo.

Minimum provenance on persisted data rows/artifacts:

```text
source
source_endpoint
retrieved_at
available_at
quality_status
```

A provider switch inside one symbol history is a `SourceBoundary`; do not splice
vendors silently.  Missing evidence is `BLOCKED_BY_DATA`, not a synthetic fill.

## 7. PIT fundamentals / consensus sources（Cycle 32 desk research，2026-11-25）

用途：ROADMAP P1-1 若判定日频量价 long-only 无成本后 edge，研究转向基本面/一致预期数据。
以下为当日网页核对结论（WebFetch 摘要级；字段级结论须在实际接入前用 live probe 复核）。

| 来源 | 可用于 PIT 的时间戳 | 结论 |
|---|---|---|
| Fuyao `financials` / `financial-indicators` | `report_date_ms`（标"披露日"），但文档所有示例中都等于 `period_end_ms`，且文档称无独立公告日字段 | **`available_at` 未被证明**：在 live probe 证明晚披露公司的 `report_date_ms ≠ period_end_ms` 之前，按 period end 处理并 fail closed；报表字段很薄（资产负债 7 项、现金流 6 项）；无预测/一致预期端点；估值仅最新快照；行业为同花顺当期成分 |
| TuShare Pro `income`/`balancesheet`/`cashflow`/`fina_indicator` | `ann_date`、`f_ann_date`；`report_type`(1–12)、`update_flag` 标记更正 | 首选候选；需 2000 积分；只用首次公告行，防止更正行覆盖原值 |
| TuShare `forecast` / `express` | `ann_date`、`first_ann_date` | 2000 积分（vip 版 5000） |
| TuShare `report_rc`（卖方盈利预测，2010 起） | `report_date` | 2000 积分仅试用 10 次/日；8000 积分 10 万次/日；可做预测修正广度/盈余意外 |
| TuShare `index_member_all`（申万三级） | `in_date` / `out_date` | 2000 积分；可替代当期快照行业图（ROADMAP P2-4）；申万重分类是否回溯未核实 |
| 申万研究所 `StockClassifyUse_stock.xls`（`akshare.stock_industry_clf_hist_sw`） | 计入日期（生效）；更新日期只是最后编辑 | **已接入**（2026-12-22，`pit/industry_sw/`）：含退市公司，2014 与 2021 两套代码可分开；部分服务器 TLS 证书链不全，保持校验并重试 |
| 巨潮 `p_stock2110`（`akshare.stock_industry_change_cninfo`） | 变更日期 | 行业的独立核对源；部分旧代码被回填到更早日期，不作主源 |
| AkShare 新浪/同花顺报表 | 只有报告期，无公告日 | 单独使用**不 PIT 安全** |
| AkShare 东财 datacenter（`stock_yjyg_em`/`stock_yjkb_em`/`stock_yysj_em` 含实际披露时间） | 公告日期 | 主机为 data.eastmoney.com（非 push2），本机可达性未测 |
| 巨潮 `stock_zh_a_disclosure_report_cninfo` | 公告时间 | 可作公告日的独立交叉核对；使用条款/robots 未核实 |

文献（已核对出处）：Liu, Stambaugh & Yuan (2019) "Size and value in China", *JFE* 134(1):48–69,
doi:10.1016/j.jfineco.2019.03.008 —— 剔除最小 30% 壳价值股，EP 吸收 B/M；Truong (2011) *JIFMIM*
21(5):637–661, doi:10.1016/j.intfin.2011.04.002 —— 1994–2009 年 A 股 PEAD，多空约 9–9.5%/年；
Leippold, Wang & Zhou (2022) *JFE* 145(2):64–82, doi:10.1016/j.jfineco.2021.08.017 —— 流动性是最强
预测变量，小盘短周期可预测性受散户主导（全文未能打开，量级未核实）。三者都是**多空或毛收益**证据，
不能直接推出 long-only、T+1、散户成本下的净收益。

待用户确认：TuShare 账户积分档位（决定 1–3 项是否可行，属付费服务决策）。
