# 数据 / Data

有哪些表、谁可以读、单位与可用时点、还剩哪些错。怎样发现、怎样复核见 [HISTORY](audits/HISTORY.md) 与预注册文件。
路径 `u0/`、`pit/`、`gold/`、`panel/` 分别指 `runtime/data/u0/`、`runtime/data/u0/pit/`、`runtime/data/gold/`、`runtime/data/u0/panel/`。
工作站的“数据来源”（`/runtime?view=sources`）按 `configs/data_sources.json` 显示研究用的表：新增一张表或换了版本，也要改它。

## 0. 现状一览 / Status（2026-12-26）

### 数据血缘 / Lineage

```
TickFlow(adjust=none)、腾讯 / 新浪 / 东财（逐响应判定单位）─> u0/panel/daily_bars_raw.parquet（原始日线）
  + 复权因子、分红送转、停牌、ST、证券主表 ─> scripts/build_u0_full_universe_gold.py ─> gold/full_universe_r29/、full_universe_r33/
      {execution_panel（原始价 + ca_* 分红送转 + 三态涨跌停/ST/停牌）, adjusted_market_panel, dataset, labels（delay-1）}
      ─> 规范评估器 scripts/baseline_protocol.py、因子实验室、audit-nonlinear-factors、策略实验室（默认都是 r29）
```

v7 银层面板 `runtime/data/v7/silver/market_panel`：盲测流程、旧 v8.9 blend 与部分 v8 命令仍在读（ROADMAP P1-5）。2026-05-19 之前 **REFUTED**：qlib_rescaled、akshare qfq 与东财“手”拼接，价格非原始、成交量单位混杂、ST 为今日名单广播（前视）。
价格的口径（2026-12-26 实测，对 U0 原始价）：`akshare:sina` / `akshare:east_money`（2020-09-28 → 2026-05-18）收盘是取数时点（2026-05 前后）基数的前复权价，成交量与成交额是原始值，
两者相除得到的均价与收盘不在同一尺度（600188.SH 2024-07-05：面板收盘 15.65、原始 23.31、成交额/成交量 23.25；002594.SZ 2021 年面板/原始 = 0.32）；`qlib*`（2020-09-25 及以前）是另一套复权价、成交量被改标、无成交额；
2026-05-19 起的 `tickflow*` 行是原始价。所以这张面板在 05-19 之后的除权日有缺口、之前没有。需要一个尺度时用 `u0/panel` 原始日线 + 05-19 后的行 + 复权因子（`factors/chart_formula.one_scale`）。

### 各表现状 / Freshness

| 数据 | 截至 | 状态 |
|---|---|---|
| U0 原始日线 `panel/daily_bars_raw.parquet` | 2026-07-24 | 冻结；没有定时更新 |
| 认证面板 r29、r33 | 2026-07-24 | 冻结；研究只用 ≤ 2025-08-29（隔离窗见 GOVERNANCE） |
| v7 银层面板（含盲测窗） | 每日 06:00 追加 | INCOMPLETE（ROADMAP P0-4）；沪市 2026-05-19→07-24 的 ST 没有带日期证据（§5） |
| 续接日线与续接执行面板 `panel/extended/` | 2026-12-22 | INCOMPLETE；在 FRESH 窗内，只许校验 |
| 复权因子、分红送转 `pit/` | 因子至 2026-07-24；分红送转的除权日至 2026-08-03 | 认证面板所用，不得覆盖 |
| 指数逐日开高低收 `u0/index_levels/` | 2026-12-25 | 个股页的公式读；按需运行 `u0_index_levels.py` |
| 续到前向期的同两张表 `u0/pit_2026-12-26b/` | 2026-12-25；已公告的除权日至 2027-01-06 | 续接执行面板与网页纸面账户读（`paper_market.py`，每个完整的 `u0/pit*/`）；盲测评估未接入 |
| ST 区间 `pit/st_pit_evidence.parquet` | 每日 06:00 | 深市 2016 起；沪/北 2026-07-27 起 |
| 退市 `pit/delisting_fresh/`，停复牌 `pit/suspension_exchange/` | 每日 06:00 | 退市 371 条（冻结表 `pit/delisting_intervals.parquet` 361 只、367 行）；深市停牌登记没有完整读过（§5） |
| 巨潮停复牌名单 `pit/halts_cninfo/` | 对账前按需 `u0_cninfo_halts.py read` | 按日的新停牌与复牌，由报表 1798 的 2026-04 至 06 逐日接起；深市登记读不到时供 ENG_EOD5 用（2026-12-28 起的交易日），不进面板；过去日子是事后读的 |
| 交易日历 `pit/trading_calendar.parquet` | 2027-12-31 | 2027 年的 243 日由上交所通知推导，待新浪核对（§5） |
| 股本 `pit/share_capital/`、申万行业 `pit/industry_sw/` | 2025-08-29 | 按需运行 `u0_share_capital.py`、`u0_industry_sw.py`，再由 `u0_company_table_checks.py` 在表旁写 `checks.json` |
| 旧行业图 sector_map | 2026-05-31 快照 | 缺 1,924 个认证证券；当期快照 = 前视，只可用于归因 |
| FUND_F33 每月输入 `u0/pit_<信号日>_fund_forward/`、`u0/fundamentals/fwd_<信号日>/` | 按月 | `fund_forward.py inputs` 每次写新文件夹 |

**股本历史**：东财 F10 股本结构（含退市公司），168,450 行。可用时点 = max(生效日, 公告日)，送转、拆分取生效日。修订不留旧版本。含未上市公司的占位代码（`A` 开头）与换码前的旧代码 ⇒ 只能按主表代码经 `shares_asof` 取用。

**前向期的复权因子与分红送转**（新浪，`scripts/u0_pit_intervals.py factors | dividends`，更新步骤见 OPERATIONS.md §1）：`pit_2026-12-26b/`（因子 73,018 行、5,953 只；分红送转 58,887 行、5,810 只）= `pit_2026-12-26/` 加其后上市的股票。

- 旧表 `pit/` 覆盖的日期一律用旧表。已知两处新旧不同：603883.SH 2024-06-27 每股现金旧 0.66、新 0.50（因子支持 0.66）；000089.SZ 六行因子相差至多 0.97%。
- `rights_ratio` 列是**转增**（免费的股份），不是配股。
- **记录与因子对不上时按因子入账**，规则同认证面板。2026-07-24 之后可比的 1,249 条中 1,242 条相差在 0.2% 以内；按记录入账而相差更多的：000703.SZ 0.50%、688663.SH 0.42%、603093.SH 0.29%；
  按因子入账的：300980.SZ、301237.SZ、000972.SZ（2026-12-14 重整转增，股份不归原股东）。
- 北交所的分红行约八成没有数值，表中写作 0（来源页面给 0，`quality_status` 仍为 OK），不是零分红（旧表也是）⇒ 除权按因子计（`ca_basis = factor_value_equivalent`）。

**FUND_F33 每月输入**：2026-07-26 以后上市的公司，其 2026 年中报与三季报不在 `v6_20261226a`，由 `inputs` 补入（301699.SZ 没读出净利润）。巨潮会在原日期下给公告换编号（688012.SH、000761.SZ 三季报），程序列名并保留原读数。

### ST / 风险警示证据（ENG_ST30、ENG_ST31、ENG_ST33）

- **契约**：`quantagent.data.providers.st_pit` 区间表（`symbol, start_date, end_date(含), is_st, available_at`），ST 与非 ST 都必须显式给出；
  缺行即拒绝，不把“没有记录”读成“不是 ST”。默认 `pit/st_pit_evidence.parquet`，`QUANTAGENT_HISTORICAL_ST_PATH` 可覆盖。
- **深市**：交易所简称变更登记（`akshare.stock_info_sz_change_name`，2016 起），`scripts/u0_st_announcements.py refresh-szse` 每日重取；认证用的 `pit/st_intervals.parquet` 不改动。
- **沪/北，2026-07-27 起**（`scripts/u0_st_forward.py`，ENG_ST31）：从带日期的 TickFlow 全市场名称快照（A0 = 2026-07-26 19:39 CST，此后每日 05:00 CST）出发，按巨潮公告向前推进；快照和巨潮当日简称都须与推进状态一致，否则自上次确认起记 UNKNOWN（没有证据行）。
  `publish` 每天用同一方法重算深市并与当天登记对比：V1/V2/V5 低于阈值或 V4 超界即撤下沪/北行，撤下后须有新的带日期修订或预注册（ENG_ST31 §7）。
- **沪/北，2026-07-27 之前**：公告重建的历史未过登记（ENG_ST30，M5b 0.924 < 0.98），不得写入，缓存在 `pit/_st_announcements/`。沪市历史另有已验收的证据（见“第二来源对照”）；北交所仍为 BLOCKED_BY_DATA。
- **刷新**：`scripts/u0_st_register_refresh.sh`（06:00 `catchup_supervisor.sh` 调用），先发深市，再追加沪/北。超出交易日历的构建拒绝运行。
- **时点**：05:00 的读取不含当天生效的变更，只能证明前一交易日；证据表里读取当天那一行尚未定论。
- **深市登记读不到时的限时后备**（ENG_ST33，`scripts/u0_st_sz_backup.py`；项目所有者 2026-12-24 启用；操作见 OPERATIONS.md §1）：最后一次完整读取之后最多 10 个交易日，且不晚于 2027-03-31，深市行可取自 ENG_ST31 的前向登记。
  - 条件：当天的名称快照、当天读全的巨潮公告、与最后一次读取零矛盾；任何一项不满足就不发布，生效的是最后一次完整读取的表。沪/北同样处理，第 10 日后三市一起停。
  - 名称快照与推算状态不一致、或快照里没有的证券，不发布该行；收盘快照里的简称也算当日证据，同样须一致。
  - 后备行 `evidence_id = sz_backup_ENG_ST33`，记入 `pit/_st_sz_backup/journal.parquet`。登记恢复后逐行核对（沪/北只能与当天的 ENG_ST31 核对）；有一行不同即停用，直到重新预注册。

### 第二来源对照 / Second source（ENG_DATA34、ENG_ST34、ENG_ST35）

- **来源**（文件按 sha256 固定在 `quantagent.data.ashare.second_source.FILES`；许可以各仓库的声明为准，未经法律核实）：

  | 简称 | 来源 | 许可 |
  |---|---|---|
  | `inv` | chenditc/investment_data（Tushare） | Apache-2.0 |
  | `cry` | CryUshio/ashare-market-base（baostock）；2021-05-17 起不含后来退市的公司，因子止于 2026-11-27 | 标为 "other" |
  | `jx` | joshuaxql 的 Qlib 包（Tushare `stock_st`；与 `inv` 同源，只算一个来源） | MIT |
  | `bao` | zsm2245/quant_data（Baostock `isST`，含退市公司；只留四张小表） | **仅供个人研究，不得公开或再分发**；能否使用由项目所有者决定 |

- **日线（已验收）**：盲测窗缺的 240 根与 600636.SH 退市整理期的 15 根，三处一致。2016 → 2025-08-29 的 950 万行，成交量差异 2.8e-4（我们的部分成交量少了零股），价格与成交额更小；64,535 个空成交额有了实测值。
- **沪市 ST 历史（ENG_ST35，第三次登记通过）**：`u0/second_source/st35/st_evidence_sse.parquet`，3,029 个区间，2016-01-04 → 2026-07-24，另有 4 行未知。
  r33 与续接执行面板读它；用于盲测窗须项目所有者同意。不含北交所。使用时注意：
  - (a) 退市整理期内的 FALSE 不等于“可以买入”；(b) 已退市股票的最后一个区间写到 2026-07-26，不能当作仍在上市的证据；
  - (c) 600182.SH 与 2016 年的 600733.SH 状态为 FALSE，涨跌幅限制却是 5%；(d) 科创板 ST 股仍是 20%；
  - (e) 本表的结束日是**仍为 ST 的最后一天**，深市 `pit/st_intervals.parquet` 的 `effective_end` 是**已不是 ST 的第一天**，合并前必须换算；
  - (f) 停牌中生效的变更，表中写复牌后第一个有成交的交易日。Tushare 与 baostock 的 ST 标志是否同源不知道。
- **复权因子（未通过）**：逐除权日一致率 0.962 < 0.995。`factor_errata.csv` 列出 42 个除权日，我们的步长不是交易所的除权参考价；其中 31 个对普通持有人的收益是对的，
  **不可直接替换**，未更正；r33 把这些日子的涨跌停记为未知。
- **产物** `u0/second_source/`：`missing_bars`、`measured_turnover`、`later_factor_steps`、`factor_errata.csv`、`check_*.json`、`st35/`。`st34/st_candidate_NOT_ACCEPTED.parquet` 只供演练，不得当作证据。
- **命令**：`scripts/u0_second_source.py fetch --allow-network | check | build | panel --output P`；`scripts/u0_st_sse_history.py check | build`（`notices`、`notice` 查询巨潮，须加 `--allow-network`）。
  `panel --apply` 只接受按 sha256 登记的两个文件（`missing_bars.parquet` 59c69107…、`st35/st_evidence_sse.parquet` 7fa0f9be…；`build` 不覆盖它们），且须有项目所有者的决定（目前没有）；步骤与撤回见 OPERATIONS.md §1。

### 历史股本（`pit/share_capital/`）

- **来源**：东方财富 `RPT_F10_EH_EQUITY`；168,450 行，含退市公司与从未上市公司的占位代码。**可用时点** = 生效日与公告日中较晚的一个；送股、转增、拆并股按规则自生效日起可用（条款应在除权日前公布）。数下来没有一行早于这条规则的时点；其中 126 行的公告日期晚于生效日，
  57 行能在分红送转表里查到当时已有的公告，其余 69 行未核实（67 行查不到对应方案，2 行的公告在生效日之后）；13 行同时含增发、转债或回购，那部分也随规则提前了（1–127 天）。
- **与公司报告核对**（`scripts/u0_company_table_checks.py share-capital`）：前十名股东的“持股数 ÷ 比例”圈定报告期末的总股本，与表中当日有效的一行比较。2013 年末至 2025 年中 178,158 份报告里，176,550 份与印出的位数完全相符，510 份（0.29%）相差超过 1%：
  272 份印的是变动之前的股本（多为期末前几天刚发行新股），111 份印的是表里下一次变动之后的股本。从 272 份以外的 238 份里抽看 10 份：7 份是报告一侧或另一口径，1 份是表里的日期偏晚（601233），2 份未定。
  界限借自 ENG_FV33 规则 A（误差 > 1% 的占比：全体 ≤ 5%、退市公司 ≤ 10%、每类报告 ≤ 7.5%）；那条规则是为五个报表项目登记的，并按 95% 上界判定，这里只比点估计。
  全表 168,450 行比到 72,470 行：另 51,296 行在第一份报告之前就已失效或没有报告，44,684 行在两份可用的报告之间生效又失效，或在最后一份之后才生效。前十名各行自相矛盾的 1,231 份报告不用。
  对照用的前十名股东表 v6 自己没有通过盲读（名称与状态），这里只用它的持股数与比例。

### 带日期的申万一级行业（`pit/industry_sw/`）

- **来源**：`swsresearch.com` 的 `StockClassifyUse_stock.xls`（即 `akshare.stock_industry_clf_hist_sw`）与 2014 / 2021 两张代码表；11,596 个区间、5,697 只，含退市公司。`_raw/` 含 2025-08-29 之后的行，发布表已剔除。
- **可用时点** = min(更新日期, 计入日期 + 31 天)。`计入日期` 是生效日；`更新日期` 只是最后一次编辑，只能当上界。31 天是假设：改成 1 / 92 / 183 天，一级标签改变 0.14% / 0.26% / 0.64%。
- **体系**：行业名带前缀（`SW2014:` / `SW2021:`），任一截面只有一个。2014 体系自 2014-03-24 起，更早不命名；2021 体系自 2021-08-02 起，沪深同日切换。
- **未知**：无带日期行业即无区间，不用快照填补。沪深各年覆盖 ≥ 99.90%（含退市股）；北交所 20.6% / 50.8% / 94.6% / 96.0% / 99.0% / 99.5%（2020→2025）；B 股不在表内。
  新股上市后通常约一个月才有行业（最长 601399 的 309 天）；302132、001914、601360 在新代码启用前缺失。
- **核对**：`scripts/u0_company_table_checks.py industries` 数过，没有一行早于上述可用时点（7,301 行的时点是 31 天的假设），同一只股票的区间不重叠。与巨潮 `p_stock2110` 抽查 150 只，一致 591/598（2014 体系）、702/702（2021 体系）。**巨潮没有退市股数据 ⇒ 退市股行业没有独立核对。**
- **限制**：只有当期供应商版本，更早被更正过的旧行无法发现；2014 年以来约 80% 的行在计入 31 天之后仍被编辑过，最初内容未知。
- **适用范围**（独立审计）：2014-03-24 起的一级行业中性化，2021-08-02 处分段；未知行业剔除；不把重分类当作交易信号；北交所 2022 年前不用。

### 认证面板 r29（`gold/full_universe_r29/`，≤ 2025-08-29；各流程的默认）

价格为原始价，每行 `available_at` 15:00。分红送转入账在 32,378 个除权步中 99.47% 复现后复权收益；按因子值入账的 12.6% 与 hfq 偏差 > 0.5%。r29 不改，**已知缺陷**：

- 深市 ST 多算一天：`gold_bridge.py` 的 `_interval_mask` 把登记的结束日算作仍为 ST，383 行误标（有成交 376 行，其中 314 行在 2025-08-29 及以前）。r33 已改正。
- 沪市、北交所的 ST 状态未知；16 只 B 股在 dataset、labels 与面板中（评估器入口已排除）。
- 北交所两个成交量错误簇，成交额都正确：2020-07-27→2021-11-12 六只 1,896 行，大 100 倍；2022-04-12→14 79 只 214 行，小约 1,000 倍且取整到 100 股。
- labels 没有 `label_end_{h}d`：用另发的 `label_end_dates.parquet`（§1）。
- U0 原始面板（≤ 2026-07-24，也不改）：688806.SH 2026-07-21→07-24 四行成交量大 100 倍、成交额为空。“成交量 > 有效总股本”另命中北交所簇内 71 行与沪市 10 只老股 1991–1993 年 79 行。

### 认证面板 r33 / Certified panel r33（ENG_PANEL33，2026-12-26 验收；**默认仍是 r29，尚未切换**）

位置 `gold/full_universe_r33/`，日期与原始输入同 r29（2016-01-04 → 2026-07-24，5,776 只 A 股，无 B 股）；`manifest.json` 记下 15 个输入的 sha256 与代码提交。

- **相对 r29**：深市 ST 结束日已改正；沪市 ST 用已验收的带日期证据；600182.SH、600733.SH（未完成股改的 S 股）按 5% 涨跌停；42 个除权日参考价有误，涨跌停记为未知；
  退市整理期（149 只）和 ST 未知的行既不训练也不买入；40,786 个空成交额用第二来源补上并写明 `amount_source`。价格、成交量、复权因子与 r29 相同。
- **文件**：
  - `dataset.parquet`：训练用；按 t+1 能否买入删行，**不得用来选股**。
  - `scoring_panel.parquet`：选股、打分用；当日有成交的每只 A 股，不含任何事后才知道的列。
  - `execution_panel.parquet`：评估器用，多 `buy_excluded` 与原因。
  - `factors_alpha101.parquet`、`factors_gtja191.parquet`；证据表 `st_spells`、`delisting_periods`、`price_limit_exceptions.csv`、`known_volume_differences`。
- **标签**：不写任何在 2025-08-29 之后退出的收益；之后的行保留特征和状态，`label_withheld` 为真。`folds.json` 止于 2025-07-31。
- **均价与成交量在同一价格尺度上**：`adjusted_vwap = 成交额 × 复权因子 / 成交量`，`adjusted_volume = 成交量 / 复权因子`；两个因子库和 `volume_ratio_5_20` 都读它们。成交额缺失则均价为空，不用收盘价代替。
- **已知错误，r33 不改，下一张面板须改**（ROADMAP P0-6）：
  - 689009.SH 的因子页为空，三次分红没有入账而它全程可买：2024-05-24 每股 0.2835 元、2025-06-13 1.131 元、2025-10-31 0.42073 元（持有它的 250 只组合每年约差 0.0015 个百分点）。
  - 688806.SH 2026-07-21 至 07-24 的成交量大 100 倍，不在 `known_volume_differences` 中；换股吸收合并与现金退出也按零核销（见“退市结果表”）。
  - 北交所涨跌停价按四舍五入而非向区间内取整，漏标 492 个封板收盘（涨停 487、跌停 5）；156 条没有金额的分红记录挡住了同日的因子变动。
- **仍不知道**：北交所 ST 全部未知（不训练、不买入，信任等级仍为 `st_incomplete`）；41 只已退市沪市股票没有整理期公告，最后各 30 行只在 `delisting_periods.parquet` 标为未知，没有剔除；
  600182.SH 在 2026-07-06 之后是否仍为 5%；北交所 2,125 行成交量有误，均价留空，成交量原样保留；1,320 行仍无成交额。
- **退市整理期有两种定义**：r33 的深市起点取简称登记中首次出现“退”字的日期，沪市和北交所取公司公告；盲测流程（`session_gaps.load_delisting_periods`）三市都用公告。300372.SZ 没有缓存公告，只有 r33 列入；其余深市股票两种起点相同。
- **来源条款**：沪市 ST 证据仅供个人研究，不得再分发 ⇒ 面板只作本机研究，不得发布。
- **与 r29 的差别**：等权基准 R0 的净年化在 r29 上为 14.54%，在 r33 上为 14.28%，差 −0.26 pp，95% 区间 [−1.78, +0.85]；r29 上买入额的 46% 没有带日期的 ST 状态（`comparison.json`、`comparison_e/`）。
- **命令**：`scripts/build_u0_full_universe_gold.py --output <新目录>`（只接受 `configs/certified_panel_inputs.json` 登记的 15 个输入，哈希不符即停）；
  `scripts/build_full_universe_price_factors.py --panel <目录>/scoring_panel.parquet`；`scripts/compare_gold_panels.py versions | prefix`。

**旧因子文件的均价与成交量有误**（`gold/full_universe/factors_alpha101.parquet`、`factors_gtja191.parquet`，2026-08-19 起，未改）：均价未复权却与复权价格相比，成交量在送转除权日跳变；没有用到未来数据。

- 读均价的 36 个（alpha101 31、gtja191 5），读成交量的 75 个（alpha101 55、gtja191 20）；名单在 `src/quantagent/factors/price_inputs.py`，由测试逐个验证。
  r33 的 `price_factor_build_report.json` 漏了 alpha094，更正见同目录 `price_factor_build_report.note_20261226.json`。
- 用过旧文件的结果：E1_ECON_C32（158 个特征中 36 个读均价）、因子实验室的 82 个读数（30 个读均价，另 32 个只读成交量）、两个因子族的第一次筛选（2026-08-20）。裁决不变，但只说明当时存下的特征；更正后的因子是新因子，每次读数算新的试验。
- `vwap_or_unknown`（`cicc_ashare80` 的 alpha102–181 与 `cicc_high_freq`）在复权价格上仍有这个错误，两库读的成交量也没有调整：改正之前不得用它们在 r33 上计算因子（现在没有代码这样做）。

### 收盘快照 / EOD snapshot（ENG_EOD5）

`scripts/u0_eod_snapshot.py capture`：腾讯 `qt.gtimg.cn`，约 16 个请求、9 秒。产物 `u0/eod_snapshots/published/<交易日>/{daily_bars,security_evidence}.parquet + manifest.json`，发布后不可变。
原始响应**先**存 `captures/<交易日>/<时刻>/` 再判断，`--from-raw` 可重放。错过的收盘无法补采。

- **读取**：用 `u0_eod_snapshot.load_published`，勿直接读文件（2026-12-22 的 301073.SZ、301611.SZ 在文件中仍标 `OK`，读取时改标 `SUSPECT`）。
  `available_at` = 采集时刻：用 `eod_snapshot.known_at(frame, 决策时刻)`，不按 `trade_date` 连接。
- **拒绝发布**（原因在 `refused/*.json`；当晚可再跑）：有请求两轮都未得到回答，即使完整率达标；非当日或 16:20 CST 之前采集；行情时间戳不在当日 15:30 之后；完整率 < 99.5% 或任一板块 < 98%；
  任一（响应, 板块）的成交量单位无法由 `amount/volume ∈ [low, high]` 证明；重复字段互相矛盾；标的清单早于上一交易日；上一发布日文件损坏。
- **标的清单** = 06:00 ST 刷新存下的带日期 TickFlow 快照 ∪ 上一次发布的在市集合（不用 2026-07-26 主表，它漏掉其后上市的股票）。
- **供应商标志不能单独作数**：
  - 一只证券**只**凭带日期的退市记录离开应有集合；标 `D`/`U` 或不应答者留在分母中，逐日列入 `missing_live`。
  - `S` 且无成交 = `HALTED`：相对上一发布日新增 ≤ 60 只；交易所登记已读到当日的，名单须与登记（扣除已退市者）完全相同；未读到的（北交所始终如此）标 `SUSPECT`，列入 `halted_unconfirmed`，由次日对账补查。
  - `S` 但有成交 = `TRADED_THEN_HALTED`，保留真实 K 线；互相矛盾记 `UNCLASSIFIED` 并计入缺失。
- **证据表**另有当日简称/ST 前缀、涨跌停价、流通/总股本（与公布市值不符则留空）。
- **昨收**须等于涨跌停价的中点（差 ≤ 0.01 元）：不符者标 `SUSPECT` 并使当日对账不通过；无涨跌停价者列入 `limits_unchecked`，对账时改与 TickFlow 上一根有成交的收盘价比较，不等为不通过，无可比者当日不算全量。
  两家涨跌停价一致**不能**证明昨收正确。

**对账与准入**（`u0_eod_snapshot.py reconcile | status`；全部判据、阈值与“不算全量”的情形见 [ENG_EOD5](research/preregistrations/ENG_EOD5_preregistration.md)）：

- 连续 20 个交易日全量通过才 `ACCEPTED`；其后任一日不通过或不全量即终止（不全量的一日日后以全量通过则恢复）。一致只证明忠实复制，不证明两家共同的上游正确。只数 2026-12-28 及以后的交易日。2026-12-23、12-24 按 ENG_EOD4 对过账：都通过、价量零差异，都不算全量（深交所停牌登记没有读到这两天）；ENG_EOD5 的台账另起，旧台账留在原处、不再读取。
- **多个结论以哪一个为准**：状态每次由快照与 TickFlow 文件重新对账得出，并须与台账逐字段相同。同一日后来的全量通过取代先前的通过；不通过永久有效。
- 即使 `ACCEPTED`，也只有自身全量通过的交易日可经 `u0_extend_panel.py assemble --allow-snapshot-bars`（默认关闭）进入面板，并逐只写 `SourceBoundary`。
- `status` 落后超过一个已收盘交易日即给 `RECONCILIATION_BEHIND`，此时的 `ACCEPTED` 是旧结论。`LEDGER_DAMAGED`（退出码 5）：任何交易日都不准入，直到人工核对修复。拒绝对账的理由在 `not_judged`。
- **漏采与未结清**：`missing_live` 中的证券没有得到 TickFlow 及时答复（`missing_not_fetched`），或答复中没有该日 K 线、而它更早出现过且没有退市日期（`missing_unsettled`），当日不算全量；上市日为该日而未取 K 线的也一样。
- **上市首日**：次日 05:00–09:00 CST 的 TickFlow 清单注明当日上市、此前无成交、采集没有问过的，列入 `first_day_only_in_tickflow`，不算不通过；其余只有 TickFlow 有的一律不通过。
- **何时取数**：某日的 K 线须在下一交易日 05:00 CST 之后取得（工作日实为 13:10 JST 起）；更早取得的等同未取，且续跑不会重取。取数未完成（`remaining` 不为 0）时拒绝对账。约 12 小时一次，期间已采集的各日共用。
- **起算日**：2026-12-28，从零开始。更早的交易日照样可以对账（深市只用报表 1798），永远不计入。2026-12-28 起，报表 1798 读不到时用巨潮停复牌名单接出深市停牌集合。
- **停牌比对**：两边只比 A 股，停牌的 B 股列在 `b_shares_halted`。成交结束停牌须已发布快照与 TickFlow 都显示成交。`capture` 当晚的停牌校验同样不看登记中的 B 股。

### U0 续接与续接日线 / Forward extension

- `scripts/u0_extend_panel.py fetch | assemble`：TickFlow 每只一个请求、合计 ≤ 8 次/分钟（全局锁）、工作日 05:45–13:10 JST 让出配额、可续跑；401/403 停止整次运行。
  每只证券从**自己的**最后一根认证 bar 续接（670 只止于 2026-07-23），重叠交易日不一致则整只扣下并列名。认证面板不改动。
- **产物** `panel/extended/<截止日>/forward_holdout_bars_raw.parquet`：落在 FRESH 隔离窗，没有任何筛选脚本读取它；只有 FUND_F33 名单程序在缺当晚快照时按天取收盘价与成交额，不算收益。
  2026-12-22 版：562,115 行 / 5,591 只。`available_at` 为 16:30 CST（成交量含至 15:30 的盘后成交）。
- `status = COMPLETE` 仅当每只证券每个开市日都有 K 线、带日期的停牌或退市记录；供应商回答为空也算缺口。现为 `INCOMPLETE`：920305.BJ 102 日（已退市而无带日期来源）与 689009.SH 的股本。
- **成交量上限**（`share_check.py`）：当日成交量 > 当日有效总股本（`pit/share_capital`）的行，续接与每日快照都拒绝。没有股本记录的列入 `total_shares_unchecked`，不算通过；
  2025-08-29（股本表截止日）之前已有 K 线而表中没有的（`total_shares_uncovered`，含股本表或其 manifest 缺失）使面板为 `INCOMPLETE`。2026-12-22 未检查 21 只：20 只其后上市，689009.SH 是股本表缺失。
- **更正** `panel/extended/corrections.csv`：现只有 688806.SH 四行（`quality_status=CORRECTED`）。只在以下全部成立时生效，否则不更正且状态为 `INCOMPLETE`：
  旧/新成交量恰为 100（整手取整内）、四个价格与 TickFlow 完全相同、TickFlow 行的成交额/成交量落在 [low, high] 内、写明理由与证据。认证面板 2026-05-19 之前的超限行只列名，不阻止 `COMPLETE`。

### 续接执行面板 / Forward execution panel

`panel/extended/<截止日>/execution_v<n>/forward_holdout_execution.parquet`（`u0_extend_panel.py execution`，每月做法见 OPERATIONS.md §1）：2026-07-24 起，列、类型与规则同认证面板 r33（同一函数 `execution_frame`）。

- **谁可以读**：整个文件在 FRESH 隔离窗内，只许数据校验，不得计算任何收益；只能经 `quantagent.data.ashare.forward_execution.load_forward_panel` 读取。它核对 sha256 与 manifest；
  状态不是 `COMPLETE` 时，除非调用者逐类逐只写明接受的缺口，否则拒绝；`limit_undecided` 与 `not_compared`（没有可比公布值的交易日）只列出，不拒绝。
  获准读取的程序只有 `scripts/fund_forward_value.py`（FUND_F33 的估值，登记文件 §11）；新增读者须先登记并改 `tests/test_u0_extend_panel.py` 中的名单。
- **因子**：认证表管到 2026-07-24，其后用最新的 `u0/pit_<日期>/`，只取它与接缝日水平之比。新页面在接缝日没有水平，或两份页面在接缝之前有任何一个除权日不同，则不接，其后记 `adjustment_unknown`（`factors_not_joined`）。
- **缺证据即不买**：没有带日期 ST 证据记 `st_unknown`，没有读过复权页面的日子记 `adjustment_unknown`（页面只算知道读取日前一天为止的除权）；仍可持有与卖出。`missing_evidence.parquet` 逐证券逐日列出。
- **与公布值核对**：`published_differences.parquet` 列出与收盘快照、次日 TickFlow 名单不符之处；有任何不符，状态就是 `INCOMPLETE`（退出码 4），那是有效结果。成交价超出除权后涨跌幅范围的除权日记 `step_outside_the_days_range`，至今 0 行。
- **因子页为空的证券**：分红取自公司公告的手读记录 `configs/notice_distributions.json`，现只有 689009.SH 四次。没有这种记录的，或除权日在 `searched_at` 之后的，仍为 `adjustment_unknown`，不买。
- **北交所涨跌停价向区间内取整**（涨停舍去、跌停进位），不是四舍五入。只有本面板用此规则（`limits_inside_band`）；r33、纸面账户与实时运行仍按四舍五入。
- **吸收合并与现金退出**仍按零核销；manifest 的 `written_off` 逐只写明每股实际得到多少（v3：601059.SH 16.54 元、601198.SH 13.89 元、000016.SZ 2.48 元，另 5 只为零），FUND_F33 的估值程序按它入账。

**当前版本：截至 2026-12-22 的 v3**（sha256 `76abaecd…`；v1、v2 勿用）：567,833 行 / 5,592 只 / 102 日，`INCOMPLETE`。

- `st_unknown` 1,243 行 / 345 只（330 只是北交所在 2026-07-24 一天，15 只是深市新股）；920305.BJ 102 日无解释，也对不上 12-22 的公布名单。
- 102 日中只有 21 日有公布值可比：涨跌停标志 0 处不符，前收盘 6 只不符、都差 2 分以内（交易所参考价按摊薄后的现金计）；其余 81 日没有比过。
- 没有分红记录可解释的大台阶（≥5%），按因子值入账：300176.SZ 08-21、300980.SZ 09-30、301237.SZ 09-01。
- 14 行有成交却带停牌标志（r33 有 672 行）；53 行北交所的成交额/成交量超出当日最高最低价 1 分以上（最多 20%）。

### 退市结果表（`configs/delisting_outcomes.json`；读取与校验 `quantagent.data.ashare.delisting_outcomes`）

2012-01-01 以来带日期的 295 只退市逐只归类，没有 `unknown`。认证面板与评估器的零核销规则没有变；改变它须预先登记并重算基线。

- `absorbed` 换股吸收合并 34 只（承接方、比例、现金选择权、新股上市日）；`converted_to_h` B 股转 H 股 3 只（一股换一股）；
  `cash_exit` 现金退出 13 只（每股价格与期间；现金只付给期间内申报的持有人，没有申报的只剩不再上市的股份）。每只都附巨潮公告的日期、网址、sha256 与原文，文件在 `u0/delisting_outcomes/documents/`。
- `worthless_rule` 按规则为零 245 只，不逐只附文件；000805.SZ、603963.SH 既没有整理期也没有低于 1 元的收盘价，只凭规则。**零是下限，不是价格**：退市后有的股票在股转系统仍有成交；都按最后收盘价计时，FUND_C33 每年最多变 0.022 个百分点（超额变低）。
- 不是全部退市：900930.SH（600680.SH 的 B 股，2019 年同一要约、每股 0.416 美元）写在 `known_missing`。11 只 B 股的价值没有核对；两张面板都不含 B 股。
- 登记表副本 `u0/delisting_outcomes/register_2026-12-26.parquet` 与各公告的 sha256 由 `tests/data/test_delisting_outcomes.py` 核对（默认跳过；设 `QUANTAGENT_TEST_USE_REAL_RUNTIME=1` 运行）。生成面板时，表与当天登记表的退市日不同则拒绝。

## 1. PIT 契约与带日期的表 / Point-in-Time contract

- `available_at` 是信息可见时点，不等于 `report_period`。日频收盘派生特征在**其自身交易日收盘**可用；一切 join 使用 `available_at <= trade_date`。
- 财务行必须同时带 `report_period`、`ann_date`、`available_at`、`source`；报表合并只走 `pit_wide_merge_statements`（按报表类型加前缀，重复 `(symbol, report_period, available_at)` 抛错）。盘后公告的财报次一交易日可用。
- 政策/公告/新闻原文保留 `source / published_at / available_at / raw_hash / confidence`，以 `EvidenceRecord`（`quantagent.v7.schemas`）进入证据层。
- 训练数据集（有测试覆盖）：特征无 `available_at > trade_date`；标签与 post-decision 列（`entry_*`、`forward_*`、`fwd_*`、`next_*`、`label_*` 等）不得成为特征
  （构建器拒绝并记录 `refused_feature_columns`；钉住的 schema 若要求此类列直接失败）；推理 schema 无原始前向标签。
- **标签口径**：认证数据与 `_exec_` 数据集为 **delay-1**（`close(t+1+h)/close(t+1)−1`）；delay-0 会使短周期 IC 虚增（ROADMAP P1-2）。
  每个标签产物带口径戳（`data.label_contract`：parquet 元数据 `quantagent.label_convention`，CSV 为绑定内容哈希的 `.label_convention.json`）：
  - `delay1_close_t1_to_close_t1_plus_h_v1`：gold，按标的**下一行**入场，出场跨度不受交易日约束；
  - `delay1_exact_global_session_t1_to_t1_plus_h_v1`：`_exec_` 与 `build-labels-v7 --label-convention delay1 --market-calendar <交易日历>`，入场恰为下一全局交易日、出场恰为其后 h 个交易日，否则 NaN；
  - `same_close_t_to_close_t_plus_h_v1`：delay-0。
  - `build-labels-v7` 无默认值，必须显式选择。消费者拒绝混用与无戳（仅 `--allow-legacy-unstamped-labels` 放行并记 legacy）。旧 `gold/full_universe/labels.parquet` 无戳（推断为 delay-0），默认被拒绝。
- **标签结束日**：`label_end_{h}d` = 该标签最后读取价格的日期。没有它就不能证明标签不读隔离窗，训练与选择入口以“已阻止”停止（不删除标签：被删的正是转 ST/退市股票最后的亏损）。
  gold 写入器与 `build-labels-v7` 直接写出；更早的认证构建由 `scripts/issue_label_end_dates.py` 另发 `label_end_dates.parquet`（清单绑定源文件哈希，认证文件不改）。读取统一走 `label_contract.read_labelled` / `attach_label_ends`。

### 资金流与交易事件表（ALPHA_C33）

`scripts/u0_flow_tables.py` → `runtime/data/u0/flows/`，来源东方财富数据中心，2012-01-04 → 2025-08-29 已采集，数据门见 ALPHA_C33 §2：融资融券（逐日逐股，次一交易日 09:00 可用）、
大宗交易、龙虎榜、机构席位（当日 21:00 可用）、大股东增减持（公告日 21:00 可用）。单位为元与股。每次提问的行数与供应商声明的总数一致才保存；
供应商附带的“之后 N 日涨幅”从不请求。隔离窗内的行不请求。不采集的供应商表：股东户数、股权质押、高管交易（缺已退市股票）、北向持股（只剩最近一季）、
研报（已退市股票几乎没有）；HiThink 的分单资金流只给近一年且不对外开放（2026-12-24 核对官方文档）。股东户数另从定期报告原文读取，见下一节。

### 股东户数（定期报告原文，v5，2026-12-26）

- **v4 已被 v5 取代，不要使用。**
- **是什么**：`runtime/data/u0/fundamentals/holders_v5/holders.parquet`（sha256 `99cd5bba…`），定期报告首次公告一份一行，212,889 行、5,800 家（含已退市），报告期 2013-12-31 → 2026-09-30。只是数据：没有用它算过任何因子或收益，现在没有程序读它。
  `holders` 期末普通股股东户数（A/H/B 合计，210,653 行）；`holders_a` A 股户数（3,083）；`holders_later` 报告另给的较晚日期户数（50,392）；`holders_before_listing` 上市日之前报告期的原文数；
  `ratio_to_previous` 与上一个有数的报告之比、`same_number_quarters_ago` 同一个数在几个季度前（1–4）出现过，两列只用本行和当时已可得的更早报告。
- **来源与知悉日**：巨潮首次公告原文，`source=cninfo`；`available_at` = `ann_date` 之后第一个交易日。旧文本读不出的报告另取原页面存 `_raw/holder_pages.sqlite`（sha256 与首次下载不同的文件不读）。
  命令 `scripts/u0_fundamentals_build.py holders-pages | holders | holders-second-source | holders-sheet`（`--tag` 必给，已有目录不覆盖；缺任何输入即停，清单记每个输入的 sha256）。
  空就是空，`quality`：`read` 210,448、`read_sum` 205、`before_listing` 1,297、`implausible` 323、`no_text` 230、`no_number` 161、`uncertain_digits` 118、`no_words` 98、`several_columns` 3、`conflict` 2、`one_class` 2、`wrong_document` 2。
- **门**（门限建表前写进程序。门 3 的可比行下限 90% 是看过 v3（92.7%）之后定的：它只防以后的退化，对本表不构成证据）：1 每份首次公告一行且不重复 PASS；2 期末已上市公司每个“年 × 类型”有数 ≥ 97% PASS（总体 99.56%）；
  3 东方财富 `RPT_HOLDERNUM_DET` 等于 `holders` 或 `holders_a`，总体 ≥ 99%、每格 ≥ 98%、可比 ≥ 90% PASS（195,295 行，99.42%，可比 92.7%；`holders-second-source` 把结果写进清单与 `checks.json`，FAIL 记 failed 且不出盲读卷）；4 升降超五倍 129 处列在 `checks.json`。
  5 盲读 240 行、读错 ≤ 1：**PASS（读的是 v3）**，读错 1 行（600843 2022 一季报）。v5 与 v3 只差 56 行，原因都有名：单元格只给一类股东数 50、标题里的“披露”使期末数被当成较晚数 4（000608 2013、300402 2021、300494 2025、301121 2022）、发错的文件 2；
  240 行里只有读错的那一行在其中（v5 取该报告印出的合计 51,885），其余 239 行未变。读者与记录见 `runtime/archives/audits/cycle33/holders_reading/`，逐行差异见同级 `holders_v4/v3_v4_changes.csv`、`holders_v5/v4_v5_changes.csv`。v1、v2（门未过）和 v3、v4 保留不用。
- **限度**：
  - 误读：240 行错 1 行，单侧 95% 上限 1.96%（约 4,100 行）。读者是语言模型、只看节选；盲读看不出公司自己印错的数。门 3 不是独立证明（读法看过 v2 差异后改过），第二来源缺全部 267 家已退市公司。
  - 印错的数照原文保留。较前后两份都差五倍以上且第二来源没有的 32 行列在 `misprints_known_only_afterwards.csv`（如 002295 2025 一季报 2,506,160）：用了下一份报告，只能事后知道。`ratio_to_previous` 超过五倍（含五分之一以下）共 129 行：这 32 行、紧随其后的 32 份正常报告、另 65 行（多为真实变化），按它直接剔除会连好行一起删掉。
  - 陈数：644 行与本公司 1–4 个季度前的数相同（000002 2016 半年报照抄 2015 半年报）；用这些行算的户数变化是假的。
  - `holders_later` 只有日期类别、没有日期；4 月公布的年报里“上月末”数与一季报相同的只有 94.87%（33,104 对），不可当作 3 月 31 日。
  - 单元格只印一类股东数的 50 处（名单 `configs/holders_one_class.csv`，靠措辞匹配找出，可能有漏）：48 处同一份报告另给了另一类，已合计（`read_sum` 47、报告印有合计的 `read` 1；002460 2024 年报单元格的 94,553 掉了首位，294,511 A + 42 H = 294,553）；600843 2021 年报（24,453 可能是 A 也可能是 B）和 2022 半年报（只印 A 股 26,313）为 `one_class`。
  - 缺行：后来退市公司的在市季度有 3.78% 没有行（355/9,396），其他公司 0.12%（243/202,789，另有 001232、301677 在证券主表里上市日为 1970-01-01，不计）。136 行属于索引里只有 B 股的 7 家，219 行在公司最后一份报告之后。沿用旧值必须设期限。
  - 在市行里无数 0.44%（938/211,591），不是随机的：距退市 ≤1 年 0.59%、1–3 年 0.48%、>3 年 0.80%、从未退市 0.43%；总资产五分位从小到大 0.32/0.26/0.24/0.26/0.39%（无总资产的 52.8%）；上市 ≤1 年 0.85%、1–3 年 0.29%、3–10 年 0.46%、>10 年 0.42%；年报 0.30%、一季报 0.69%、半年报 0.25%、三季报 0.53%。
  - `holders_before_listing` 不在盲读范围（193 行超过 1,000 户）。
  - 报告索引错配：300133 2022 一季报实为 2021 年报、688625 2020 年报实为 2022 年报摘要，本表两行为 `wrong_document`。600528 2013 年报摘要的主要会计数据是 2012 年的，`first_reported_values` 未改（波及 `daily_v4` 该股 `roe_q` 82 日、`roa_change_4q` 85 日）。

### 前十名股东（定期报告原文，v7，2026-12-27）

**上一版 v6 没有通过最后一次盲读（394 行里数字错 16、名称 17、状态 10，限 1 / 4 / 4）。v7 修了已知的错，还没有人盲读过：在按 [ROADMAP](ROADMAP.md) 的条件另行登记之前，不得用于研究；可以给人看“报告里印了什么”，限制见下。**

- **是什么**：`runtime/data/u0/fundamentals/top_holders_v7/`，从已存的定期报告原文读出的前十名股东（`all`）和前十名无限售条件股东（`free`，一、三季报为主）。只是数据，没有算过收益或因子。v1–v6 已被取代；`top_holders_v6/` 不要删，数据页的“没有通过”读的是它的 `checks.json`。
  - `holders.parquet`（`e3e0b1b4…`，3,171,089 行）：报告 × 名单 × 名次；名称、性质、股数、比例（只有 `all`）、限售、`state` 与各种状态的股数、`holder_class` 及依据 `class_basis`。
  - `summary.parquet`（`9ac8f97e…`，212,889 行，同 `holders_v5` 的首次报告和 `available_at`）：`*_quality`、第一大股东及质押率、17 类股东各占多少、与上一个读全且当时已公开的报告相比的变化。
- **空不等于零**：`state` 的 `none` 是印了“无 / 不适用 / 否 / 横线 / 0”，或北交所名单下面答了“否”；`unknown`、`blank`、`no_column`、`number_without_a_word`、`contradictory` 都不能当“没有质押”。有冻结、标记而没印质押数时，质押率是空（4,033 份，`first_frozen_without_pledged_number`）；v6 在其中 3,837 份写了 0。
- **怎么读**：`src/quantagent/data/ashare/{top_holders,holder_classes}.py`；命令见 `scripts/u0_top_holders.py`。股数和比例要与同表其他行推出同一总股本才算读出。
- **类别**由规则判断，不是原文：两期都在的股东用较早一期的类别，但只往后传从名称或印出的性质得来的；`class_basis=default` 只表示“是公司”。其他管理人的“证券投资基金”是 `private_fund`。
  香港中央结算有“代理人”或 NOMINEES 的是 `h_share_nominee`，没有 H 股的公司都是 `northbound`；分不清的是 `hkscc_unclear`（两张名单共 178 行、9 家、114 份），这时北向与代理人的比例和变化都空。未确认、未确权的账户是 `account`。
- **v7 改了什么**（`changes_against_v6.csv`，50,992 行、12,721 份）：北交所名单下面的质押附表读进 `state`（34,061 行）；类别 15,130 行；71 张名单由缺变全，19 张因有一行没有名称改为缺；其余见 `cause` 列。
- **门**（`checks.json`，门限没有放低）：
  1. 每份首次报告一行：PASS。
  2. `all` 十行全读出 97.70%（≥ 96%），52 个“年 × 类型”格最低 94.8%：PASS。
  3. 算术 PASS：质押、冻结数不大于持股 99.90%（≥ 99.8%）；推出的总股本与股本表相差 3% 以内 98.66%；到 2025-06-30 有 135 份相差超过 1%，也不等于前后一次的股本（只计数），多是报告混印新旧股本的比例。
  4. 第二来源（东方财富）：2,000 份股数相同 99.97%、名称 99.38%；另 600 份 99.90% / 99.29%，PASS。质押没有比过。
  5. 盲读：**NOT_RUN**，两道都是。旧答卷只作开发核对，不是检验，读数错 0 / 0 / 5、名称 1 / 0 / 6、状态 20 / 23 / 15（v4 / v5 / v6 卷）；v4、v5 卷只有状态超限，v6 卷三样都超。状态多为名单下面的答案、印了 0 而没有字的，读者记“空”，本表记“无”；v6 卷另有 5 行是摘录截断。
  6. 只用当时已公开的报告重算，无一不同：PASS。
  7. 名单（不是质押栏）的缺失不集中，相差 ≤ 1.5 个百分点：PASS。
- **用之前要知道**：
  - **质押率的空不是随机的**：深市空 34%（2013–2023 年 34–56%，2024 年起约 4%），沪市 5.3%（`first_real_*` 4.4%），北交所 5.1%（只算读全的名单 4.0%）。深市多半是没有质押，但原文没写。
  - 第一行是香港中央结算的有 1,918 份（95 家，其中代理人 1,697 份）：用 `first_real_*`。
  - 表里可能不止十人，只留前十；第十名并列见 `all_tie_at_tenth`。
  - `name_sure=False`（`all` 15,321 行）的名称不可用，数可用。简称不与全称相认，一致行动人没有合并，所以 `*_names_new` 偏多。
  - **脚注号或断开的数会被读成质押、冻结数**（603759 的 117 应是 117,270,000；000932 五份、002860）：不到 1,000 股的质押 39 行，对照原文有 10 行错；冻结 66 行，已知 11 行错，其余没有逐行分。
  - 北交所有四列数的名单，无限售股数仍会被读成质押：1214957972 第 1、7 名，1214924394 第 6 名，1216458027 第 6 名（只凭样式找到）。
  - **较早的类别总是优先并往后传**，所以真的变成国有也看不出：6,473 行印着“国有法人”或“国家”而类别是 `other_company`（如 000068）。
  - 长期读不全的：601818、601857、601963、000750、000100。股数和比例一起印错的看不出。

### 一分钟线与它的日统计量（ALPHA_C33，2026-12-26）

两个公开合集都**只供私人研究，不得再分发**；可信与否只看与执行面板是否逐日相符。`scripts/u0_minute_bars.py fetch | build | check | capture`（`fetch`、`capture` 须加 `--allow-network`）。

- **历史**：`neigezhu/china-a-share-1min-ohlcv`（Hugging Face，版本 `ba589a11…` 固定，5,468 个文件逐个核对 sha256；标为 Apache-2.0，没有写明供应商），2010 → 2026-08-07，存 `u0/minute_1m/raw`（42.5 GB）。
- **日统计量** `minute_1m/v1/intraday.parquet`：27 个，1,177 万行，2012-01-04 → 2025-08-29。一个交易日只有在分钟齐全、且量、价、额都与执行面板相符时才算数，否则为缺失（沪深每年 ≥ 98.6%，后来退市的股票 ≥ 99.8%）。
  09:30 那一根是开盘竞价；沪市 2018-08-20 之前的收盘价是最后一分钟的均价。
- **实时**：`capture` 向腾讯分时接口（`web.ifzq.gtimg.cn/appstock/app/day/query`）逐只取最近五个交易日，约 90 分钟，写入 `minute_1m/live/<日期>/` 并与收盘快照核对（2026-12-22 至 25 相符 99.2–99.6%）。
  **接口只留五个交易日，隔一周不取就永久缺**；没有定时任务（OPERATIONS.md §1）。
- **2026-08-07 → 12-21 的缺口**：`dwjoeikr/cn-ashare-1min`（Hugging Face，版本 `87291273…` 固定，11 个文件；没有声明许可），存 `minute_1m/gap_2026/raw`（1 GB）。与前向日线比，量差 1% 以内 99.83%、价格区间相符 99.999%；
  27 个统计量中 26 个与长历史相差在 1% 以内，“与全市场的同步”尚未比对。约三成股票日有几分钟没有成交额，用于前向评分之前须先量出覆盖率。
  这段在前向窗口内，不得用来挑选因子；现在没有程序读它。

### 上午成交的执行面板（ALPHA_C35 草案，2026-12-26）

`scripts/u0_morning_panel.py`：`build` 建表，`check` 逐项过闸门（ALPHA_C35 §4，数字在建表之前写定）→ `runtime/data/u0/morning_execution/v1/`。
用途：不改评估器，只换面板，就能算“信号次日 10:00–11:00 成交”的账本。沪深 A 股，2012-01-04 → 2025-08-29，12,114,102 行，与执行面板（2015 年及以前为 `panel_ext_2012_2016`，之后为 r33）逐行对应，列也相同。

- `close` = 分钟线标签 10:01–11:00 的成交额 / 成交量；`volume`、`amount`、`high`、`low` 为这一小时的；`is_limit_up` = 这一小时碰到过涨停价（不能买），`is_limit_down` = 碰到过跌停价（不能卖），`is_suspended` = 没有可信的上午成交；其余各列照抄当日。
  **这些状态 11:00 才知道，不得当作前一晚的特征；`close` 不是收盘价，不得与其他日线列混用。**
- 不能成交的行，价格是最后已知价：当天 11:00 之前的最后一笔，否则为上一交易日的收盘（除权按因子折算）。`morning_status` 写明原因：没有分钟线、分钟线与日线不符、这一小时没有成交等。
- 分钟线的来源与条款见上一节：**只供私人研究，不得再分发**。现在只有 ALPHA_C35 的程序读它，该研究尚未登记。

### 指数点位与股指期货（2026-12-26）

`scripts/u0_index_futures.py`（`fetch --allow-network` 取原件；`build` 建表并核对）→ `u0/index_futures/v1/`。

- **期货** `futures.parquet`（43,284 行，`bd8a4280…`）：中国金融期货交易所官网，沪深 300（2010-04-16 起）、上证 50 与中证 500（2015-04-16 起）、中证 1000（2022-07-22 起），逐日逐合约到 2026-12-25。成交额为元；当日 18:00 起可用。
- **指数** `indexes.parquet`（`d4327f0d…`）：中证指数公司官网，沪深 300、上证 50、中证 500、中证 1000、中证全指的价格点位与全收益点位（代码首位换成 H），2010 年起。
- **数据门**（`checks.json`，逐品种逐年）：期货全部通过；2016 年以后指数全部通过。**标为 FAIL 的年份，读表的程序不得使用**：指数公司的全收益点位在 2010-01-25（沪深 300、中证 500）与 2011-06-24（中证 500）各少涨 0.8 至 36 个基点；
  中证 1000 在 2015-11-23 与另一供应商差 0.03 点（限 0.02）。第二来源只到 2026-05-18，没有中证全指；中证 1000 在 2010–2013 年没有第二来源可比，2014 年只比了 54 天。
- **条款**：交易所只准私人使用，转载、传播与商业用途须书面授权；指数公司的点位照此处理。原件与表都不提交、不外传。

**逐日开高低收**（通达信公式的 INDEXC/H/L，2026-12-27）：`scripts/u0_index_levels.py --allow-network` → `u0/index_levels/<表里最后一个交易日>/indexes.parquet`（同一天再建一份在后面加 b、c……；第一版在 `v1/`；页面读最新的完整文件夹），
2010-01-04 → 2026-12-25 各 4,124 行：上证指数 000001、中证全指 000985（中证指数公司官网），深证成指 399001（发布方国证指数网 `hq.cnindex.com.cn`，站点声明只有免责条款；按私人使用处理，不外传）。
每次运行写一个新文件夹，有清单才算完整，写完的从不改写；页面在点位早于股票最后一根时说明。
检查只有发布方自身的一致性（交易日齐全、开收在高低之间、收盘 = 前收 + 涨跌）：本机没有 000001 和 399001 的第二来源。000985 在 2011-08-02 发布方写涨跌 0 而指数实际变了，该行记 `SUSPECT`，读它的程序不用；两个上游各有 2 个休市日的行（中证），不入表。没有定时更新（命令见 OPERATIONS.md §1）。

**发布的成交量错 100 倍的日子**（2026-12-27 在续接日线面板上数）：成交额 ÷ 成交量不到当日最低价 5% 的有 3,313 行、20 只股票。存下的表原样不改。个股页读取时
更正（`services/stock_history.py`）：两种解释相差 100 倍，所以判据放得宽——在上述行里，成交额 ÷（成交量 ÷ 100）在最低价的 0.8 倍与最高价的 1.25 倍之间的，
把成交量除以 100 并写明更正了几天。更正 2,506 行、15 只股票（其中北交所 1,896 行，最晚 2021-11-12），原本对得上的行没有一行被改；其余 807 行
（9 只股票，1990-12 至 1994-03）成交额本身就不可信，不动。其他读这些表的程序看到的仍是发布值；研究面板要不要改由数据部门决定。

### 新闻联播文字稿（POLICY_C33 的来源，2026-12-26）

`scripts/u0_evening_news.py`：`fetch` 抓央视网公开存档，`copies` 向互联网档案馆（web.archive.org）要存档已丢的页面，`build` 建表并逐年过闸门。
`u0/evening_news/v1/items.parquet`（sha256 `d9a87ab6578f1610…`）：2016-02-25 → 2026-12-25，62,926 行，每条新闻一行：日期、次序、标题、正文、页面最后修改时间、来源与原页哈希；原页在 `raw/`。

- **何时可知**：`available_at` = 页面最后修改时间与当天 21:00（北京时间）中较晚的一个。没有页面的条目没有时间，不得使用。
- **丢失的页面**：1,103 条，多为 2016–2018 年每天的头几条；805 条由旧副本补回（`source` 写明副本的时间），其余为 `TITLE_ONLY`：只有标题。**2021-10-17 整天缺失。**
- **闸门**（逐年数字在 `checks.json`）：标题：每天至少 5 条，每条有标题，至少 98% 与节目单一致；正文：另要每天至少 5 条有正文，全年至少 98% 有正文，并与每份公开副本至少 98% 逐字相同。没有副本可比的年份最好只能是 NOT COMPARED。
  标题 / 正文的结果：**2016、2021 年 FAIL / FAIL**（2016 年正文 97.2%，10-27 不足 5 条；2021 年缺一天）；2017–2020 年 PASS / NOT COMPARED；2022–2026 年 PASS / PASS。
- 公开副本只用来核对：`DuckBurnIncense/xin-wen-lian-bo`、`yuekcc/cctv_news`（MIT 许可，2022 年起）。文字属于广播方：只供私人研究，不得转发。
- **任何由新闻构造的特征，在登记之前不得与收益配对**；检验只有草案（[POLICY_C33](research/preregistrations/POLICY_C33_preregistration.md)）。

## 2. 训练数据集 schema

`quantagent.data.dataset_builder.v7_training_dataset` 输出 `<dataset>.feature_schema.json`：`feature_version`、`schema_hash`（sha256）、`feature_columns`、`label_columns`、`forbidden_columns`、
`refused_feature_columns`、`available_at_policy`、`schema_drift`。`--expected-feature-schema` 跨折/重建钉住特征集。

## 3. PIT 基本面 / Point-in-time fundamentals（ENG_FV33）

命令 `scripts/u0_fundamentals.py`（巨潮目录、新浪报表、东财事件）与 `scripts/u0_fundamentals_build.py`（建表）。产物 `u0/fundamentals/<version>/`，每个文件带 manifest；已有文件不覆盖，重建换 `--version`。
**当前版本 `v6_20261226a`**；更早的（v1–v5、`v6_20261224`、`v6_20261225`、`v6_20261225c`）都有读错的数，勿用。

**一行 = 某一期报告的一次公布**。`available_at` = `ann_date` 之后第一个交易日。`value_vintage`：

- `verified_first_reported`：五个标题数从首次公告的原始文件读出。
- `unverified`：文件没读出；只含审计接受的供应商存量字段，自首次公告可用（实测重大误差 1.4–1.7%）。
- `no_value`：报告已公布但没有可用值，全部为空；这一行必须保留。
- `restated`：供应商值与首报不同或有更正公告；只自重述日可用。

规则：

- **没有读出时为空，绝不用供应商流量顶替**（收入、净利润、现金流），任何日期都不例外。供应商的流量 REJECT，总资产/归母净资产 ACCEPT；2010 年以前公告日无独立佐证。成本、费用、资本开支、EPS 不进表。
- **空值不是信号**：存量明细在“日后被重述”的期上被扣留，缺失与未来重述相关，不得用作特征或筛选。
- 文件只印“营业总收入”的填 `total_revenue`；含金融业务的集团与“营业收入”口径不同（约 1.2% 的报告相差 >1%）。
- **特征面板** `slow_characteristics.parquet`（FUND_C33 §2）：沪深 A 股每月信号日的 `earnings_yield_q`、`roe_q`、`roa_change_4q`，只由 `first_reported_values` 的单季首报值算出；2025-08-29 之后一行不读。
  `slow_characteristics_restated.parquet` 自重述日起换成重述值，只供该检验的一次次要重算。
- **公司特征表** `company_items_v1/r8/company_events.parquet`（`factors/company_items.py`，59 项加 `days_since_report`）：只用五个首报数（收入、归母净利润、经营现金流、总资产、归母净资产）、股本、
  申万行业和认证面板就能算的文献特征，定义照 `configs/alpha_c37_catalogue.csv` 甲组。表里每行是一家公司已知账目变动的一个交易日；`load` 按哈希读表，再配上价格与行业。
  - 缺任何一个所需读数或分母不为正即为空，不用旧值顶替。定义表没有写到的三处读法见 ALPHA_C37 预注册 §12（2026-12-27）：季末总资产为上季末 2 倍以上或一半以下、且该季由累计数相减得到的，
    该季单季的利润、收入、现金流算没有读数，余额照用；只有 `sue`、`sur` 与三个波动项略去这一季，四季合计与连续增长季数因此为空。最新报告按法规逾期或超过 300 天的公司，凡用到它自己财报数字的各项为空，它也不计入同行业的均值、集中度与排名；
    逾期按平常的法定期限算，不计 2020 年的延期。
  - 不得按 `available_at` 直接把 `company_events.parquet` 接到股票日上：逾期与超过 300 天、价格项、行业项、排名、股本项、公告项只在 `load` 里处理。
  - `load` 默认返回全部 60 列；ALPHA_C37 只许用 `gates.json` 的 `drop_out` 以外的 53 列。
  - 空值的原因（没读出、资产跳变、逾期、历史不够）随股票和年份而变；除登记的缺失标志外，不得用作筛选。
  - 股本三项的窗口起点（ALPHA_C37 §12）：`share_growth_*` 取当天已知的各行里、生效日不晚于起点的最近一行；起点落在 2016-01-04 两份面板相接处的停牌期内的照算，其间复权因子变动而没有记录的、起点之前面板没有行的为空。
    `issuance_3y` 用字段 `market_cap`：停牌日是最后一个成交日的市值，股本照那一天已知的，其后才公布的变动会算作增发。
  - `sue`、`sur` 用报告可用当日已知的季末股本，不是信号日已知的：已知偏差，更正之前不得使用（两项已因覆盖不足去掉）。
  - `announcement_turnover` 的流通股本取各日当时已知的，定值之后不随其后的公布改动；`announcement_return` 遇停牌取最后一个成交日的收盘与市值。
  - 五个首报数从 2013 年年报起才有，所以回看长的各项头几年缺失。2016–2025 年任何一年在打分宇宙里有值不到 60% 的不进 ALPHA_C37：`liability_growth_3y`、`sales_growth_rank`、`sue`、`sur`、
    `revenue_growth_ttm`、`margin_change_ttm_ia`、`asset_turnover_change_ttm_ia`，都差在 2016 年（`liability_growth_3y` 到 2017 年、`sales_growth_rank` 到 2018 年仍不足）；其余 53 列各年的数在 `gates.json`。
  - **2009 年年报至 2013 年三季报下载过，没有采用**（`older_v1`，ENG_FV33 A5）：38,223 份全部有文件（31 份没有正文）。抽 1,600 份由两名读者盲读，五个报告年度都不合格：读出 89.4–95.0%，读出中正确 98.8–99.3%（须 95% 与 99.5%）。
    建表照 `check/judgement.json` 自动略去不合格的年度，这五年保持缺失，不用供应商值。没读出的多是沪市一、三季报的收入与净利润；读错的多数来自 601857.SH 的国际准则一栏。
    再用须先改阅读程序、另行登记、另抽样本。2011 年末股本的核对也没有通过（15 份只差单位），所以 `sue`、`sur` 不用 2012 年以前的期末股本。
  - 与 `daily_v4` 核对（C1）：两边都有值的必须相等；只有 `daily_v4` 因旧规则留空的格子可以多出，原因与个数按项目和年度写在 `checks.json` 与 `gates.json`。
  - 首报值就是文件所印的数：公司自己印错的照留；只有我们读错单位的一处更正（`MISREAD`，300048.SZ 2014 年报经营现金流）。
  - 比率在分母接近零时极大，使用前先取截面排名。`announcement_*` 在公告后一个交易日收盘之后才有新值；`sin` 是酒类与博彩（申万没有烟草类）。
  - 已知的股本缺陷（`pit/share_capital` 是登记的输入，不改）：2012 年起有 42 行在公告日 10 天以前就可用，其中 39 行改变股数（000588.SZ 早约 1.5 年）；
    2012-01-05 至 2025-08-27 的 6,823 个送转除权日（其中北交所 37 个，不计为 6,786 个），有 8 个股数不在除权日当天增加：7 个早 1–5 个交易日，603327.SH 2025-06-20 晚几天；002594.SZ 的 H 股部分先于 2025-06-10 入账，A 股部分 2025-07-29。影响 `share_growth_*`、`issuance_3y`、`sue`、`sur` 与各市值项。
  - 检查：`scripts/u0_company_items.py check` → 同一目录的 `checks.json`、`proof.json`、`cut_days.parquet`；`gates` → `gates.json`。最极端的 20 个值逐个对过原文，原因在 `configs/company_items_extremes.csv`。
- **别家公司的报告**：巨潮有 71 份文件挂在另一家名下，列在 `configs/fundamentals_other_company.csv`，改用该公司自己的下一份文件；建表时新发现的不给值（`OTHER_COMPANY`）并列入清单，核对后加进该文件。
- **手工更正** `configs/fundamentals_corrections.csv`，读数之后套用；`value` 留空 = 去掉该读数。编号或字段不明、值 ≠ 印刷数 × 单位、重复、缺引文或说明，以及引文（不计空白）不在该文件已存正文里的，整个构建拒绝。
- **重建检查**（`truncation`，最后一步）：在每个截断日只用当日以前的公告重做全部步骤，与发布的表逐格比较，任何差异或某表没有行即失败。
  不比 `periodic_reports` 的 `first_revised_version_date`、`n_versions` 与供应商存量（差异另列）；证券代码映射用现在的主表。

**已知缺口**：

- 北交所流量全空。沪深 2013 年报至 2025 半年报有 710 份没读出归母净利润（图片、字体、列序无法证明），重下载无济于事。
- 首公告日的总资产/净资产可依赖日后副本（≤0.05%，未核对行 ≤0.5%），特征面板不用这些值。市值 = 总股本（含 H 股）× A 股价格。
- `far_from_vendor_*`（清单计数）= 文件读数与供应商相差 300 倍以上的份数，正常为 5–31，多为借壳；升高说明单位又读错。
- 索引缺 83 份首份报告、单独一行的分位漏读（见 `daily_v4`）；600528.SH 2013 年报摘要误印上一年的数，照录未改。
- `guidance_events` 用旧读法（退市公司抽查正确率 95.7%，样本内）；再运行 `events` 一步会用新读法，数值会略有不同。

**业绩预告与快报的首次公布值**（`u0/earnings_events/`，命令 `notice-values`；`guidance_values.py` 与 `earnings_events.py` 冻结于提交 b3500337，校验值不同即拒绝）：每份公告一行，修正公告另成一行。
全表 `v1`（2012–2026 年 97,446 份、5,187 只，不含北交所；原文取到 99.99%，首次公告读出 99.4%，截断重算 0 处不同）**没有通过 300 份盲读**（2026-12-27；错 16 份，允许 5 份），
**不得用于研究**：裁决、原因与新版的条件见 [EVENT_C33](research/preregistrations/EVENT_C33_preregistration.md) §6、§8、§9。`outliers_to_check` 没有打开过，也不要打开。标为 rehearsal / development / draft 的目录是演练。

- 要用首次公告须看 `is_first`；`earlier_unclear` 是此前可能同期而说不清的公告数；`is_revision` 只按当时已知。没有取到原文的标 `NOT_FETCHED` 或 `FETCH_ERROR`，没有数但占序号。
- `growth_*` 照录公告印的变动幅度，亏损公司常指“亏损额的增减”，符号不可直接当作利润增减。`prior_profit` 优先取公告自印的上年数，否则取首次报告值（2013 年报起才有）。
- `title_mark` 是巨潮后来加在标题上的字，不得作为特征；标“更新后”的原文可能是换过的版本，换在哪天不知道。`outliers_to_check` 含日后的数，只供核对。
- 2018-10 以后的正确率尚未检验：由 `notice-sample` 从全窗的表 v1 抽 300 份（只抽一次）交独立读者；读者只拿 `v1_for_readers/`。

**下载纪律**：巨潮每晨供 06:00 JST 作业取风险警示证据。`fetch-*` 限 8 线程、4 份/秒；工作日 05:45 自停，直到 05:45 之后启动的当日晨链在日志中出现 `--- iter ` 或 `end` 才恢复；它以 `ABORT`/`end-incomplete` 结束则继续暂停。
晨链持锁但尚未到 `--- iter ` 时，任何时刻都暂停；只读 `/proc/locks`，不去占锁。首个 403/429 或连续 5 次失败即停并写 `_raw/HOST_REFUSED.json`，须人工查看后删除才能再下载。

```bash
# 下载（可续跑，跳过已存）
PYTHONPATH=src:. python scripts/u0_fundamentals_build.py fetch-filings --since 2013-12-31
# 建表：original → pit → events → features → truncation（所需文件未齐则 BLOCKED；峰值 <6 GB）
PYTHONPATH=src:. python scripts/u0_fundamentals_build.py build --since 2013-12-31
```

不要用于 PIT 研究：`financial_features.build_financial_features`（全样本去极值；对累计值直接 shift）、`AkShareFinancialProvider`（把最后公布日当首次公告日）、`runtime/data/v7/silver/fundamentals`（同因，且约 3,650 只）。

### 三个财报项的日频表 `fundamentals/daily_v4/`

`u0_fundamentals_build.py daily`（约 5 分钟、9 GB；`factors/company_fields.py`）：2012-01-04 → 2025-08-29 每个交易日、r33 与 2012–2015 面板的每一行，`earnings_yield_q`、`roe_q`、`roa_change_4q`、
`days_since_report`（最新报告公布后的日历天数）与 `report_overdue`。`daily_v1` 至 `daily_v3` 勿用。

- **读取**：研究只能经 `factors/company_fields_loader.load`。它核对表、核对表（`reading/sheet.csv`）、核对记录（`g5_reading.json`）与面板的 sha256，每个所需股票日都有行，且核对记录为 PASS（两名读者、两份不同的答案、各读完全部行），缺一即拒绝。
  重建表之后要重新核对并记录（`daily-read`），再改这个文件里的三个 sha256。两名没有建表的人各自对照原文填完；彼此相差不超过 0.5 元、且都与本表相符才算 PASS；读者只拿 `for_readers/`。
- **原文核对（G5，PASS）**：120 个与供应商相差 5 倍以上或符号相反的读数，两名读者各 120/120。**两名读者都是语言模型，不是人。** 两批要分开报告：seed 33 的 60 个在 `daily_v2` 上已被读过，不是第一次核对；seed 34 的 60 个是。
- **与 FUND_C33 的定义不同的五处**：
  1. 补入 77 份定期报告（`addendum_20261226b/`，名单 `configs/fundamentals_addendum_20261226.csv`，只有本表读取）：索引按巨潮的四个定期报告类别抓取，漏了 83 份（归入别的类别、标题写错或认不出），另 6 份巨潮也没有。缺报告时，上一份旧报告会冒充最新的。
  2. `report_overdue` = 1 时三项留空：最新报告期早于依法已到期的一期（4-30、8-31、10-31，次日起算）。2020 年因疫情获准延期的公司也算逾期。
  3. 总资产一季内翻倍或减半（`ASSET_JUMP` = 2.0）时三项留空，`roa_change_4q` 在一年后的那一季也留空：借壳当季的单季利润可能含另一家公司的一整年。刚上市募资与大并购的季度也会因此留空。
  4. 无法比较时三项留空：本季或上一季的总资产没有读到、不是正数、或当天还没有公布；`roa_change_4q` 还要看一年前的那一季。
  5. 数字在原文中断行时补上分位（`rests_20261226b/figures.parquet`，只有本表读取），2,852 个读数，最多差 6,200 元；67 个下文不能确定的保持原样。`v6_20261226a` 有同样的缺分，没有改。
- **FUND_C33 与 FUND_F33 的索引有同样的缺口，没有补**：FUND_F33 的第一份名单（2026-12-31）中 9 家公司（600217、600262、600498、600727、600801、600889、603365、603444、688356）缺 2025 年三季报，按其余两项打分；以后每月都可能再缺一份。

使用前须知：

- 公告只有日期没有钟点，从公布日的**下一个交易日**起算。单季利润 = 首次公布的累计数之差：**后一季会吸收对前一季的更正**。
- 可用起点：前两项 2014-05-05，`roa_change_4q` 2015-05-04；**2014–2015 年没有达到登记的覆盖下限**。研究宇宙 2016–2025 年的覆盖率：`earnings_yield_q` 97.8%、`roe_q` 97.6%、`roa_change_4q` 90.1%（最低 2017 年 85.3%）。
  银行最差：`roe_q` 空 26%（2014 版行业）、15%（2021 版）。
- **空缺主要来自上市时间，不是随机的**：`roa_change_4q` 在上市不满一年时 100% 为空，第 365–550 天 77%，第 550–730 天 7%，之后 2%。作对照的模型也要有同样的“缺失”标志（不含数值），否则标志的贡献会被算作财报的贡献。
- **第四季度的单季数常常看不到**：年报与一季报同时公布时，只剩一季报可见。2022–2024 年能看到第四季度的公司只有 51%–52%（2016 年 77%）：约一半公司的年末减值不会出现在三项里。
- 净资产接近零时 `roe_q` 可以很大：**先取截面排名，不要用截尾代替**。18% 的交易日里各公司的最新报告不是同一季：在同一报告季内排名。
- 负的 `earnings_yield_q`（17.6% 的行）表示“每元市值亏多少”，不是便宜，与 `roe_q` 大半重复（秩相关 0.83）。
- 已知的错，未改：600528.SH 的 `roe_q` 有 82 天、`roa_change_4q` 有 85 天略错（2014、2015 年，相差 0.0005 与 0.0002）；市值所用总股本在 61 个除权日上错 10% 以上，配股晚 3–8 个交易日入账，002506.SZ 在 2015 年有 91 个交易日只有一半。

## 4. 来源、单位与复权 / Sources, units and adjustment

### 供应商能力（实测：`u0/capability/provider_capability_matrix.{csv,json}`）

出网仅开放 TCP 80/443 ⇒ `baostock`（10030）、`mootdx`/`pytdx`（7709）为 `BLOCKED_BY_ENVIRONMENT`；`xtquant`（QMT）为 Windows 客户端，未安装；`TUSHARE_TOKEN` 与同花顺/扶摇没有凭据（`NO_CREDENTIAL`）；
`QLIB_PROVIDER_URI_1D` / `_1MIN` 指向的目录不存在（`MISSING_DATA_ROOT`）。

| 数据 | 可用供应商 | 说明 |
|---|---|---|
| 日线 | TickFlow，腾讯 | TickFlow 含 `amount`；腾讯 `fqkline` **不提供成交额** |
| 证券主表 | TickFlow `exchanges.get_instruments` | 含 name（带 ST/*ST 前缀）、listing_date、股本、涨跌停价 |
| 退市名单 | 上交所 / 深交所（akshare） | 北交所没有带日期的来源 |
| 停复牌登记 | 深交所报表 1798、上交所 `GW_PL_JYTS_TFPXX` | 每只证券的**全部**历史停牌；东财 `stock_tfp_em` 只有最新一条 |
| 复权因子；分红送转 | 新浪 `hfq.js`；新浪 F10 | 含退市股 |
| 沪深 300 收盘价 | 新浪日 K（约四年） | 盲测打分唯一要用数值的指数输入：`runtime/data/v7/raw/index/csi300_daily.parquet` |
| 分钟线 | 腾讯分时（最近五个交易日）、东财（1 分钟趋势） | 只有滚动窗口；历史见 §1 |
| 实时行情 + 五档 | 腾讯 `qt.gtimg.cn`、TickFlow `quotes` | **Level-1 聚合五档，不是 Level-2** |

- **TickFlow 授权边界**：可用 `klines.get`（日线，单票）、`instruments.get`、`exchanges.list`、`exchanges.get_instruments`、`universes.list`、`quotes.get_by_symbols`；
  UNAUTHORIZED：`klines.batch`、`klines.intraday`、`intraday_batch`、`klines.ex_factors`、`depth.get`、`financials.*`。限速 **10 请求/分钟**。
- **Level-2**（逐笔委托 / 逐笔成交 / 十档）没有合法可用通路，不做任何“已支持”的声明。
- **`www.szse.cn`** 在约 100 次请求（2 次/秒）后拒绝本机：现限 2.5 秒/次，遇拒绝即停、次日续读。腾讯用 HTTP **501** 表示限流，不是 429。

### 单位与复权口径

- `volume` = **股**。供应商单位不是每个供应商一个常数：东财日线 = 手；新浪 = 股；腾讯主板/创业板 = 手、**科创板 688/689 = 股**；akshare ≥ 1.18.69 的 `stock_zh_a_hist_tx` 对所有 `sz000*` 跳过自己的 ×100，返回的是手。
  因此 `quantagent.data.ashare.units.infer_volume_scale` **按每次响应**判定（×1 / ×100）：只有一个候选使 `amount / volume` 落在 `[low, high]`（≥95% 行）才算 verified；
  否则 `quality_status = UNIT_AMBIGUOUS`、`volume_unit = shares_unverified`，绝不写成 OK。无成交额的响应（腾讯 `fqkline`、akshare 1.18.60 的腾讯形状）只能套用板块先验，且保持未验证。
- `amount` = **CNY**；没有该列的来源由 provenance 与 `amount_coverage` 如实记录。
- 面板 = **raw 未复权**，复权因子单独存放，下游按需应用。akshare 只允许 `adjust=""`；供应商 qfq/hfq 在 canonical 路径上直接拒绝：东财/腾讯的 qfq 是**减法**、新浪是**乘法**，且每个新除权日都会改写历史。
- akshare 版本是数据契约的一部分：安装版本 ≠ `pyproject.toml` 的 pin 时日线 provider 直接失败（`QUANTAGENT_AKSHARE_VERSION_OVERRIDE=<installed>` 为显式确认）。
- **取证**：`scripts/u0_adjustment_forensics.py` 用除权日因子回放判定，不靠字段声明；已有面板用 `scripts/audit_market_panel_units.py` 审计（对 U0 raw 的比值在除权日跳变 ⇒ `point_in_time_valid` 为 REFUTED）。
  `daily_bars_raw.parquet` 判为 **RAW**（1,853 个事件，符号一致率 0.945）；旧 `full_universe_market_panel.parquet` 为 ADJUSTED_OR_MIXED（3,872 只前复权与 235 只未复权混存，却声明 `none`），勿用。

## 5. 缺口、停牌与交易日历 / Session gaps

- **U0 面板**只含实际成交的交易日，不写 NaN 行；存续期内没有 bar 的交易日在 `panel/session_gaps.parquet`，分为 `SUSPENDED`（命中带日期的停牌区间，带原因）与 `MISSING_UNEXPLAINED`。
  停牌证据的覆盖窗口在 `pit/suspension_manifest.json`，窗口之外**不会**当作“无停牌”。r29 执行面板把两者都补成不可交易行。
- **盲测账簿**（v7 面板，`quantagent.data.ashare.session_gaps`）另分出 `DELISTED`（带日期退市**当日**及之后）。**只有** `SUSPENDED` 补成显式行（`is_suspended=1`、量额 0、OHLC = 上一成交日原始收盘价，仅作估值标记、不可成交）；
  其余保持缺失，严格模拟器以 `missing_execution_bar` 拒绝。
- “面板最新”≠“面板完整”：健康检查按 `panel_integrity` 报告逐日覆盖、未解释内部缺口、无证据停更的证券和非带日期证据的 ST 来源行。

**停牌证据**：

- **东财 `stock_tfp_em(date=D)` 不是“D 日停牌快照”**，而是取数时刻每只证券最新一条、起始日不早于 D 的停牌记录：更早的停牌会被覆盖，召回未测量且确定不完整；“该交易日有快照文件”不证明什么，证据只是记录自带的停牌与截止时间。每日运行取数把它记下。
- **交易所登记**（`u0_pit_intervals.py halts` → `pit/suspension_exchange/`）保留每只证券的全部停牌。沪市只取 `controlType=TR` 的整日停牌；盘中临停不产生停牌日；仍在停牌的区间只写到该交易所最后一次完整读取日。
  登记已读的时段内只认登记，东财只补其余时段（东财有错例：002898.SZ 2026-06-26 当天有成交）。
- **拒绝并保留旧表**：一次读取不完整、整月零记录、记录数与声明不符、字段变形，缺少现表同期已有的停牌，或重开、延长已结束的停牌（人工接受见 OPERATIONS.md §1）。
- **深市登记从未完整读过**：现有 23 条区间来自逐只查询（`quality_status=SEEDED_PER_SECURITY_QUERY`：停牌本身有效，但不代表全市场已读，保留到完整读取取代）。对 U0 已知缺口的命中率：沪市 100%，深市 95.7%。每次运行每个交易所最多新读 3 个月（`--months-per-run`）。
- **目录契约**（`session_gaps.load_suspension_evidence`，按强度排序，先命中者为准）：每个来源一个目录，含 `suspension_intervals.parquet`（`symbol, effective_start, effective_end`（含）`, suspension_reason, evidence` + 出处列）
  和 `covered_sessions.parquet`（`trade_date`）。收盘快照可作为又一个目录接入。

**内部空洞重取**（`scripts/repair_panel_holes.py`）：catch-up 只追加面板末日之后的日期，当天没给的 bar 以后不会再取。该脚本对每个无解释缺口重问 TickFlow，只有返回与已有 bar 的收盘价、成交量一致且成交额/成交量落在 [low, high] 内才采用，
只加缺的那几天（来源标 `tickflow_hole_repair`），并重算其后第一根 bar 的涨跌停标志；有声明之外的差异或面板被别人写过即拒绝替换。供应商没有的 7 天后再问；空答的名单以 `vendor_empty_no_evidence.json` 为准。
ST 状态既无带日期证据、又无可承载值的行不加入（600037、601958、603156、603366、605116 的 05-19→07-24 与 600636 的退市整理期）。

**涨跌停标志**：涨跌停价四舍五入到分，规范实现 `quantagent.market_rules.ashare.limit_price_cents`。面板旁的 `limit_rule.json` 记录现行舍入规则，所有写入者从它取；它标 `pending`（更正中途被打断）时一律拒绝写入，直到同一命令重跑完成。
盲测窗已更正（D-F5）；收盘价在涨跌幅之外的 160 行（整理期首日、除权日）和未解释空洞后的 5 行保持原值。

**盲测窗沪市 2026-05-19..07-24 的 ST 掩码是当前快照，标签不保护盲测**（未修复，ROADMAP P0-4）：70,224 行带标签 `current_snapshot_broadcast_unverified_no_dated_evidence`，`is_st` 仍是当前快照。
标签**只**让 v7 训练集构建器拒绝把 `is_st` 当特征；选股资格（`eligible_rank_lists`）、模拟器 `_apply_st_policy` 与 `tradability_flags` 的 ±5%/±10% 仍读它：后来才被 ST 的股票在当时会被错误剔除，可能使该段收益**偏高**。

**交易日历的延长**（`quantagent.data.ashare.calendar_notices`；每日 06:00 `u0_pit_intervals.py calendar`）：新浪没有次年时依次取上交所年度休市通知（`DERIVED_EXCHANGE_NOTICE`）、国务院办公厅节假日通知（`PROVISIONAL_STATE_COUNCIL_NOTICE`，暂定）。

- 规则：交易日 = 周一至周五 − 休市日 − 除夕（2014 年除夕开市，不适用）；调休上班的周末**从不**开市。通知中的星期、天数和复市日期都要自洽，否则拒绝。原文存 `pit/_calendar_notices/`。
- 新浪出数后两者必须**完全一致**，否则退出码 4、表不变、健康检查报 FAIL；历史只能延长，不能缩短或改写。超出日历的窗口，所有写面板的路径一律拒绝。
- 2027 年：243 个交易日，首日 2027-01-04；工作日休市 01-01、02-05、02-08..12、04-05、05-03..05、06-09、09-15、10-01、10-04..07。

## 6. 代码与命令 / Code and commands

核心库 `src/quantagent/data/ashare/`：`symbols.py` 规范化标识，后缀与代码矛盾时**抛错**；`contracts.py` 各数据族的 schema、单位与 provenance 列；`http.py` 限速与失败分类；`sources.py` 供应商 adapter；`acquire.py` 可续跑的采集器。
下列命令只从命令行或定时任务运行，不能从网页启动。

```bash
P=AI_quant_venv/bin/python3
$P scripts/ashare_capability_probe.py --allow-network            # 0) 能力与授权探测：先跑，别直接大规模回填
$P scripts/u0_security_master.py --allow-network                 # 1) 证券主表（TickFlow + 交易所退市名单 + 冻结主表）
$P scripts/u0_acquire_bars.py --allow-network --providers tickflow --staging-name tickflow_raw --max-minutes 600   # 2) 日线，可续跑
$P scripts/u0_acquire_bars.py --allow-network --providers tencent --staging-name tencent_raw --order reverse \
   --skip-if-in tickflow_raw,legacy --max-minutes 420            #    第二个 worker 从宇宙另一端收敛
$P scripts/u0_pit_intervals.py calendar --allow-network          # 3) PIT 区间表；每日 06:00 自动运行 calendar、delistings、halts
$P scripts/u0_pit_intervals.py delistings --allow-network
$P scripts/u0_pit_intervals.py halts --allow-network --start 2026-04-01
$P scripts/u0_pit_intervals.py suspension --allow-network --start 2012-01-01 --max-minutes 240
$P scripts/u0_pit_intervals.py st
$P scripts/u0_pit_intervals.py factors --allow-network --max-minutes 300 --out-dir runtime/data/u0/pit_<日期>      #    dividends 同样；表已存在而没有 --out-dir 时拒绝
$P scripts/u0_acquire_intraday.py --allow-network --per-board 40 --frequency 5   # 4) 分钟线抽样 → intraday/minute_bars.parquet
$P scripts/u0_assemble_panel.py                                  # 5) 装配 → 校验 → 取证 → 三份证书
$P scripts/u0_validate.py --allow-network
$P scripts/u0_adjustment_forensics.py
$P scripts/u0_audit.py
$P scripts/u0_bar_readiness.py
$P scripts/u0_pit_readiness.py
```

续跑：重跑同一命令跳过已完成分区；`PERMANENT` / `ENTITLEMENT` 类失败不再重试，`TRANSIENT` / `RATE_LIMITED` 会重试。在 staging 同级目录放置 `<staging>.cancel` 可让运行中的任务安全停止。

## 7. 就绪判定与外部阻塞 / Readiness and blockers

`FULL_UNIVERSE_DATA_READY` 仅在以下**全部**由产物证实时给出：integration（五类证据文件齐备）、provider（每个强制数据族都有实测可用供应商，回退供应商**被实际调用过**）、
identity（主表覆盖全部板块、含退市股、符号规范化校验通过）、coverage（主表中每只证券都有行情）、quality（校验清单无 FAIL 且无 NOT_RUN）、pit（强制 PIT 字段全部有来源）。
任一环节缺证据即 `NOT_READY_*`，训练保持禁用；**不允许**为拿到 READY 而放宽关卡。

| 阻塞项 | 状态 | 已实测的候选来源 |
|---|---|---|
| Level-2（逐笔 / 十档） | BLOCKED | TickFlow 未授权；公开源仅五档；QMT 为 Windows 客户端 |
| 北交所 ST，2026-07-27 之前 | BLOCKED_BY_DATA | 巨潮公告重建未过登记；Fuyao/HiThink、Qlib 均无 ST 历史；baostock 端口不通 |
| 北交所带日期退市 | BLOCKED_BY_DATA | 920305.BJ 使 U0 续接停在 INCOMPLETE |
| 财务报表 / 估值（TickFlow） | UNAUTHORIZED | 需另购权限；用巨潮原文（§3） |
