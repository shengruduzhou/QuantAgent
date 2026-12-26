# 数据 / Data

本文件是数据层的唯一说明，合并了原 `docs/ashare_data_foundation.md`（下文 §A 起保留其全文）、
`docs/u0_data_layer_final_state.md`、`docs/V7_PIT_data_contract.md`、
`docs/V7_training_dataset_schema.md`。

## 0. 现状一览 / Status (2026-12-23)

### 数据血缘 / Lineage

```
TickFlow(adjust=none) ─┐   Tencent / Sina / Eastmoney（data.ashare.sources + units，逐响应判定单位）
                       ├─> U0 原始日线 runtime/data/u0/panel/daily_bars_raw.parquet（至 2026-07-24）
U0 PIT：adjust_factors、corporate_actions、suspension、st_intervals（仅深市）、security_master
   └─> scripts/build_u0_full_universe_gold.py ─> runtime/data/gold/full_universe_r29/
          {execution_panel（原始价 + ca_* 分红送转 + 三态涨跌停/ST/停牌）, adjusted_market_panel,
           dataset, labels（delay-1）}
          ├─> 规范评估器 scripts/baseline_protocol.py（默认 execution_panel）
          ├─> Factor Lab r29 筛选、audit-nonlinear-factors
          └─> Strategy Workbench 默认输入（Round 31 起）
v7 银层面板 runtime/data/v7/silver/market_panel（qlib_rescaled + akshare qfq + 东财“手” 拼接）
   **REFUTED**：价格非原始、成交量单位混杂、ST 为今日名单广播（前视）。仍被旧的
   v8.9 生产 blend、fresh_blind 纸面循环与部分 v8 CLI 默认值引用（ROADMAP P1-5）。
```

### 新鲜度 / Freshness

| 数据集 | 数据截至 | 状态 |
|---|---|---|
| U0 原始面板 | 2026-07-24 | 冻结；无定时生产者（22:00 的 `u0_full_universe_backfill.py` 是已被取代的缺失符号补抓器，不是日更，且未带 `--allow-network` 而空转） |
| r29 认证 gold + 执行面板 | 2026-07-24 | 冻结；研究可用窗口 ≤ 2025-08-29（隔离窗见 GOVERNANCE.md） |
| v7 银层面板（含 fresh_blind 前向窗） | 2026-12-21 | 2026-05-19 之前 REFUTED；之后由 06:00 链按日追加，每行带日期 ST 证据，沪市 05-19→07-24 除外（ROADMAP P0-4）；完整性 INCOMPLETE |
| 前向期的复权因子与分红送转 `u0/pit_2026-12-26/` | 2026-12-25；分红含已公告、除权日至 2027-01-04 的 15 条 | 2026-12-26 用 `scripts/u0_pit_intervals.py factors` 与 `dividends` 从新浪重取全市场：因子 72,883 行、5,893 只，分红送转 58,870 行、5,794 只，没有失败的页面。认证面板用的旧表 `pit/` 不改动，旧行在新表里一行不缺。`rights_ratio` 列是转增（免费的股份），不是配股。除权日在 2026-07-24 之后、续接执行面板中能对比的 1,249 条分红送转记录（至 2026-12-22），按记录推算的价格台阶与因子相差 0.2% 以内的有 1,242 条；按记录入账而相差更多的三条：000703.SZ 0.50%、688663.SH 0.42%、603093.SH 0.29%；按因子入账的三条：300980.SZ 0.71%、301237.SZ 0.66%、000972.SZ（2026-12-14 重整转增，股份不归原股东，因子只有 1.05）；第七条 689009.SH 的因子页为空，v3 起按公司公告入账 ⇒ 记录与因子对不上时按因子入账，规则同认证面板。两处与旧表不同：603883.SH 2024-06-27 的每股现金旧为 0.66、新为 0.50，因子支持 0.66；000089.SZ 有六行因子相差至多 0.97%。⇒ 旧表覆盖的日期一律用旧表。北交所的分红行约八成没有数值（来源页面给 0，旧表也是）⇒ 除权按因子计，认证面板的 `ca_basis = factor_value_equivalent` 就是这样做的。只有续接执行面板（下文“续接执行面板”）读新表，盲测评估还没有接入 |
| 行业图 sector_map | 2026-05-31 快照 | 缺 1,924 个认证符号；当期快照 = 前视，只可用于归因 |
| 股本历史 `pit/share_capital/` | 2025-08-29 | 东财 F10 股本结构（生效日 + 公告日，含退市公司），168,450 行；可用时点 = max(生效日, 公告日)，送转/拆分取生效日。总股本抽样 171/171 与巨潮一致。`scripts/u0_share_capital.py`，按需运行，无定时任务；修订不留旧版本。含约 2,200 个未上市公司的占位代码（`A` 开头）与换码前的旧代码 ⇒ 只能按主表代码取用（`shares_asof`） |
| 申万一级行业 `pit/industry_sw/` | 2025-08-29 | 申万研究所自有变更表（计入日期 + 更新日期，含退市公司）；11,596 个区间、5,697 只。规则见下节；`scripts/u0_industry_sw.py`，按需运行 |
| FUND_F33 每月的带日期输入 `pit_<信号日>_fund_forward/`、`fundamentals/fwd_<信号日>/` | 2026-12-25（练习） | `scripts/fund_forward.py inputs` 每次写入新文件夹，不改 `pit/` 与登记用的表。2026-12-26 重取：申万行业与旧表在登记检验最后 24 个月逐格相同；东财股本 185,656 行，同期只差 3 格（603327.SH、000498.SZ），与 12-25 收盘快照的总股本比较 5,223 只中 13 只不同，最大 1.9%。证券主表建成（2026-07-26）后上市的公司，其 2026 年中报与三季报不在 `v6_20261226a`：补入 58 份，沪深 29 份中 28 份读出净利润（301699.SZ 没有），旧行不变。改为重问前 70 天后又取一次：报告与读数逐行相同；已存的 5,684 条公告中 2 条（688012.SH、000761.SZ 三季报）已被巨潮在原日期下换了编号，程序列名并保留原读数。`fwd_check_20261226/` 是 400 行核对用的 399 份原文 |
| ST 区间 | 2026-11-24（每日刷新） | `pit/st_pit_evidence.parquet`，每日 06:00 刷新。深市：交易所简称变更登记（2016→）；沪/北：**2026-07-27 起**为 ENG_ST31 前向锚定登记（预注册验证通过）；**2026-07-27 之前仍 BLOCKED_BY_DATA**（ENG_ST30 HOLDOUT 未过），见下 |

### ST / 风险警示证据（ENG_ST30 + ENG_ST31，2026-11-25）

- **契约**：`quantagent.data.providers.st_pit` 区间表（`symbol, start_date, end_date(含), is_st, available_at`），
  ST 与非 ST 区间都必须显式给出；缺行即拒绝（不把"没有记录"读成"不是 ST"）。默认路径
  `runtime/data/u0/pit/st_pit_evidence.parquet`（`QUANTAGENT_HISTORICAL_ST_PATH` 可覆盖）。
- **深市**：交易所简称变更登记（`akshare.stock_info_sz_change_name`），`scripts/u0_st_announcements.py refresh-szse`
  每日重取；认证用的 `pit/st_intervals.parquet`（2026-07-26）不改动。新登记与旧登记的 906 个历史区间完全一致。
- **沪/北**：`scripts/u0_st_announcements.py` 从巨潮公告（类别"特别处理和退市" + 标题关键词）、公告正文生效日、
  公告上的当日简称重建区间。预注册 `docs/research/preregistrations/ENG_ST30_preregistration.md`：DEV（深市偶数尾号）
  7 项全过；HOLDOUT 一次评测 M5b 行精度 0.924 < 0.98 ⇒ **十年历史不写入**，2026-07-27 之前保持 BLOCKED_BY_DATA。
  原始缓存（16,766 条公告、3,973 份正文、名称探针）在 `runtime/data/u0/pit/_st_announcements/`。
- **沪/北前向（ENG_ST31，`scripts/u0_st_forward.py`）**：从带日期的全市场名称快照（TickFlow `get_instruments`，
  A0 = 2026-07-26 19:39 CST；此后每日 05:00 CST 一张）出发，按 ENG_ST30 冻结分类器解析的巨潮公告向前推进状态；
  每张快照和每条巨潮当日简称（活跃公司逐家抓取全部公告）都必须与推进状态一致，否则自上次确认起记 UNKNOWN（无证据行）。
  预注册 `docs/research/preregistrations/ENG_ST31_preregistration.md`：深市 2026-07-27→2026-11-24 一次验证
  V1–V5 全过（235,036 行 0 错、19/19 变更同日、0 UNKNOWN）⇒ 沪/北 2026-07-27 起写入。
  **每日监控**：`publish` 每天用同一方法重算深市并与当天登记对比，V1/V2/V5 低于阈值或 V4 超界即撤下沪/北行（fail-closed）。
- **刷新**：`scripts/u0_st_register_refresh.sh`（由 06:00 `catchup_supervisor.sh` 调用）：重取未收盘月份的公告、
  深市登记、新快照、活跃公司简称，再 `u0_st_forward.py publish`（先发深市，再按决策规则与监控追加沪/北）。
  超出交易日历 `pit/trading_calendar.parquet` 的构建拒绝运行；日历的延长方式见 §5 末尾。
- **深市登记读不到时的限时后备（ENG_ST33，`scripts/u0_st_sz_backup.py`；2026-12-24 由项目所有者决定启用）**：
  最后一次完整读取之后最多 10 个交易日（且不晚于 2027-03-31），深市行可取自 ENG_ST31 的前向登记（其代码不变）；
  条件是当天的名称快照、当天读全的巨潮公告、与最后一次读取零矛盾，任何一项不满足就不发布，生效的是最后一次完整读取的表。
  名称快照与推算状态不一致、或快照里没有的证券，不发布该行；收盘行情快照（腾讯）里的简称也算当日证据，须与推算状态一致（A4）；沪/北同样处理，第 10 日后三市一起停。
  后备行的 `evidence_id` 为 `sz_backup_ENG_ST33`，三市逐行记入 `pit/_st_sz_backup/journal.parquet`。
  登记恢复后，深市行与登记核对，沪/北行只能与当天的 ENG_ST31 核对（同一方法，信息更晚）；有一行不同即停用，直到重新预注册。
  回放 2026-07-27→12-21（100 个交易日、289,400 行）：0 错行，25/25 次变更当日正确；其中只有 20 日有每日名称快照。
  预注册与结果：`docs/research/preregistrations/ENG_ST33_preregistration.md`。
- **登记自身的时点**：05:00 的读取从不含当天生效的变更（2026-11-25 起 6/6 次都在次日的读取里才出现），
  所以 05:00 的读取只能证明前一交易日；证据表里读取当天那一行尚未定论。

### 第二来源对照 / Second source（ENG_DATA34，2026-12-25）

- **来源**（文件按 sha256 固定在 `quantagent.data.ashare.second_source.FILES`；许可以各仓库自己的声明为准，未经法律核实）：
  `inv` = chenditc/investment_data（Tushare，Apache-2.0）；`cry` = CryUshio/ashare-market-base（baostock，标为 "other"）；
  `jx` = joshuaxql 的 Qlib 包（Tushare `stock_st`，MIT）；另有本机 1 分钟线（Apache-2.0，未写明供应商）。`inv` 与 `jx` 同出 Tushare，只算一个来源。
- **已核实**：前向窗口缺的 240 根日线，另加 600636.SH 退市整理期的 15 根，认证面板、`inv`、分钟线三处一致；2016→2025-08-29 共 950 万行，
  价格差异 1e-6、成交额 3e-7、成交量 2.8e-4（分钟线支持 `inv`：我们的部分成交量少了零股）；64,535 个空成交额有了实测值。
- **沪市 ST 历史，第一次（ENG_DATA34）未通过**：两源同时有值的行只有 1 行矛盾，但 `cry` 自 2021-05-17 起不含后来退市的公司，缺 42,665 行。
- **沪市 ST 历史，第二次（ENG_ST34）未通过**：以 `bao` = zsm2245/quant_data（Baostock `isST`，含退市公司；其说明写明"仅供所有者个人研究使用，不得公开或再分发"，
  能否使用由项目所有者决定；只保留四张小表，原文件已删）替换 `cry`。两源一致 131,731/131,736 行；深市对登记 0 错行（在市、已退市分开算）；与交易所异常波动清单 0 矛盾。
  公告核读（A3）：120 个端点读对 116 个（0.967），要求 0.98。4 个都是在长期停牌中生效的风险警示，早于交给阅读人的窗口，窗口里看不到；表中的日期（复牌后第一个有成交的交易日）与公告相符。
- **沪市 ST 历史，第三次（ENG_ST35，2026-12-26）通过**：同一张表、同样的限值，窗口改为包住整段停牌，另抽 60 段，换一名阅读人。120 个端点全部逐日读对（停牌中生效的 4 个按首个有成交的交易日计），44 个没有变更的窗口 0 误报，
  先前读错的 4 个端点 4/4 相符。证据 `st35/st_evidence_sse.parquet`：3,029 个区间，2016-01-04 → 2026-07-24，另有 4 行未知。**已验收，但尚未被任何流程读取**：用于盲测窗须项目所有者同意，
  用于认证面板须出新版本（ROADMAP P0-4）。北交所不在其中。使用时注意：(a) 退市整理期内的 FALSE 不等于“可以买入”；(b) 已退市股票的最后一个区间一直写到 2026-07-26，不能当作仍在上市的证据；
  (c) 600182.SH 与 2016 年的 600733.SH 状态为 FALSE，涨跌幅限制却是 5 %；(d) 科创板的 ST 股仍是 20 %；(e) 本表区间的结束日是仍为 ST 的最后一天，深市登记
  `pit/st_intervals.parquet` 的 `effective_end` 则是**已不是 ST 的第一天**，合并前必须换算。
- **认证面板 r29 的深市 ST 多算一天**（2026-12-26 查明，未改动 r29）：`gold_bridge.py` 的 `_interval_mask` 把登记的结束日算作仍为 ST，A 股 383 行（有成交的 376 行，其中 314 行在 2025-08-29 及以前）因此误标为 ST。
  每日盲测流程用的是正确的规则。r33 已改正。
- **复权因子**：逐除权日一致率 0.962 < 0.995，未通过。`factor_errata.csv` 列出 42 个除权日及公告：我们的步长不是交易所的除权参考价（多为回购股份不参与分配），
  但其中 31 个对普通持有人的收益是对的，**不可直接替换**；未更正。
- **产物**（`runtime/data/u0/second_source/`，都不被任何流程读取）：`missing_bars`、`measured_turnover`、`later_factor_steps`（各带 manifest）、
  `check_*.json`、差异清单，以及已验收的 `st35/st_evidence_sse.parquet`。`st34/` 中的 `st_candidate_NOT_ACCEPTED.parquet` 只供演练，不得当作证据。认证面板、银层面板、`st_pit_evidence` 均未改动。
- **命令**：`scripts/u0_second_source.py fetch --allow-network | check | build | panel --output P`；`scripts/u0_st_sse_history.py check | build`（ENG_ST35；`notices`、`notice` 查询巨潮须加 `--allow-network`）。
  `panel --apply` 只接受两个按 sha256 登记的文件（`missing_bars.parquet` 59c69107…、`st35/st_evidence_sse.parquet` 7fa0f9be…），且须
  `configs/second_source_apply.json` 记有项目所有者的决定（目前没有此文件）。`build` 不覆盖这两个文件。
- **撤回 `panel --apply`**（步骤见 OPERATIONS.md）：把 `market_panel.before_second_source_<旧 sha256 前 12 位>.parquet` 放回 `market_panel.parquet`；
  备份之后的每一次补齐与更正一并丢失；盲测窗的分数须整窗重算。
- **仍不知道**：Tushare 与 baostock 的 ST 标志是否同源；`cry` 的因子止于 2026-11-27。数值与限值见 `docs/research/preregistrations/` 的 ENG_DATA34、ENG_ST34 与 ENG_ST35。

### 带日期的申万一级行业（ENG_RISK33 修订 A3，2026-12-22）

- **来源**：`swsresearch.com` 的 `StockClassifyUse_stock.xls`（即 `akshare.stock_industry_clf_hist_sw`）与 2014 / 2021 两张代码表；
  原始文件与哈希在 `pit/industry_sw/_raw/`、`manifest.json`。原始文件含 2025-08-29 之后的行，发布表已剔除。
- **日期含义**：`计入日期` 是生效日。`更新日期` 只是最后一次编辑：2026-09-21 与 2026-12-22 两份副本之间 122 行被刷新、0 行改代码、0 行删除，
  因此只能当可用时点的**上界**。可用时点 = min(更新日期, 计入日期 + 31 天)；31 天是假设。把它改成 1 / 92 / 183 天，
  风险模型估计域中一级标签改变的比例为 0.14% / 0.26% / 0.64%。
- **2021 重分类**：计入日 2021-07-30，申万 2021-07-31 在网站公告 ⇒ 2021-08-02 起使用；沪深全部股票同日切换。
  行业名带体系前缀（`SW2014:` / `SW2021:`），任一截面只有一个体系。2014 体系自 2014-03-24 起；更早的代码没有公开代码表，不命名。
- **未知**：无带日期行业即无区间，不用快照填补。估计域（沪深、C1 已覆盖）各年覆盖率 99.90%–100.00%，单日最低 99.87%；
  r29 已交易 A 股中 245 只退市股全部有行业（各年 ≥ 99.92%）。
  北交所各年 20.6% / 50.8% / 94.6% / 96.0% / 99.0% / 99.5%（2020→2025）。
- **已知缺口**：新股上市后通常约一个月才有行业；2014-03-24 → 2025-08-29 上市的 2,865 只沪深 A 股中 85 只超过 31 天
  （最长 309 天，601399），1 只始终没有；三只换代码的股票在新代码启用前缺失（302132、001914、601360）；B 股不在表内。
- **独立核对**：巨潮 `p_stock2110`（`crosscheck_cninfo.parquet`，种子 33）：随机 150 只在市股在最多 11 个日期上一级行业一致
  591/598（2014 体系）、702/702（2021 体系）；20 只北交所 69/69；另抽 60 只换过行业的股票，84 个可比变更中 80 个的巨潮日期
  不晚于计入日期 + 31 天（44 个同日）。**40 只退市股巨潮全部无数据 ⇒ 退市股行业没有独立核对**
- **限制**：只有当期供应商版本；若旧行在 2026-09 之前被更正过，无法发现。2014 年以来的行（不计 2021 切换）约 80% 在计入日期
  31 天之后仍被编辑过（全部行中位约两年），其最初内容未知。
- **适用范围**（独立审计）：可用于 2014-03-24 起的一级行业中性化，2021-08-02 处分段；未知行业剔除，不把重分类当作交易信号，
  北交所 2022 年前不用

### r29 认证面板完整性（Round 31 复核，≤ 2025-08-29）

- 文件 sha256 与帧内容哈希均与 manifest 一致；0 重复键；价格为原始价（600519.SH 2023-12-29 收盘 1726.00）。
- 0 日历缺口；退市日之后 0 行；每行 `available_at` 15:00；0 个 OHLC 违例。
- 分红送转入账在 32,378 个除权步中 99.47% 复现后复权收益；12.6% 的 factor-value 入账与 hfq 偏差 > 0.5%。
- 已知缺陷：16 个 B 股在 r29 dataset/labels/面板中（评估器入口已排除；Round 31 起构建器排除，
  r33 已生效）；北交所两个成交量错误簇（2020-07-27→2021-11-12 六只 1,896 行，大 100 倍；2022-04-12→14 79 只 214 行，小约 1,000 倍且取整到 100 股；成交额都正确）；
  r29 labels 无 `label_end_{h}d`（Round 31 起构建器写出；r33 有）。
- 认证 U0 面板 `u0/panel/daily_bars_raw.parquet`（≤ 2026-07-24）：688806.SH 2026-07-21→07-24 四行成交量为真实值的 100×，
  成交额为空；r29 与该认证文件都不改，只在 `panel/extended/` 版本中按 `corrections.csv` 更正（`quality_status=CORRECTED`）。
  「当日成交量 > 当日有效总股本」在该面板命中 154 行：上述 4 行、北交所 2020-07→2021-11 簇内 71 行、
  沪市 10 只老股 1991–1993 年 79 行。

### r33 认证面板 / Certified panel r33（ENG_PANEL33，2026-12-26 验收；**各流程的默认仍是 r29，尚未切换**）

**r33 的已知错误（2026-12-26 发现；r33 不改，下一张面板须改）**：689009.SH 的因子页为空，三次分红没有入账（2024-05-24 每股 0.2835 元、2025-06-13 1.131 元、2025-10-31 0.42073 元），
而它在 r33 中全程可买，除权日因此记成亏损（影响可忽略：等权对照每年不到 0.0001 个百分点，持有它的 250 只组合约 0.0015；FUND_C33 没有交易过它）；688806.SH 2026-07-21 至 07-24 的成交量大 100 倍，不在 `known_volume_differences.parquet` 中（续接执行面板已改正）。北交所涨跌停取整与无金额的分红记录见 `docs/ROADMAP.md` 第 6 项。

- 位置 `runtime/data/gold/full_universe_r33/`，日期与原始输入同 r29（2016-01-04 → 2026-07-24，5,776 只 A 股，无 B 股）。`manifest.json` 记下 15 个输入的完整 sha256 与代码提交。r29 逐字节未动。
- **相对 r29 改了什么**：深市 ST 结束日（376 行有成交的行不再误标）；沪市 ST 用已验收的带日期证据；600182.SH、600733.SH（未完成股改的 S 股）按 5 % 涨跌停；42 个除权日参考价有误，
  涨跌停记为未知；公告的退市整理期（149 只）和 ST 未知的行既不训练也不买入；40,786 个空成交额用第二来源补上并写明 `amount_source`。价格、成交量、复权因子与 r29 相同。
- **文件**：`dataset.parquet`（训练用；按 t+1 能否买入删行，**不得用来选股**）、`scoring_panel.parquet`（选股、打分用：当日有成交的每只 A 股，不含任何事后才知道的列）、
  `execution_panel.parquet`（评估器用，多 `buy_excluded` 与原因）、`factors_alpha101.parquet`、`factors_gtja191.parquet`，以及证据表 `st_spells`、`delisting_periods`、`price_limit_exceptions.csv`、`known_volume_differences`。
- **标签**：不写任何在 2025-08-29 之后退出的收益；之后的行保留特征和状态，`label_withheld` 为真。`folds.json` 止于 2025-07-31。
- **均价与成交量在同一价格尺度上**：`adjusted_vwap = 成交额 × 复权因子 / 成交量`，`adjusted_volume = 成交量 / 复权因子`；两个因子库和 `volume_ratio_5_20` 都读它们。成交额缺失则均价为空，不用收盘价代替。
- **仍不知道**：北交所 ST 全部未知（故不训练、不买入，信任等级仍为 `st_incomplete`）；41 只已退市沪市股票没有退市整理期公告，最后各 30 行只在 `delisting_periods.parquet` 标为未知，没有剔除；
  600182.SH 在 2026-07-06 之后是否仍为 5 % 未核实；北交所 2,125 行成交量有误，均价留空，成交量原样保留；1,320 行仍无成交额。
- **退市整理期有两种定义**：r33 的深市起点取自简称登记中首次出现“退”字的日期，沪市和北交所取自公司公告；每日盲测流程（`session_gaps.load_delisting_periods`）三个交易所都用公告。
  有公告的 88 只深市股票，两种起点完全相同；300372.SZ 没有缓存公告，只有 r33 把它列入。
- **来源条款**：沪市 ST 证据出自 zsm2245/quant_data（Baostock `isST`），其说明为“仅供个人研究，不得再分发”：面板只作本机研究，不得发布。能否用于盲测窗须另问项目所有者。
- **验收**：负责人于 2026-12-26 书面验收。登记的限值中只有 F2 按原名单（74 个）未通过：漏列 alpha094，名单更正为 75 个后成立，文件未重建；两次结果都在 `comparison.json`。
  E（等权基准 R0 在 r29 与 r33 上的对照）在验收之后运行：r33 上买入额中 ST 未知的部分为 0，成立；R0 的净年化在 r29 上为 14.54%，在 r33 上为 14.28%，差 −0.26 pp，95% 区间 [−1.78, +0.85]（只报告、没有限值；ALPHA_C33 登记之后才打开）。r29 上买入额的 46% 没有带日期的 ST 状态。全部数字在 `comparison_e/`。
- **命令**：`scripts/build_u0_full_universe_gold.py --output <新目录>`（只接受 `configs/certified_panel_inputs.json` 登记的 15 个输入，哈希不符即停）；`scripts/build_full_universe_price_factors.py --panel <目录>/scoring_panel.parquet`；`scripts/compare_gold_panels.py versions | prefix`（逐条规则对照两个版本）。

**旧因子文件的均价与成交量有误**（`runtime/data/gold/full_universe/factors_alpha101.parquet`、`factors_gtja191.parquet`，2026-08-19 起）：两库用未复权的成交额除以成交量得到均价，再与复权价格相比，
得到的大半是复权历史，不是当天的交易；成交量在送转除权日也会跳变。没有用到未来数据。读均价的有 36 个（alpha101 31 个、gtja191 5 个），读成交量的有 75 个（alpha101 55 个、gtja191 20 个），
名单在 `src/quantagent/factors/price_inputs.py`，由测试逐个因子验证。r33 的 `price_factor_build_report.json` 漏了 alpha094（成交量决定它在哪里缺失），更正见同目录的 `price_factor_build_report.note_20261226.json`。
用过旧文件的结果：E1_ECON_C32（158 个特征中 36 个读均价）、因子实验室的 82 个读数（30 个读均价，另外 32 个只读成交量）、两个因子族的第一次筛选（2026-08-20）。这些裁决照旧成立，但只说明当时存下的特征；
更正后的因子是新因子，每次读数都算新的试验。
`vwap_or_unknown`（`cicc_ashare80` 的 alpha102–181 与 `cicc_high_freq`）在复权价格上仍有这个错误，这两库读的成交量也没有调整：改正之前，不得用它们在 r33 上计算因子（现在没有代码这样做）。

### 收盘快照与 U0 续接 / EOD snapshot and forward extension（ENG_EOD4，2026-12-23）

- **快照**：`scripts/u0_eod_snapshot.py capture`，腾讯 `qt.gtimg.cn` 每请求 400 只，全市场约 16 个请求、9 秒。
  产物 `u0/eod_snapshots/published/<交易日>/{daily_bars,security_evidence}.parquet + manifest.json`，发布后不可变，
  重跑只校验哈希。原始响应**先**存 `captures/<交易日>/<时刻>/` 再判断；一个批次失败不影响其余批次，沉默的代码再问一次。
  600 秒后不再发起请求，单个请求至多等 120 秒（cron 在 900 秒强制结束）：先存已得到的应答，再判定。
- **有请求未得到回答即拒绝**，即使完整率达标：发布后不可变，留下的缺口补不上；拒绝则当晚再跑一次仍可成功。第二轮提问
  得到回答的请求不算失败，列入 `healed_requests`。两者随原始应答保存，`--from-raw` 沿用。
- **拒绝发布**（`refused/*.json` 列出全部原因，程序崩溃也留记录）：非当日或 16:20 CST 之前采集；行情时间戳不在当日 15:30
  之后；完整率 < 99.5% 或任一板块 < 98%（一个丢失的批次 = 7%，整个北交所 = 6%）；任一（响应, 板块）的成交量单位无法由
  `amount/volume ∈ [low, high]` 证明；重复字段互相矛盾（版式变化）；标的清单早于上一交易日；上一发布日文件损坏。
- **标的清单**来自 06:00 ST 刷新存下的带日期 TickFlow 快照 ∪ 上一次发布的在市集合，不来自 2026-07-26 主表：
  用主表会漏掉其后上市的 59 只（2026-12-22 首次采集正是如此，按当时规则为 93.3%，被拒）。
  清单读不出时以上一次发布的集合代替，无法定位交易所的代码（如 `T00018.SH`）跳过；两者都写入当晚摘要。
- **供应商标志不能单独作数**（把 2,000 行清零并标 `S`/`D` 曾得到 100% 完整率）：
  - 一只证券**只**凭带日期的退市记录（`delisting_intervals`、`delisting_fresh`）离开应有集合。标 `D`/`U` 或不应答者留在
    分母中，逐日列入 `missing_live`，直到有日期为止。按此规则 2026-12-22 完整率为 99.84%（5,592 只缺 9 只：5 个从不应答的
    旧代码、3 只未上市、无日期的 920305.BJ），不是此前所写的 100%；99.5% 的门槛还容许再缺 18 只。
  - `S` 且无成交 = `HALTED`：相对上一发布日新增 ≤ 60 只（十年单日最多 44 只）；交易所登记已完整读到当日的，
    名单必须与登记（扣除已退市者）完全相同。17:40 JST 采集时登记通常只读到前一日，此项由次日对账的 E4 补上。
    登记未读到当日（北交所始终如此）的停牌行以 `quality_status=SUSPECT` 发布，并列入摘要 `halted_unconfirmed`。
    2026-12-22 已发布的证据表早于此规则：301073.SZ、301611.SZ 在文件中仍标 `OK`（深交所登记当时未读到该日），
    `u0_eod_snapshot.load_published` 读取时改标 `SUSPECT` 并在 `quality_reason` 写明理由；勿绕过它直接读文件。
  - `S` 但有成交 = `TRADED_THEN_HALTED`：保留真实 K 线并标记。
  - 互相矛盾记 `UNCLASSIFIED` 并计入缺失。
- **证据表**另有当日简称/ST 前缀、涨跌停价、流通/总股本（与公布市值不符则留空）。`available_at` = 采集时刻：
  2026-12-22 有 6 只的股本在 18:03 与 23:40 之间改变。读取者用 `eod_snapshot.known_at(frame, 决策时刻)`，不按 `trade_date` 连接。
- **昨收**须等于涨跌停价的中点（差 ≤ 0.01 元）：不符者以 `SUSPECT` 发布并使当日对账不通过；无涨跌停价者列入
  `limits_unchecked`，对账时改与 TickFlow 上一根有成交的收盘价比较，不等为不通过，无可比者当日不算全量。
  两家涨跌停价一致本身**不能**证明昨收正确。
- **对账**：`docs/research/preregistrations/ENG_EOD4_preregistration.md`：连续 20 个交易日全量通过才
  `ACCEPTED`，其后任一日不通过或不全量即终止（不全量的一日日后以全量通过则恢复）。状态每次由快照与 TickFlow 文件重新对账得出，并须与台账逐字段相同（`u0_eod_snapshot.py status`）。
  其后补取的证券会改变重新对账的结果，因此同一日后来的全量通过取代先前的通过；不通过永久有效。
  即使 `ACCEPTED`，也只有自身全量通过的交易日可经 `u0_extend_panel.py assemble --allow-snapshot-bars`（默认关闭）进入面板，
  并逐只写 `SourceBoundary`。20 日全过只说明日失败率 < 13.9%，且一致只证明忠实复制，不证明两家共同的上游正确。
  `status` 另给出最近一次对账的交易日；落后超过一个已收盘交易日即给 `RECONCILIATION_BEHIND`，此时的 `ACCEPTED` 是旧结论。
  **上市首日**：TickFlow 清单要到下一交易日 05:00 CST 才列出新股，当晚的采集无从得知，当晚取得的清单也不算收盘清单。
  收盘清单（次日 05:00–09:00 CST）注明当日上市、TickFlow 此前无成交、采集也没有问过的证券列入 `first_day_only_in_tickflow`，不算不通过；面板的首日 K 线取自 TickFlow。其余只有 TickFlow 有的一律不通过。
  上市日为该日而未取 K 线的证券使当日不算全量；当晚采集漏掉的证券（`missing_live`）没有得到 TickFlow 及时答复的同样如此
  （`missing_not_fetched`），答复中没有该日 K 线、而它在更早的证据表中出现过且没有退市日期的也是（`missing_unsettled`）；因此 `fetch` 也问窗口内各已发布快照的 `missing_live`，它们不进入面板的应有集合。`reconcile` 正常结束即在台账留一行，拒绝对账也留理由（`status` 的 `not_judged`）。
  **何时取数**：某日的 K 线须在下一交易日 05:00 CST 之后取得（工作日实为 13:10 JST 起），更早取得的证券对该日等同未取，且续跑不会重取；
  当晚就开始的窗口因此只能用于更早的交易日。取数未完成（运行清单 `remaining` 不为 0）时拒绝对账。
  **起算日**：2026-12-22 永远不可能是全量日（12-23 05:00–09:00 CST 之间没有取得标的清单）。2026-12-23 只是最早可能的起点：
  还需要 12-24 05:00–09:00 CST 取得的清单，以及深交所停牌登记读到 12-23 当日；该登记现有九个月未读，每次运行读三个月，
  读到之前任何一日都不是全量，读到之后可重新对账补上。
  还需要每只证券的 TickFlow K 线：约 5,600 只，每分钟 8 个请求，约 12 小时（工作日让出时段另计）；一次取数覆盖到其截止日，
  期间已采集的各交易日都可用同一份对账，不必逐日重取。
  台账中有写了一半或不是对账记录的行时状态为 `LEDGER_DAMAGED`（退出码 5），任何交易日都不准入，直到人工核对修复；程序不改写该行。
- **健康记录**：`eod_snapshot` 检查列出最近五个交易日中缺失的快照与拒绝原因（WARN；错过的收盘无法补采）。
- **U0 续接**：`scripts/u0_extend_panel.py fetch|assemble`，TickFlow 每只一个请求、所有窗口合计 ≤ 8 次/分钟（全局锁）、
  工作日 05:45–13:10 JST 让出配额、可续跑；401/403 停止整次运行，不把证券标为失败。每只证券从**自己的**最后一根认证 bar
  续接（认证面板有 670 只止于 2026-07-23），重叠交易日不一致则整只扣下并列名。认证面板不改动。
- **续接产物** `u0/panel/extended/<截止日>/forward_holdout_bars_raw.parquet`：落在 FRESH 隔离窗，刻意不叫 `daily_bars_raw`，
  没有任何筛选脚本读取它；只有已登记的 FUND_F33 名单程序在缺当晚快照时按天取收盘价与成交额，不算收益。截至 2026-12-22 的版本（12-24 生成）：续接 562,115 行 / 5,591 只，与认证面板重叠的 26,950 行全部一致，0 只扣下；
  停牌 747、退市 233 个只·日有据；唯一无解释的是 920305.BJ（102 日，已退市而无带日期来源），故 `status = INCOMPLETE`。
  `status = COMPLETE` 仅当每只证券每个开市日都有 K 线、带日期的停牌或退市记录；
  供应商回答为空也算缺口。`available_at` 为 16:30 CST（成交量含至 15:30 的盘后成交）。
- **成交量上限**（`share_check.py`）：当日成交量 > 当日有效总股本（`pit/share_capital`）的行，在续接与每日快照中都拒绝；
  没有股本记录的证券列入 `total_shares_unchecked`，不算通过。股本表止于 2025-08-29，其后上市者因此全部未检查。
  股本表截止日之前已有 K 线而表中没有的证券（`total_shares_uncovered`，含股本表或其 manifest 缺失）使续接面板为 `INCOMPLETE`。
  2026-12-22 未检查 21 只：20 只上市于截止日之后；689009.SH（存托凭证，2020 年上市）是股本表缺失，补入前阻止 `COMPLETE`。
- **更正**：`panel/extended/corrections.csv` 逐行列出旧值、新值、理由与证据，只在旧/新成交量恰为 100（整手取整内）、四个价格与
  TickFlow 完全相同、TickFlow 行的成交额/成交量落在 [low, high] 内、且写明理由与证据时生效，成交量、成交额与来源列取自 TickFlow；任一条不成立则不更正，状态为 `INCOMPLETE`。
  认证面板 2026-05-19 之前的超限行只在 manifest 中列名，不阻止 `COMPLETE`。
- **续接执行面板** `u0/panel/extended/<截止日>/execution_v<n>/forward_holdout_execution.parquet`（`u0_extend_panel.py execution`，做法见 OPERATIONS.md §1）：
  2026-07-24 起，列、类型与规则同认证面板 r33，由同一函数 `execution_frame` 生成；认证表管到 2026-07-24，其后用最新的 `u0/pit_<日期>/`，
  其后的因子只取它与接缝日水平之比，来源改动旧因子不会造成假的除权（至今没有一只需要折算，`factor_level_rescaled` 为空）；新页面在接缝日没有水平，或两份页面在接缝之前有任何一个除权日不同，则不接，该证券其后记 `adjustment_unknown`（manifest 的 `factors_not_joined`）。整个文件在 FRESH 隔离窗内：只许数据校验，不得计算任何收益；
  只能经 `quantagent.data.ashare.forward_execution.load_forward_panel` 读取：它核对 sha256 与 manifest，状态不是 `COMPLETE` 时，除非调用者逐类逐只写明接受的缺口，否则拒绝；`limit_undecided` 与没有可比公布值的交易日（`not_compared`）只列出，不拒绝。获准读取的程序只有一个：`scripts/fund_forward_value.py`（FUND_F33 的估值，登记文件 §11）；新增读者须先登记并改 `tests/test_u0_extend_panel.py` 中的名单。
  - **缺证据即不买**：没有带日期 ST 证据记 `st_unknown`，没有读过复权页面的日子记 `adjustment_unknown`（页面只算知道读取日前一天为止的除权）；仍可持有与卖出。`missing_evidence.parquet` 逐证券逐日列出，
    `published_differences.parquet` 列出与收盘快照、次日早晨 TickFlow 名单（涨跌停价）不符之处。与公布值有任何不符，状态就是 `INCOMPLETE`（退出码 4）；那是有效结果。成交价超出除权后涨跌幅范围的除权日记 `step_outside_the_days_range`，至今 0 行。
  - **截至 2026-12-22 的 v3**（取代 v1、v2；面板 sha256 `76abaecd…`）：567,833 行 / 5,592 只 / 102 日。与 v2 只差 689009.SH：2026-08-07 每股 1.23852 元的分红入账（1 行），其后 92 行的复权因子由 1 变为 1.02956，102 行由不可买变为可买。
    缺口：`st_unknown` 1,243 行 / 345 只，其中 330 只是北交所在 2026-07-24 一天，另 15 只是深市新股；920305.BJ 102 日无解释，它在 12-22 的公布名单中也对不上；前收盘 6 只不符。
    102 个交易日中只有 21 个有公布值可比，涨跌停标志 0 处不符，前收盘不符的 6 处都差 2 分以内（交易所参考价按摊薄后的现金计）；其余 81 日在 manifest 的 `not_compared` 中列出。
    没有分红记录可解释的大台阶（≥5%）有三只，按因子值入账：300176.SZ 08-21、300980.SZ 09-30、301237.SZ 09-01。14 行有成交却带停牌标志（r33 有 672 行）；53 行北交所的成交额/成交量超出当日最高最低价 1 分以上（最多 20%）。
  - **因子页为空的证券**：分红取自公司公告的手读记录 `configs/notice_distributions.json`（除权日、税前每股金额、交易所参考价所用金额、公告编号、sha256、原文），因子台阶由此推出；现只有 689009.SH 四次。没有这种记录的，或除权日在 `searched_at` 之后的，仍为 `adjustment_unknown`，不买。
    12-23 至 12-25 还没有 K 线，只用收盘快照核对了因子表：三天 23 个除权除息与交易所前收盘的变动逐只对应，差 1 分的两只（688717.SH 12-24、000617.SZ 12-25）。
  - **北交所涨跌停价向区间内取整**（涨停舍去、跌停进位），不是四舍五入：四天的收盘快照逐行相符，r33 的北交所 256,813 条 K 线（有成交 256,800 条）中，两种取法不同时没有一次收盘在四舍五入的价上。
    只有续接执行面板用此规则（`limits_inside_band`）；r33、纸面账户与实时运行仍按四舍五入，r33 因此有 492 个封板收盘未标出（涨停 487、跌停 5），北交所在 r33 中 ST 未知而本就不买。
  - **吸收合并与现金退出**在面板中仍与退市一样按零核销；manifest 的 `written_off` 逐只写明每股实际得到多少（v3：601059.SH 16.54 元、601198.SH 13.89 元、000016.SZ 2.48 元，另 5 只为零），
    取自下面的退市结果表。FUND_F33 的估值程序读它：两本书同样按结果入账，不改面板文件（登记文件 §11）。
- **退市结果表** `configs/delisting_outcomes.json`（2026-12-26，ENG_PANEL33 的后续；读取与校验 `quantagent.data.ashare.delisting_outcomes`）：2012-01-01 以来带日期的 295 只退市逐只归类，
  34 只换股吸收合并（`absorbed`：承接方、比例、现金选择权、新股上市日）、13 只现金退出（`cash_exit`：每股价格与期间；现金只付给在期间内申报的持有人，没有申报的只剩不再上市的股份）、3 只 B 股转 H 股（`converted_to_h`，一股换一股）、
  245 只按规则为零（`worthless_rule`，不逐只附文件），没有 `unknown`。295 是带日期登记表的数目，不是全部退市：900930.SH（600680.SH 的 B 股，2019 年同一要约、每股 0.416 美元）不在登记表中，写在 `known_missing`。前三类每只都附巨潮公告的标题、日期、网址、文件 sha256 与原文句子；文件在 `u0/delisting_outcomes/documents/`。
  - 归类的依据是巨潮上每只证券退市前 400 天至退市后 60 天标题含“现金选择权”“要约”的公告；9 只在巨潮查不到终止上市的公告，按整理期登记或低于 1 元的收盘价归入规则类。
    245 只中有 5 只既没有整理期也没有低于 1 元的收盘价：600485.SH、200054.SZ、000023.SZ 有公告说明原因，000805.SZ 与 603963.SH 只凭规则。
  - 零是下限，不是价格：退市后有的股票在股转系统仍有成交。若 245 只都按最后收盘价全额计，FUND_C33 每年最多变 0.022 个百分点（对照变高，超额变低；按最后收盘价计，不是绝对上限；统计审计 2026-12-26 所算）。
  - 登记表的副本 `u0/delisting_outcomes/register_2026-12-26.parquet` 与每份公告的 sha256 由 `tests/data/test_delisting_outcomes.py` 核对（默认跳过；在有这些文件的机器上设 `QUANTAGENT_TEST_USE_REAL_RUNTIME=1` 运行）；生成面板时，表与当天登记表的退市日不同则拒绝。
  - 核对：比例 × 承接方在标的最后交易日的收盘价（承接方当时未上市则取首日收盘价），或现金价，除以标的最后收盘价。超出 ±10% 的 11 只 A 股都重读了公告并在 `note` 写明原因，比例与价格没有读错。
    11 只 B 股没有判断：盘上没有带日期的汇率（9 只换股），或没有日线（200016.SZ、200706.SZ）。两张面板都不含 B 股。
  - 认证面板 r29、r33 与评估器的零核销规则没有变；改变它须预先登记并重算基线。r33 中被按零核销而实际有价值的 A 股名单就是本表中 2016 年起的 `absorbed` 与 `cash_exit`。

## 1. PIT 契约 / Point-in-Time contract

- `available_at` 是信息可见时点，不等于 `report_period`。日频收盘派生特征在**其自身交易日收盘**
  可用；一切 join 使用 `available_at <= trade_date`（DEF-026 后的口径）。
- 财务行必须同时带 `report_period`、`ann_date`、`available_at`、`source`；报表合并只走
  `pit_wide_merge_statements`（按报表类型加前缀，重复 `(symbol, report_period, available_at)` 抛错）。
  盘后公告的财报次一交易日可用。
- 政策/公告/新闻原文必须保留 `source / published_at / available_at / raw_hash / confidence`，
  以 `EvidenceRecord`（`quantagent.v7.schemas`）进入证据层。
- 每个 silver/gold 产物附 `DataManifest`（provider、source paths、generated_at、row_count、date_range、
  symbols、schema report、PIT violations、duplicate rate、warnings、content hash）。
- 训练数据集不变量（有测试覆盖）：特征无 `available_at > trade_date`；标签与 post-decision 列
  （`entry_*`、`forward_*`、`fwd_*`、`next_*`、`label_*` 等）不得成为特征（Round 31 起构建器拒绝并记录
  `refused_feature_columns`，钉住的 schema 若要求此类列直接失败）；推理 schema 无原始前向标签。
- 标签口径：认证数据与 `_exec_` 数据集为 **delay-1**（`close(t+1+h)/close(t+1)−1`）；delay-0 会使短周期
  IC 虚增（ROADMAP P1-2）。每个标签产物带口径戳（`data.label_contract`：parquet 元数据 `quantagent.label_convention`，
  CSV 为绑定内容哈希的 `.label_convention.json` sidecar），id：`delay1_close_t1_to_close_t1_plus_h_v1`（gold，按标的**下一行**入场，
  出场跨度不受交易日约束）、`delay1_exact_global_session_t1_to_t1_plus_h_v1`（`_exec_` 与 `build-labels-v7 --label-convention delay1
  --market-calendar <交易日历>`：入场必须恰为下一全局交易日、出场恰为其后 h 个交易日，否则 NaN，标签跨度 ≤ 1+h）、
  `same_close_t_to_close_t_plus_h_v1`（delay0）。两种 delay-1 id 不同，不会被静默混用。`build-labels-v7` 无默认值必须显式选择；数据集构建器等消费者拒绝无戳
  （仅 `--allow-legacy-unstamped-labels` 放行并记 legacy）与混用。旧 `runtime/data/gold/full_universe/labels.parquet` 无戳
  （列推断为 delay-0），默认会被拒绝；r29 认证标签已带戳。
- **标签结束日**：`label_end_{h}d` = 该标签最后读取价格的日期。没有它就不能证明标签不读隔离窗，训练与选择入口以
  “已阻止”停止（不删除标签：被删的正是转 ST/退市股票最后的亏损）。gold 写入器与 `build-labels-v7` 直接写出；
  早于此列的认证构建由 `scripts/issue_label_end_dates.py` 从原始日线另发 `label_end_dates.parquet`（只有日期，
  清单绑定源文件哈希，认证文件不改），读取统一走 `label_contract.read_labelled` / `attach_label_ends`。

### 资金流与交易事件表（ALPHA_C33）

`scripts/u0_flow_tables.py` → `runtime/data/u0/flows/`，来源东方财富数据中心，2012-01-04 → 2025-08-29 已采集，数据门见 ALPHA_C33 §2：融资融券（逐日逐股，次一交易日 09:00 可用）、
大宗交易、龙虎榜、机构席位（当日 21:00 可用）、大股东增减持（公告日 21:00 可用）。单位为元与股。每次提问的行数与供应商声明的总数一致才保存；
供应商附带的“之后 N 日涨幅”从不请求。隔离窗内的行不请求。不采集的表：股东户数、股权质押、高管交易（缺已退市股票）、北向持股（只剩最近一季）、
研报（已退市股票几乎没有）；HiThink 的分单资金流只给近一年且不对外开放（2026-12-24 核对官方文档）。

### 一分钟线与它的日统计量（ALPHA_C33，2026-12-26）

- **历史**：公开合集 `neigezhu/china-a-share-1min-ohlcv`（Hugging Face，版本 `ba589a11…` 固定，5,468 个文件逐个核对 sha256），2010 → 2026-08-07，存 `runtime/data/u0/minute_1m/raw`（42.5 GB）。
  合集没有写明供应商，**只供私人研究，不得再分发**；可信与否只看它与执行面板是否逐日相符，不看来源。
- `scripts/u0_minute_bars.py`：`fetch --allow-network` 取合集；`build` 把每个交易日压成 27 个统计量（开收盘竞价与首尾半小时的成交、日内波动与形状、量价关系、与全市场的同步），
  只用每分钟的最后价、量、额，写入 `minute_1m/v1/intraday.parquet`（1,177 万行，2012-01-04 → 2025-08-29）；`check` 核对。一个交易日只有在分钟齐全、且量、价、额都与执行面板相符时才算数，否则为缺失：
  沪深每年 ≥ 98.6%，后来退市的股票 ≥ 99.8%。09:30 那一根是开盘竞价；沪市 2018-08-20 之前的收盘价是最后一分钟的均价。
- **实时**：`capture --allow-network` 向腾讯分时接口（`web.ifzq.gtimg.cn/appstock/app/day/query`）逐只取最近五个交易日，每秒约一次请求，全市场约 90 分钟，写入 `minute_1m/live/<日期>/`，并与已发布的收盘快照逐只核对。
  2026-12-26 首次全量：2026-12-22 至 25 四天相符 99.2–99.6%。**接口只留五个交易日，隔一周不取就永久缺**；定时任务待所有者同意。
- **2026-08-07 → 12-21 的缺口**：另一公开合集 `dwjoeikr/cn-ashare-1min`（Hugging Face，版本 `87291273…` 固定，11 个文件逐个核对 sha256），原样存 `minute_1m/gap_2026/raw`（1 GB），没有声明许可，**只供私人研究，不得再分发**。
  核对（`gap_2026/checks.json`）：与前向日线面板比，33.1 万个有成交的股票日全部有分钟线，量差 1% 以内的 99.83%，价格区间相符 99.999%；2026-12-21 与我们自己的实时采集逐分钟比（493 只），价与量相同的 ≥ 99.96%；
  2024-09 → 2025-08 抽取两个文件共 11,411 个与长历史重叠的股票日，27 个日统计量中的 26 个相差都在 1% 以内（与全市场的同步一项须有全市场才能算，尚未比对）。约三成股票日有几分钟没有成交额（合集不给它自己推算的数），用于前向评分之前须先量出这几个月的覆盖率。
  这段在前向窗口内，只做过数据检查，不得用来挑选因子；现在没有程序读它，读它的程序等前向评分需要时再写。

### 指数点位与股指期货（2026-12-26）

`scripts/u0_index_futures.py`：`fetch --allow-network` 取原件（211 个文件，约每秒一次请求），`build` 建表并核对 → `runtime/data/u0/index_futures/v1/`。用途：把股票组合与指数相比，并量出用期货对冲市场风险的代价。

- **期货** `futures.parquet`（43,284 行，`bd8a4280…`）：中国金融期货交易所官网“历史数据下载”的月度压缩包，沪深 300（2010-04-16 起）、上证 50 与中证 500（2015-04-16 起）、
  中证 1000（2022-07-22 起），逐日逐合约到 2026-12-25。成交额已由万元换成元；最后交易日按“第三个星期五，休市则顺延”算出，并与实际相符。当日结算之后公布，18:00 起可用。
- **指数** `indexes.parquet`（`d4327f0d…`）：中证指数公司官网的日线接口，沪深 300、上证 50、中证 500、中证 1000、中证全指的价格点位与全收益点位（代码首位换成 H），2010 年起。
- **数据门**（`checks.json`，逐品种逐年，从上市那天算起，没有行也不算通过）：期货每个交易日四张合约、每个数都在、前一日结算价等于当日的“前结算”、价格次序与均价、最后交易日，
  最后结算价与指数公司的收盘点位相差不超过 5%（交易所只有 http，没有加密，所以用另一个来源互证；533 张合约最多差 3.0%）；指数每个交易日两种点位都在、全收益不得低于价格的涨幅、全年分红的合理范围、
  与另一供应商的点位相差不超过 0.02（那份只到 2026-05-18，没有中证全指；中证 1000 从 2014-10-17 起才有，所以 2010–2013 年没有第二来源可比，2014 年只比了 54 天）。期货全部通过。指数有四个年份不通过：指数公司自己的全收益点位在 2010-01-25（沪深 300、中证 500）与 2011-06-24（中证 500）各有一天少涨 0.8 至 36 个基点；
  中证 1000 在 2015-11-23 与另一供应商差 0.03 点。这些年份标为 FAIL，读表的程序不得使用；2016 年以后全部通过。
- **条款**：交易所的版权声明只准私人使用，转载、传播与商业用途须书面授权；指数公司的点位照此处理。原件与表都不提交、不外传。

## 2. 训练数据集 schema

`quantagent.data.dataset_builder.v7_training_dataset` 输出 `<dataset>.feature_schema.json`：
`feature_version`、`schema_hash`（sha256）、`feature_columns`、`label_columns`、`forbidden_columns`、
`refused_feature_columns`、`available_at_policy`、`schema_drift`。`--expected-feature-schema` 跨折/重建钉住特征集。

## 3. PIT 基本面 / Point-in-time fundamentals（ENG_FV33，2026-12-23）

代码：`src/quantagent/data/ashare/{disclosures,filing_store,filing_values,pit_fundamentals,slow_characteristics,fetch_window}.py`，
命令：`scripts/u0_fundamentals.py`（巨潮目录、新浪报表、东财事件）与 `scripts/u0_fundamentals_build.py`（建表）。
产物：`runtime/data/u0/fundamentals/<version>/`，每个文件带 manifest；已有文件不覆盖，重建换 `--version`。

**一行 = 某一期报告的一次公布**。`available_at` = `ann_date` 之后第一个交易日。`value_vintage`：

| 标签 | 含义 |
|---|---|
| `verified_first_reported` | 五个标题数从首次公告的原始文件读出 |
| `unverified` | 文件没读出；只含审计接受的供应商存量字段，自首次公告可用（实测重大误差 1.4–1.7%） |
| `no_value` | 报告已公布但没有可用值，全部为空；这一行必须保留 |
| `restated` | 供应商值与首报不同或有更正公告；只自重述日可用 |

- **两者都没有时为空，绝不用供应商流量顶替**（收入、净利润、现金流），任何日期都不例外。
- 成本、费用、资本开支、EPS 不进表。
- **特征面板** `slow_characteristics.parquet`（FUND_C33 §2）：沪深 A 股在每月信号日的 `earnings_yield_q`、`roe_q`、`roa_change_4q`，
  只由 `first_reported_values` 的单季首报值算出，不取供应商存量；2025-08-29 之后一行不读。
  `slow_characteristics_restated.parquet` 自重述日起换成重述值，只供该检验的一次次要重算。
- 审计判定（`docs/research/preregistrations/ENG_FV33_preregistration.md`）：供应商流量 REJECT，总资产/归母净资产 ACCEPT，
  文件读数可标首报；2010 年以前公告日无独立佐证。该审计的四条命令已删，见提交 d50c125；2026-12-24 用新读取程序重跑，判定不变。
- **空值不是信号**：存量明细在"日后被重述"的期上被扣留，缺失与未来重述相关，不得用作特征或筛选。
- 文件只印"营业总收入"的填 `total_revenue`；含金融业务的集团与"营业收入"口径不同（约 1.2% 的报告相差 >1%）。
- **重建检查**（`truncation`，建表的最后一步）：在每个截断日只用当日以前的公告重新推出首次公告、重读这些文件、重建 PIT 表和两个特征面板，
  与发布的表逐格比较，任何差异或某表没有行即失败。`truncation_report_<tag>.json` 按表记下 sha256、行数与差异数。
  `periodic_reports` 不比 `first_revised_version_date`、`n_versions`（它们描述日后的文件）；`pit_statements` 只比流量与重述值，
  供应商存量的差异另列（特征面板不用）。截断日后才更正的期不取供应商的值：副本可能已含更正。证券代码映射用现在的主表。
- **别家公司的报告**：巨潮有 71 份文件挂在另一家名下（如平安银行年报挂在 601318.SH）。已核对的列在
  `configs/fundamentals_other_company.csv`，改用该公司自己的下一份文件。建表时按文件开头的公司名和代码检查（港交所、香港中央结算不算公司名）；
  新发现的不给值（`OTHER_COMPANY`）并列入清单，核对后加进该文件。
- **手工更正**：`configs/fundamentals_corrections.csv`，读数之后套用；`value` 留空 = 去掉该读数。
  编号或字段不明、值 ≠ 印刷数 × 单位、重复、缺引文或说明的行，以及引文（不计空白）不在该文件已存正文里的行，整个构建拒绝。
  清单记下文件哈希、行数、读取程序哈希和 pypdf 版本（2026-12-24 以前下载的文件没有记录版本）。
- **登记期与文件不符**：对 210,379 份首页写明报告期的文件核对，只有两份确是别的期（300133.SZ 登记为 2022 年一季报的是 2021 年年报，
  688625.SH 登记为 2020 年年报的是 2022 年年报摘要），十个读数已由手工更正去掉；另有六份只是首页写错或本次核对误读，数字属于登记期。

**下载纪律**：巨潮每晨供 06:00 JST 纸面作业取风险警示证据。`fetch-*` 限 8 线程、4 份/秒；工作日 05:45 自停，
直到当日晨链（05:45 之后启动的最新一段日志）用完巨潮才恢复：出现 `--- iter `（之后只读 TickFlow、东财和本地文件）或 `end`。
该段以 `ABORT`/`end-incomplete` 结束表示可能有人重启，继续暂停；晨链持锁但尚未到 `--- iter `（含 ST 登记重试）时任何时刻都暂停；
只读 `/proc/locks`，不去占锁。
首个 403/429 或连续 5 次失败即停并写 `_raw/HOST_REFUSED.json`，须人工查看后删除才能再下载。

```bash
# 下载（可续跑，跳过已存；沪深 ≤2025-06-30 先行，退市优先）
PYTHONPATH=src:. python scripts/u0_fundamentals_build.py fetch-filings --since 2013-12-31
# 建表：original → pit → events → features → truncation（所需文件未齐则 BLOCKED；峰值 <6 GB）
PYTHONPATH=src:. python scripts/u0_fundamentals_build.py build --since 2013-12-31
```

**当前版本 `v6_20261226a`**，哈希见各表清单。更早的版本都已被取代，勿用：

- v5：用了别家公司的文件，并漏读约 500 份年报亏损。
- `v6_20261224`：把 603993.SH 两份半年报误判为别家公司的文件。
- `v6_20261225`：16 个读数取错了行或列。逐条核对"所取数字之前还有别的数字"的读数时找到（1,059,514 个读数中只有 17 个如此，其中 7 个确实错了），另外几个是同一公司的同类文件。
- `v6_20261225c`：三名核对者对照 2,372 份 PDF 看了 2,683 个读数，8 个是错的，2 个在原文中读不清（FUND_C33 §12）。现行版本只改正了这 10 个。

其余已知的缺口：

- 北交所流量全空。
- 沪深 2013 年报至 2025 半年报仍有 710 份没读出归母净利润。补下载和最后一次读取修正之前为 736 份，当时的原因：196 份没有文字（图片），122 份的标签读不出（字体），179 份标签不在表格行里
  （如中国太保只印"净利润"），239 份的行自相矛盾或列序无法证明（多为三季报自编表头）而被拒。其中 193 份的第 11–40 页没有读过，
  但 167 份的数字就在已读的表里，重下载无济于事。
- 首公告日的总资产/净资产可依赖日后副本（≤0.05%，未核对行 ≤0.5%），特征面板不用这些值。
- `far_from_vendor_*`（清单计数）= 文件读数与供应商相差 300 倍以上的份数，v4 为 5–31，抽看多为借壳；升高说明单位又读错。
- 市值 = 总股本（含 H 股）× A 股价格。退市公司的业绩预告由程序从原文读出，抽查 398 条正确率 95.7%（样本内）。
  这是 v6 及以前 `guidance_events` 所用的旧读法；这些表保持原样，但今后再运行 `events` 一步会用新读法，数值会略有不同。
- 业绩预告与快报的首次公布值（`runtime/data/u0/earnings_events/`）：目录所列每份公告一行，由 `guidance_values.py` 与 `earnings_events.py`（冻结于提交 b3500337，
  校验值写在命令里，不同即拒绝）从原文读出，命令 `notice-values`；修正公告另成一行，不改旧行。没有取到原文的一行标 `NOT_FETCHED` 或 `FETCH_ERROR`，没有数但占序号；
  要用首次公告须看 `is_first`；`earlier_unclear` 是此前可能同期而说不清的公告数。`is_revision` 只按当时已知：标题自己的话（`says_revision`）或更早列出的同期公告。
  只用 2018-09 以前的公告开发；2018-10 以后的正确率尚未检验，由 `notice-sample`
  抽 300 份交独立读者检查（只抽一次，只从全窗的表 v1 抽；读者只拿 `v1_for_readers/`，答案留在表旁）。`growth_*` 照录公告印的变动幅度，亏损公司常指"亏损额的增减"，符号不可直接当作利润增减。
  `prior_profit` 优先取公告自印的上年数，否则取首次报告值（后者自 2013 年报起才有）。`title_mark` 是巨潮后来加在标题上的字，当天看不到，不得作为特征（`title` 已去掉它）；标“更新后”的原文可能是换过的版本，换在哪天不知道。
  `outliers_to_check` 含日后的数，只供核对。标记为 rehearsal / development 的目录是演练，不得用于研究。

**三个财报项的日频表 `fundamentals/daily_v4/`**（`u0_fundamentals_build.py daily`，约 5 分钟、9 GB；`factors/company_fields.py`，门在 `research/company_fields_gates.py`）：2012-01-04 → 2025-08-29 每个交易日、r33 与 2012–2015 面板的每一行，
`earnings_yield_q`、`roe_q`、`roa_change_4q`、`days_since_report`（最新报告公布后的日历天数）与 `report_overdue`。研究只能经 `factors/company_fields_loader.load` 读取：表、核对表（`reading/sheet.csv`）与核对记录（`g5_reading.json`）的 sha256、面板的 sha256、每个所需股票日都有行，且 `g5_reading.json` 对这份表写着 PASS、有两名不同的读者、两份不同的答案、各读完全部行，缺一即拒绝。
**G5：2026-12-26 记录为 PASS**，两名读者各 120/120，彼此没有分歧，与本表没有不符（两份答案存在 `runtime/archives/audits/cycle33/company_fields_reading/`，读的是 v3 的核对表，行与数值相同）。**两名读者都是语言模型，不是人**：A 是 Claude Sonnet 5.6，B 是 Claude Haiku 5.5，六组中的第 4 组因 Haiku 两次漏行，改由另一个 Sonnet 重读；两者读的都是原文，看不到本表和供应商的数。`daily-read` 记录之前只是 "PARTLY READ"：`reading/sheet.csv` 有 120 个读数（511 个与供应商相差 5 倍以上或符号相反的读数，seed 33 与 34 各抽 60 个；从读数里抽，不受留空规则影响，与 v3 是同样的 120 个），须由两名没有建表的人各自对照原文填完；
两人都读完、彼此相差不超过 0.5 元、且都与本表相符才算 PASS。读者只拿 `for_readers/`：同样的行，不含我们的数、供应商的数与抽样批次，旁边是每份公告的原文。`daily-read` 拒绝同一份文件、它的副本，以及被改过的核对表。
**两批不是同样的证据，要分开报告**：seed 33 的 60 个在 `daily_v2` 上已被读过一次，其中 3 个数值后来按读者的发现补上了分位，所以对它们不是第一次核对；seed 34 的 60 个在两名读者之前没有人对照过原文。
手写的 `g5_reading.json` 过不了：它的 sha256 也写死在读取程序里。重建表之后要重新记录，并改这三个常数。
`daily_v1` 至 `daily_v3` 已被取代，勿用（v2 的 60 个读数中 002087.SZ 2022 年净资产漏了"82"分，按规则为 FAIL；v3 见下面"无法比较"一条）。

与 FUND_C33 的定义相比多了五处：

- **我们的定期报告索引缺 83 份**，找到并补入 77 份（`addendum_20261226b/`，原文存在 `addendum_20261226/_raw/`；名单与逐份原因 `configs/fundamentals_addendum_20261226.csv`，只有本表读取）。`v6_20261226a` 的公告索引按巨潮的四个定期报告类别抓取：59 份不在索引里（52 份被归为"其他"012399，7 份没有报告类别），1 份归在业绩预告，
  12 份标题写错年份，5 份标题认不出（"季度报"、"报告公告"）；另 6 份巨潮也没有。没有这些报告时，上一份旧报告会冒充最新的。这只补了供应商有、索引没有、且该公司更早已有报告的；供应商也没有的仍不知道。
  **FUND_C33 与 FUND_F33 的索引有同样的缺口**，两者没有补：FUND_F33 的第一份名单（2026-12-31）中，9 家公司（600217、600262、600498、600727、600801、600889、603365、603444、688356）缺 2025 年三季报，因此缺三项中的 `roa_change_4q`，按其余两项打分；没有一家的数值因此而错。`fund_forward.py` 用同一组类别与标题规则，以后每月都可能再缺一份。
- **`report_overdue` = 1 时三项留空**：最新报告期早于依法已到期的一期（4-30 年报与一季报、8-31、10-31，次日起算）。2020 年因疫情获准延期的公司也算逾期。
- **总资产一季内翻倍或减半（`ASSET_JUMP` = 2.0）时三项都留空**：借壳当季的单季利润 = 新公司累计数 − 旧壳累计数，可能含另一家公司的一整年；`roa_change_4q` 在一年后的那一季同样留空，因为它减去的正是这一季。**刚上市募资的公司与大并购的季度也会因此留空**，并非都是借壳。
- **无法比较时三项也留空**（v4 新增）：本季或上一季的总资产没有读到、不是正数、或上一季的报告当天还没有公布，就不知道公司是否已换了一家；`roa_change_4q` 还要看一年前的那一季。与 v3 相比只有这一个原因，v3 没有留空：
  `earnings_yield_q` 37,319 格（570 个公司季度，多为刚上市、没有更早报告的公司，以及年报晚于一季报的公司）、`roe_q` 7,785 格（128）、`roa_change_4q` 3,453 格（95，其中 1,270 格只因一年前的那一季）。另有 38 格（002210.SZ，2020 年一季报）在 v3 里是用当天还没有公布的年报总资产判为翻倍而留空的，现在归在这一条。
- **数字在原文中断行时补上分位**（`rests_20261226b/figures.parquet`，`broken_figures.py`，只有本表读取）：冻结的读取程序把单独一行的 1–3 位数字当作页码，"701,436,038." 下一行的 "82" 因此丢失。补上 2,852 个读数（"点后断" 1,707、"一位小数后断" 822、"点前断" 323），
  最多差 6,200 元（以万元为单位的一份），相对最多 0.00006%；67 个的下文不能确定，保持原样。下一行若是文字的开头（"12月31日"、"10、"）则不取；单独一行的页码与分位无法区分，只能靠别的来源：可比的 2,480 个中 2,479 个与供应商到分相同，另 1 个（600141.SH 2024 年三季报）差 1 分，我们的与原文相同。**没有发现断在整数部分而读错的**：把整数处的断行接上重读，没有一个读数因此变对；与供应商逐位比较，也没有一个是少了或多了几位数字。`v6_20261226a` 有同样的缺分，没有改。

使用前须知：

- 公告只有日期没有钟点，从公布日的**下一个交易日**起算，比"当晚 22:00 已知"晚一个交易日。
- 读数从 2013 年年报开始：2014-04 之前三项几乎全空，`roa_change_4q` 到 2015-04 底才齐。G3 只由 2016–2025 年决定；**2014–2015 年没有达到登记的覆盖下限**（2014-04-30 为 81%）。研究宇宙（r33 打分面板）2016–2025 年各年有两项以上的占 96.1%–99.3%，`roa_change_4q` 为 85%–97%。
- G1 只是一致性检查（同一程序、同一输入算两次），查不出定义或读数的错。
- 单季利润 = 首次公布的累计数之差：**后一季会吸收对前一季的更正**，更正多大，这一季就错多大。
- 极值多来自定义，净资产接近零时 `roe_q` 可以很大。**先取截面排名；不要用截尾代替排名**。
- 市值所用总股本的已知缺点（审计所见）：61 个除权日上市值错 10% 以上；配股晚 3–8 个交易日入账；002506.SZ 在 2015 年有 91 个交易日只有一半。
- **第四季度的单季数常常看不到**（统计审计员，2026-12-26，另写程序重算 12,114,102 行，零差异）：年报与一季报同时公布时，只剩一季报可见。与三季报相比，能看到第四季度单季数的公司 2016 年有 77%，2022–2024 年只有 51%–52%：
  约一半公司的年末减值不会出现在三项里。
- **空缺主要来自上市时间，不是随机的**：`roa_change_4q` 在上市不满一年时 100% 为空，第 365–550 天 77%，第 550–730 天 7%，之后 2%。2017–2018 与 2021–2022 年新股多，这一项是“老公司”的样本。另两项没有这个问题。
  所以“缺失”标志主要表示上市不满两年：作对照的模型也要有同样的标志（不含数值），否则标志的贡献会被算作财报的贡献。
- 研究宇宙（r33 打分面板，907 万行）的覆盖率 %：

  | | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 合计 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | `earnings_yield_q` | 97.0 | 96.1 | 97.6 | 98.6 | 97.4 | 97.1 | 97.7 | 98.0 | 98.8 | 99.3 | 97.8 |
  | `roe_q` | 96.6 | 95.9 | 97.3 | 98.3 | 97.2 | 96.9 | 97.5 | 97.8 | 98.5 | 99.1 | 97.6 |
  | `roa_change_4q` | 88.3 | 85.3 | 85.8 | 93.7 | 91.4 | 86.5 | 87.3 | 90.6 | 93.8 | 96.7 | 90.1 |

  银行最差：`roe_q` 空 26%（2014 版行业）、15%（2021 版）。可用起点：前两项 2014-05-05，`roa_change_4q` 2015-05-04。
- 负的 `earnings_yield_q`（17.6% 的行）次序没有错，但在亏损公司之间它表示“每元市值亏多少”，不是便宜，与 `roe_q` 大半重复（秩相关 0.83）。18% 的交易日里各公司的最新报告不是同一季，混在一起排名会有偏差：在同一报告季内排名。

不要用于 PIT 研究：`financial_features.build_financial_features`（全样本去极值；对累计值直接 shift）、
`AkShareFinancialProvider`（把最后公布日当首次公告日）、`runtime/data/v7/silver/fundamentals`（同因，且约 3,650 只）。
同花顺/扶摇：无凭据（`NO_CREDENTIAL`），文档中也未见首报口径字段。

# A. A股数据底座 / A-share Data Foundation（原 ashare_data_foundation.md）

本文档描述 U0 全宇宙数据底座的实现、供应商能力矩阵、运行命令与验收口径。所有
状态均由**真实产物**推导（capability matrix / coverage matrix / validation report /
PIT interval manifests），不存在硬编码通过的关卡。

## 1. 架构 / Architecture

```
scripts/ashare_capability_probe.py   实网能力与授权探测 -> capability matrix
scripts/u0_security_master.py        证券主表（含退市）  -> security_master.parquet
scripts/u0_acquire_bars.py           可续跑日线采集      -> bars/<provider>/sym_*.parquet
scripts/u0_pit_intervals.py          日历/复权因子/分红/停牌/ST -> pit/*.parquet
scripts/u0_acquire_intraday.py       分钟线（分板块抽样）-> intraday/minute_bars.parquet
scripts/u0_assemble_panel.py         装配唯一复权口径面板 -> panel/daily_bars_raw.parquet
scripts/u0_validate.py               校验与对账           -> validation/validation_report.json
scripts/u0_adjustment_forensics.py   复权口径取证         -> validation/adjustment_forensics.json
scripts/u0_audit.py / u0_bar_readiness.py / u0_pit_readiness.py
                                     三份证书（同一 evidence 模块推导）
```

核心库位于 `src/quantagent/data/ashare/`：

| 模块 | 职责 |
|---|---|
| `symbols.py` | 规范化标识：代码 → 交易所 / 板块 / 证券类型；后缀与代码矛盾时**抛错**而非静默改所属交易所 |
| `contracts.py` | 每个数据族的 schema + 单位 / 复权 / 时区语义 + provenance 列 |
| `http.py` | 按 host 限速、有界重试、失败分类（腾讯用 **501** 表示限流，不是 429） |
| `env.py` | 载入仓库 `.env`（后台任务此前因缺 `TICKFLOW_API_KEY` 直接 KeyError 崩溃） |
| `sources.py` | 真实 provider adapter（TickFlow / 腾讯 / 新浪 / 东财） |
| `acquire.py` | 可续跑、分区落盘、逐次尝试写 ledger 的采集器 |
| `readiness.py` | 由产物推导的 U0 关卡与三份证书 |

## 2. 运行环境事实 / Runtime facts

- **出网仅开放 TCP 80/443**。因此 `baostock`（10030）与 `mootdx`/`pytdx`（7709）
  在本运行环境**不可用**，probe 中记为 `BLOCKED_BY_ENVIRONMENT`。
- `xtquant`（QMT/MiniQMT，Level-2 的常规合法来源）为 Windows 客户端，未安装。
- `TUSHARE_TOKEN` 未配置 → tushare 记为 `NO_CREDENTIAL`。
- `QLIB_PROVIDER_URI_1D` / `_1MIN` 指向的目录**不存在** → qlib 记为 `MISSING_DATA_ROOT`。

## 3. 供应商能力矩阵（实测）/ Provider capability

以 `scripts/ashare_capability_probe.py --allow-network` 生成，
产物：`runtime/data/u0/capability/provider_capability_matrix.{csv,json}` 与 `.md`。

| 数据族 | 实测可用供应商 | 说明 |
|---|---|---|
| 日线（raw / qfq / hfq） | TickFlow, 腾讯 | TickFlow 含 `amount`；腾讯**不提供成交额** |
| 证券主表 | TickFlow `exchanges.get_instruments` | 含 name（带 ST/*ST 前缀）、listing_date、股本、涨跌停价 |
| 退市名单 | SSE / SZSE（经 akshare 包装） | 冻结表 361 条；`delisting_fresh/` 每日刷新（2026-12-22：371 条，原 361 条日期不变） |
| 交易日历 | 新浪（akshare）；次年未出时用官方休市通知 | 8,797 个交易日，1990-12-19 起；2027 年 243 日（国办通知，暂定） |
| 沪深 300 收盘价 | 新浪日 K（约四年） | 盲测打分唯一要用数值的指数输入；`raw/index/csi300_daily.parquet` 逐行带来源，与训练所用的 873 个共同交易日 0 差异 |
| 停复牌登记 | 深交所报表 1798 / 上交所 `GW_PL_JYTS_TFPXX` | 每只证券的**全部**历史停牌（东财只有最新一条） |
| 复权因子 / 公司行动 | 新浪 `hfq.js` | 每个除权事件一条，含生效日；覆盖含退市股 |
| 分红送转 | 新浪 F10 | 含公告日 / 登记日 / 除权除息日 |
| 停牌区间 | 东财停复牌报表（按交易日快照） | 快照带停牌起始日，可折叠为区间 |
| 分钟线 | 腾讯分时（1 分钟，最近五个交易日）、东财（1 分钟趋势） | 供应商只有滚动窗口；2010 → 2026-08-07 的历史用固定版本的公开合集（§1） |
| 实时行情 + 五档盘口 | 腾讯 `qt.gtimg.cn`、TickFlow `quotes` | **Level-1 聚合五档，不是 Level-2** |
| 资金流（大单分类） | 东财 | 该 host 按 IP 限流，失败被记录而非吞掉 |

### TickFlow 授权边界（逐方法实测）

| 方法 | 结果 |
|---|---|
| `klines.get`（日线，单票） | SUPPORTED |
| `instruments.get` / `exchanges.list` / `exchanges.get_instruments` / `universes.list` | SUPPORTED |
| `quotes.get_by_symbols` | SUPPORTED |
| `klines.batch` | UNAUTHORIZED（无日/周/月K线批量查询权限） |
| `klines.intraday` / `intraday_batch` | UNAUTHORIZED（无日内分时查询权限） |
| `klines.ex_factors` | UNAUTHORIZED（无除权因子查询权限） |
| `depth.get` | UNAUTHORIZED（无市场深度查询权限，市场 CN） |
| `financials.*` | UNAUTHORIZED（无公司财务数据查询权限） |

实测限速：**10 请求/分钟**（`RateLimitError 请求频率超限 (10/min)`）。

### Level-2

Level-2（逐笔委托 / 逐笔成交 / 十档）在本环境**没有合法可用通路**：TickFlow 的
`depth.get` 明确返回未授权；公开源（腾讯 / 新浪）只提供五档聚合快照，属 Level-1；
QMT/xtquant 为 Windows 客户端且未安装。因此 Level-2 记为**外部授权阻塞**，
capability matrix 中 `l2_depth` 家族的可用供应商为空，不做任何"已支持"的声明。

## 4. 单位与复权口径 / Units and adjustment

- `volume` = **股**。供应商原始单位**不是**每个供应商一个常数（Round 29 实测）：
  东财日线 = 手；新浪日线 = 股；腾讯日线主板/创业板 = 手、**科创板 688/689 = 股**
  （akshare PR #7328）；akshare ≥ 1.18.69 的 `stock_zh_a_hist_tx` 对所有 `sz000*`
  代码跳过自己的 ×100，所以 000001.SZ 返回的是手。因此 scale（×1 / ×100）由
  `quantagent.data.ashare.units.infer_volume_scale` **按每次响应**判定：只有一个候选
  使 `amount / volume` 落在 `[low, high]`（≥95% 行）才算 verified；否则
  `quality_status = UNIT_AMBIGUOUS`、`volume_unit = shares_unverified`，绝不写成 OK。
  无成交额的响应（腾讯 `fqkline`、akshare 1.18.60 的腾讯形状）只能套用板块先验，且保持未验证。
- `amount` = **CNY**；腾讯 `fqkline` 日线**不含**该列，由 provenance 与 `amount_coverage` 如实记录。
- akshare 只允许 `adjust=""`（raw）。供应商 qfq/hfq 在 canonical 路径上直接拒绝：东财/腾讯
  的 qfq 是**减法**、新浪是**乘法**，且每个新除权日都会改写历史（取数日依赖）。
  已有面板用 `scripts/audit_market_panel_units.py` 审计（价格对 U0 raw 的比值是否在
  除权日跳变 ⇒ qfq-as-of-fetch ⇒ `point_in_time_valid` 被判 REFUTED）。
- akshare 版本是数据契约的一部分：安装版本 ≠ `pyproject.toml` 的 pin 时日线 provider
  直接失败（`QUANTAGENT_AKSHARE_VERSION_OVERRIDE=<installed>` 为显式确认）。
- 面板 `daily_bars_raw.parquet` 为 **raw 未复权**，复权因子单独存放于
  `pit/adjust_factors.parquet`，下游按需应用。

口径由 `u0_adjustment_forensics.py` 用除权日因子回放取证，而不是靠字段声明：

| 面板 | 事件数 | 符号一致率 | 判定 |
|---|---|---|---|
| 新 `u0/panel/daily_bars_raw.parquet` | 1,853 | 0.945 | **RAW** |
| 旧 `full_universe_market_panel.parquet`（全量） | 9,611 | 0.540 | ADJUSTED_OR_MIXED |
| 旧面板 · `source_track=frozen_cohort` | 9,407 | 0.532 | ADJUSTED_OR_MIXED |
| 旧面板 · `source_track=u0_backfill` | 204 | 0.946 | RAW |

即：旧面板把 3,872 只**前复权**证券与 235 只**未复权**证券合并，却在 manifest、
coverage summary 与就绪证书里统一声明 `adjustment_method = "none"`。

## 5. 缺口语义 / Session gaps

新面板**只包含实际成交的交易日**，不再写入 NaN 行。存续期内没有 bar 的交易日
落入 `panel/session_gaps.parquet`，并被分类为：

- `SUSPENDED` —— 命中供应商提供的停牌区间（带停牌原因）；
- `MISSING_UNEXPLAINED` —— 没有停牌记录覆盖；`evidence` 列注明是否落在停复牌
  快照窗口之外。

停复牌快照的覆盖窗口在 `pit/suspension_manifest.json` 里显式给出；窗口之外的
交易日**不会**被当作"无停牌"。

**Cycle 32 实测更正（2026-11-25）**：`stock_tfp_em(date=D)` **不是**"D 日停牌快照"，
而是**取数时刻每只证券最新的一条停牌记录**中起始日不早于 D 的那些（148 个快照里
372 个代码各恰好 1 条；U0 的 2,157 区间 = 2,157 只证券同理）。对面板做一致性检查：
891 个声称停牌的交易日中 4 个有 bar（这是**一致性检查，不是精度估计**——没有独立的
真值）。同一证券**更早的停牌会被后来的覆盖**，召回**未测量**且确定不完整；只能靠
每天取数把每次停牌在它还是"最新"时记下（`fresh_blind_daily.step_suspension_refresh`）。
因此"该交易日有快照文件在盘"这道门在此语义下**基本不起作用**（任何日期的查询都返回
同一份最新列表），真正的证据只是记录自带的 (停牌时间, 停牌截止时间)。

**交易所停复牌登记（Cycle 33，`u0_pit_intervals.py halts` → `pit/suspension_exchange/`）。**
这是上述召回缺口的修法：两家交易所的登记都保留每只证券的全部停牌。深市是事件流水
（停牌/取消停牌/盘中临停），按时间回放成区间；沪市是区间记录，只取 `controlType=TR`
的整日停牌。盘中临停不产生停牌日。仍在停牌的区间只写到该交易所最后一次完整读取日。
一次读取不完整、整月零记录、记录数与声明不符、字段变形，缺少现表同期已有的停牌
（按证券 + 起始日比较），或重开、延长已结束的停牌，都报错并保留旧表；原始月份先解析通过才落盘。
按证券逐只查询得到的行标 `quality_status=SEEDED_PER_SECURITY_QUERY`：停牌本身有效，但不代表全市场已读，
刷新时原样保留，直到一次完整登记读取取代。登记已读的时段内只认登记，东财只补其余时段：东财把
002898.SZ 记为 2026-06-26 停牌，而当天有成交。实测：沪市 2024-01→2026-07
U0 面板的 2,930 个缺口 100% 命中登记；深市 2024-01→08 的 1,235 个缺口命中 1,182 个（95.7%，
其余 5 只中 4 只的停牌早于抓取起点）；两市声称停牌的日子里都是 0 根有成交的 bar。`www.szse.cn`
在约 100 次请求（2 次/秒）后拒绝本机，至 2026-12-23 00:32 未恢复，所以现有 FRESH 窗的深市区间
只来自当天逐只查询的 15 只证券，不是全市场读取。限速已改为 2.5 秒/次，遇拒绝即停、
次日续读；每次运行每个交易所最多新读 3 个月（`--months-per-run`），积压分几天补完。同一拒绝也让
2026-12-23 06:00 的 ST 登记刷新失败、追数中止。

**停牌证据目录的契约**（`session_gaps.load_suspension_evidence`，按强度排序，先命中者为准）：
每个来源一个目录，含 `suspension_intervals.parquet`（`symbol, effective_start,
effective_end`（含）`, suspension_reason, evidence` + 出处列）和 `covered_sessions.parquet`
（`trade_date`）。每日收盘行情快照可直接作为又一个目录接入：每只停牌证券每日一条单日区间、
自己的 `evidence` 名。

**内部空洞重取（`scripts/repair_panel_holes.py`）。** catch-up 只追加面板末日之后的日期，
当天供应商没给的 bar 以后永远不会再取。该脚本对每个无证据解释的缺口重新请求 TickFlow，
只有当返回与面板已有 bar 的收盘价、成交量一致且 成交额/成交量 落在 [low, high] 内才采用，
只加缺的那几天，来源标 `tickflow_hole_repair`，并重算空洞后第一根 bar 的涨跌停标志。
脚本只载入窗口部分（峰值 1.6 GiB，原 11.8 GiB），更早的行按 row group 原样复制；写完回读比对，除声明的新增行和
改动的单元格外有任何差异，或期间面板被别人写过，都拒绝替换（`quantagent.data.ashare.panel_version`）。
供应商没有的仍为 MISSING_UNEXPLAINED，7 天后再问。ST 状态既无带日期证据、又无可承载值的
行不加入（600037、601958、603156、603366、605116 的 05-19→07-24 与 600636 的退市整理期）。

**FRESH 窗的涨跌停标志（2026-12-23 已更正，D-F5）。** 涨跌停价按四舍五入到分，规范实现是
`quantagent.market_rules.ashare.limit_price_cents`；旧写入代码用了 Python 的 half-to-even。更正了 734 个标志：舍入 159 个，
按错误涨跌幅写入 575 个（多为主板 ST 在 2026-07-06 改为 10% 后仍按 5%，或 ST 状态事后更正而标志未重算）。
收盘价在涨跌幅之外的 160 行（整理期首日无涨跌幅、除权日）和未解释空洞后的 5 行保持原值。面板旁的 `limit_rule.json`
记录现行舍入规则，所有写入者从它取规则；若它标 `pending`（更正中途被打断），所有写入者拒绝写入，直到同一命令重跑完成。

v7 silver 面板同样只保留成交日。FRESH 账簿用 `quantagent.data.ashare.session_gaps`
把开市日缺 bar 分为 `SUSPENDED`（命中带日期停牌区间）/`DELISTED`（带日期退市**当日**及之后：361 个退市日无一成交）/
`MISSING_UNEXPLAINED`；**只有** SUSPENDED 补成显式行（`is_suspended=1`、量额 0、
OHLC = 上一成交日原始收盘价，仅作估值标记、不可成交），其余保持缺失，严格模拟器照旧
以 `missing_execution_bar` 拒绝。与认证 r29 执行面板不同：后者把 MISSING_UNEXPLAINED
也补成不可交易行；FRESH 路径更严格。"面板最新"≠"面板完整"：`step_freshness` 与健康
检查按 `panel_integrity` 报告逐日覆盖、未解释内部缺口、无证据停更的证券和非带日期证据
的 ST 来源行。

**FRESH 沪市 2026-05-19..07-24 的 ST 掩码是当前快照，标签不保护 FRESH。** 这段沪市
行没有带日期的 ST 证据（沪/北的带日期证据从 2026-07-27 才开始）。重打标签
（`reflag_fresh_st_provenance.py`）和补数（`backfill_fresh_trailing_symbols.py`）给这些
行打上 `current_snapshot_broadcast_unverified_no_dated_evidence`，但 `is_st` 的取值仍是
当前快照。这个标签**只**让 v7 训练集构建器拒绝把 `is_st` 当特征；FRESH 的决策与成交
仍然读这个取值：选股资格 `eligible_rank_lists`（`scripts/analysis/exp011_book_churn.py`
剔除 `is_st`）、严格模拟器 `_apply_st_policy`、以及 `tradability_flags` 按 ST 选
±5%/±10% 涨跌停。后果：后来才被 ST 的股票在当时会被错误剔除，可能使该段收益**偏高**。
这是 FRESH 的已知偏差，不是已修复项。

**更正 c795571 的说法**："375 个 dark 名"是指 **2026-11-24 在面板上没有 bar** 的队列
内证券，**不是**"供应商返回空"。补数抽查的 5 个里有 4 个拿回了完整历史，只有
000016.SZ 有 52 个未解释交易日。真正被供应商空答的名单只以 catch-up 每次合并时写出的
`vendor_empty_no_evidence.json` 为准。

**交易日历的延长（Cycle 33，`quantagent.data.ashare.calendar_notices`）。** 每日 06:00 运行
`u0_pit_intervals.py calendar`。新浪没有次年时依次取：上交所年度休市通知
（`DERIVED_EXCHANGE_NOTICE`），否则国务院办公厅节假日通知（`PROVISIONAL_STATE_COUNCIL_NOTICE`，
暂定）。推导规则：交易日 = 周一至周五 − 休市日 − 除夕（除夕一条由 2024 年通知归纳，
故 2024 年不算独立验证；2014 年除夕 2014-01-30 开市，不适用）；调休上班的周末**从不**开市。通知正文中的
星期、天数和复市日期都要自洽，否则拒绝。原文存 `pit/_calendar_notices/`，manifest 记录 URL、
发布日期和哈希。新浪出数后两者必须**完全一致**，否则退出码 4、表不变、健康检查报 FAIL；历史只能
延长，不能缩短或改写。验证：国办规则对 2016、2017、2021–2026 年、交易所规则对 2023–2026 年与
新浪均 0 差异；其他年份的差异都来自事后修改的安排（2015-09-03、2019-05-02、2020-01-31 等），
这类修改正是对账要拦下的。2027 年：243 个交易日，首日 2027-01-04；工作日休市 01-01、02-05、
02-08..12、04-05、05-03..05、06-09、09-15、10-01、10-04..07。超出日历的窗口，所有写面板的路径
一律拒绝。

## 6. 操作命令 / Operator commands

```bash
# 0) 实网能力与授权探测（先跑，别直接大规模回填）
AI_quant_venv/bin/python3 scripts/ashare_capability_probe.py --allow-network

# 1) 证券主表（TickFlow 实例列表 + 交易所退市名单 + 冻结主表）
AI_quant_venv/bin/python3 scripts/u0_security_master.py --allow-network

# 2) 日线采集（可续跑；TickFlow 为主，腾讯为回退）
AI_quant_venv/bin/python3 scripts/u0_acquire_bars.py --allow-network \
    --providers tickflow --staging-name tickflow_raw --max-minutes 600
# 第二个 worker 从宇宙另一端收敛，避免与第一个重复排队
AI_quant_venv/bin/python3 scripts/u0_acquire_bars.py --allow-network \
    --providers tencent --staging-name tencent_raw --order reverse \
    --skip-if-in tickflow_raw,legacy --max-minutes 420

# 3) PIT 区间表
AI_quant_venv/bin/python3 scripts/u0_pit_intervals.py calendar   --allow-network
AI_quant_venv/bin/python3 scripts/u0_pit_intervals.py factors    --allow-network --max-minutes 120 # 只在 pit/ 还没有这张表时；续取写入新文件夹（--out-dir）
AI_quant_venv/bin/python3 scripts/u0_pit_intervals.py dividends  --allow-network --max-minutes 150
AI_quant_venv/bin/python3 scripts/u0_pit_intervals.py suspension --allow-network --start 2012-01-01 --max-minutes 240
AI_quant_venv/bin/python3 scripts/u0_pit_intervals.py st
# 每日证据（06:00 链自动运行）：交易所退市名单与停复牌登记
AI_quant_venv/bin/python3 scripts/u0_pit_intervals.py delistings --allow-network
AI_quant_venv/bin/python3 scripts/u0_pit_intervals.py halts      --allow-network --start 2026-04-01

# 4) 分钟线（分板块抽样，公开源只有滚动窗口）
AI_quant_venv/bin/python3 scripts/u0_acquire_intraday.py --allow-network --per-board 40 --frequency 5

# 5) 装配 + 校验 + 取证 + 三份证书
AI_quant_venv/bin/python3 scripts/u0_assemble_panel.py
AI_quant_venv/bin/python3 scripts/u0_validate.py --allow-network
AI_quant_venv/bin/python3 scripts/u0_adjustment_forensics.py
AI_quant_venv/bin/python3 scripts/u0_audit.py
AI_quant_venv/bin/python3 scripts/u0_bar_readiness.py
AI_quant_venv/bin/python3 scripts/u0_pit_readiness.py
```

**中断与续跑**：采集器按 symbol 分区落盘并写 ledger。重跑同一命令会跳过已完成
分区；`PERMANENT` / `ENTITLEMENT` 类失败不再重试，`TRANSIENT` / `RATE_LIMITED`
会重试。在 staging 同级目录放置 `<staging>.cancel` 可让运行中的任务安全停止。

以上命令只从命令行或定时任务运行，不能从网页启动。认证面板的结论在工作站 `/governance`，
各数据集的新鲜度在首页。

## 7. 就绪判定 / Readiness

`FULL_UNIVERSE_DATA_READY` 仅在以下**全部**由产物证实时给出：

1. integration — 五类证据文件齐备；
2. provider — 每个强制数据族都有实测可用供应商，回退供应商**被实际调用过**；
3. identity — 主表覆盖全部板块、含退市股、符号规范化校验通过；
4. coverage — 主表中每只证券都有行情；
5. quality — 校验清单无 FAIL 且无 NOT_RUN；
6. pit — 强制 PIT 字段全部有来源。

任一环节缺证据即 `NOT_READY_*`，训练保持禁用。**不允许**为拿到 READY 而放宽关卡。

## 8. 已知外部阻塞 / Known external blockers

| 项 | 状态 | 原因 |
|---|---|---|
| Level-2（逐笔 / 十档） | BLOCKED | TickFlow 未授权；公开源仅五档 L1；QMT 为 Windows 客户端 |
| 历史 ST 区间（沪市，2016-01-04 → 2026-07-24） | ACCEPTED | 两个来源加公告核读（ENG_ST35）；面板 r33 已使用，r29 与盲测窗仍按“未知”处理 |
| 历史 ST 区间（北交所，2026-07-27 之前） | BLOCKED_BY_DATA | 无带日期登记；cninfo 公告重建（ENG_ST30）未通过预注册 HOLDOUT（2026-07-27 起由 ENG_ST31 覆盖）；Fuyao/HiThink、Qlib 均无 ST 历史（2026-11-24 复核）；baostock `isST` 需 10030 端口 |
| 财务报表 / 估值（TickFlow） | UNAUTHORIZED | 需另购权限；akshare/新浪为替代路径 |
| baostock / mootdx | BLOCKED_BY_ENVIRONMENT | 运行环境只放行 80/443 |
