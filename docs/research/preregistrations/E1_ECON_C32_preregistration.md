# E1_ECON_C32 预注册 — E1 类 ridge 组合的成本后经济检验（ROADMAP P1-1）

本文件在**任何产生该策略收益的运行之前**写成并单独提交（提交时间戳即证据）。下列阈值来自
Round 31 写入 `docs/ROADMAP.md` P1-1 的规则，本文件只把它们落实为可执行的定义，**不改阈值**。
结果无论方向一律报告并入账。

唯一的运行前触碰：为确认 R0（数千只等权）在 strict simulator 中的耗时，在 **2017Q1**（训练期、
评测窗之外）用常数分数跑过一次 R0 工程 smoke，收益输出被丢弃（stdout 重定向），只记录墙钟与内存
（12 个信号日、每日约 2,918 名、56 个估值日、25,387 笔成交：墙钟 371 s、峰值 RSS 1.66 GiB ⇒ 全窗 R0 预计 4–5 小时）。
没有运行过任何 ridge 预测、任何 2019+ 的回测。

## 1. 假设 / Hypothesis

H1：在认证 r29 数据上，用 R29 E1 的 158 个去重量价特征、截面 rank 目标的 ridge 打分，
long-only top-50、周频调仓，经规范评估器 variant C（T+1、涨跌停/停牌/ST、整手、参与率 ≤10%、
佣金/印花税/过户费/冲击/8 bps 滑点、分红送转与红利税）后，**净收益稳定地跑赢同一评估器下的
可交易宇宙等权 R0**。

先验：R29 E1 给出毛 rank-IC ≈ 0.096（ridge，389 个 OOS 日），但透明低波+反转 top-50 周频在同一
评估器下 −11.73%/年 vs 等权 +6.89%；周频 top-50 的换手约 0.7/周，成本可能吃掉毛 IC。H1 很可能被拒绝。

**决策后果（ROADMAP P1-1 原文）**：FAIL ⇒ 日频量价 long-only 方向停止，工作转向数据（基本面/一致预期）。
PASS ⇒ 只表示"值得进入 R2/R4 闸门与 FRESH 预注册"，**不是**可交易结论。

## 2. 数据 / Data（只读，绝对路径；sha256 为本文件提交前实测）

| 用途 | 路径（`/home/shanhefu/QuantAgent/runtime/data/gold/` 下） | sha256 |
|---|---|---|
| 15 个基础特征、`forward_return_5d` 标签、打分宇宙、交易日历 | `full_universe/dataset.parquet` | `93689110966d891ad8851a6a4720a99f828dd7fc52c60c8a462274b035be1e5a` |
| Alpha101 因子 | `full_universe/factors_alpha101.parquet` | `462c089b4dddc7adb000ff14010cf8f68f7d8975f01e2b81b30f27f830cd928a` |
| GTJA191 因子 | `full_universe/factors_gtja191.parquet` | `0a0919e98a72ec6b4d1370220089d0b26ac71a49db123626e0ed5a16a4b5386d` |
| 训练域（认证 r29：剔除 t 日 ST、t+1 封涨停、无成交、IPO 未满 60 日） | `full_universe_r29/dataset.parquet` | `b7ca167cd23c96d9394b5175b9092eb99129ab7948129a56f2c93b1b25f7032a` |
| 执行面板（原始价、分红送转、三态涨跌停/停牌/ST） | `full_universe_r29/execution_panel.parquet`（manifest content_hash `682740a03aec19bb`） | `2dd41e63a883cecf77ee1a415fb41decc7e2048330c2ed1d4eeee08cb5aa0e71` |
| 隔离窗配置 | `configs/quarantined_windows.json`（仓库内） | `79c1f33c1d4968cfa26b22f96a72187cf93cae7069a8d987a3c7a9dbc6eae69c` |

两个 gold 数据集的特征哈希（`644f9b3948931638`）与标签哈希（`8002462f3266fc83`）相同；r29 是
full_universe 行的子集，标签逐值相同（600519.SH 抽检 2,563 行差 0）。

**时间边界**：所有读取都带 `trade_date <= 2025-08-29` 过滤；训练行要求标签退出日 ≤ 训练截止日，
且经仓库守卫 `quantagent.backtest.quarantine.clean_label_mask`（按日历与本股自身第 6 行取较晚者）
判定干净；评测窗经 `check_window` 与评估器自带守卫（fail closed）。QUARANTINE（2025-09-01→2026-05-18）
与 FRESH（2026-05-19→）不读取、不评测。

## 3. 特征 / Features（158 个，与 R29 E1 完全相同）

15 基础量价 + 83 个非占位 Alpha101（剔除 18 个全 NaN）+ 60 个 GTJA191（剔除与其他列逐位相同的
gtja005/042/062/158）。列表钉在 `scripts/e1_econ_test.py::FEATURES`，
`sha256(",".join(FEATURES)) = af6aea28be922f25c19cb535b601cb523e7dacb833a772a61e69b696c32c6c45`。
来源：R29 E1 `e1_run1_decision.json["features"]`（逐项一致）。

变换：每个交易日截面 rank 到 [−0.5, 0.5]（`(rank − 0.5)/n − 0.5`，n 为非缺失数），缺失 → 0（截面中位）。
训练端在训练域内排序，打分端在当日打分宇宙内排序（打分不使用任何 t+1 信息）。

## 4. 标签 / Label convention — delay-1

`forward_return_5d = close_hfq(t+1 行) → close_hfq(t+6 行)`（本股自身行序；已在 5 只股票 12,174 行上
验证逐值等于 `close.shift(-6)/close.shift(-1) − 1`，差 0）。即**信号在 t 日收盘后形成，t+1 收盘入场，
t+6 收盘退出**，与评估器"t 日信号 → 下一交易日收盘成交"的时钟一致。目标 = 当日截面 rank 到 [−0.5, 0.5]。

## 5. 训练/测试日程 / Schedule — 年度扩窗

- 网格：交易日历（`full_universe/dataset.parquet` 中 ≤ 2025-08-29 的全部日期）自 2016-01-04 起
  每第 5 个交易日（与 R29 E1 offset 0 相同）。训练样本与调仓信号日都取这张网格（非重叠 5 日标签）。
- 信号日：网格中 2019-01-01 起、且下一交易日 ≤ 2025-08-29 的日期（最后一个信号在 2025-08-29 之前执行；
  NAV 止于最后一次执行日，评估器不隐式延长窗口）。
- 测试年 Y = 2019, …, 2025（2025 为截至 8 月的部分年）。对每个 Y：`s_Y` = Y 的首个信号日；
  训练截止 `cutoff_Y` = `s_Y` 之前第 20 个交易日（embargo 20 ≥ 标签跨度 6）；训练行 = 网格日 ≤ `cutoff_Y`、
  标签退出日 ≤ `cutoff_Y`、`clean_label_mask` 为真、在 r29 训练域内（`eligible_for_training & entry_feasible`）、
  标签有限。训练起点固定 2016-01-04（扩窗）。Y 年内全部信号日用同一模型打分，年内不更新。
- 模型：ridge（`quantagent.research.model_comparison._ridge_fit_predict`，列标准化 + 截距），
  惩罚 α = 1e-3 × 训练行数（R29 E1 的收缩设定）。无调参、无早停、无特征选择。

## 6. 组合与评估 / Portfolio and evaluator

- 策略：信号日打分宇宙 = 当日 `full_universe/dataset.parquet` 的全部行（B 股由评估器剔除）。
  `scripts/baseline_protocol.py` 的 `evaluate(top_k=50, slippage_bps=8.0, variants=[C_flags_eligible_delay1],
  panel=r29 execution panel, initial_cash=1,000,000)`：信号日剔除停牌/ST/封涨停后取分数前 50、各 1/50，
  下一交易日收盘执行，周与周之间持仓结转。成本模型、印花税日程、参与率、整手全部是 variant C 默认值，不改。
- **R0（可交易宇宙等权）**：同一组信号日、同一打分宇宙、同一评估器与资格过滤，每个信号日对**全部**合格
  名字各 1/n（`evaluate(top_k=None)`，本轮新增的 opt-in 参数，默认路径不变）。**初始资金 1e9 CNY**：
  1M 资金无法以整手持有约 3,000–4,500 只股票（平均每只 ~250 元，低于多数股票一手），R0 在 1M 下会
  大部分持现金而失去等权含义；1e9 时平均每只约 25 万元、对多数名字参与率 < 1%。这是对 R0 的**有利**
  设定（整手误差小），使比较对策略更严格。评估器自带的"无摩擦全 A 等权"基准（含不可交易名字、
  不付成本）作为次要参照一并报告，不进入裁决。
- 两本书的 NAV 必须落在同一组估值交易日上，否则运行作废。

## 7. 指标与通过规则 / Metrics and the PASS rule（全部为 AND，阈值不改）

日收益按 strict_v8 约定：首日收益 = 首日 NAV / 初始资金 − 1。CAGR = 总收益^(365.25/日历天数) − 1
（与评估器 `annualized_return` 同式）。净超额 CAGR = CAGR(策略) − CAGR(R0)。

- **(a)** 净超额 CAGR 的**配对平稳自助法**（Politis–Romano；块长由 Politis–White 在每日主动收益
  `r_s − r_0` 上自动选取；对 (r_s, r_0) 同一索引重抽；2,000 次；seed 0）95% CI 下界 > 0。
- **(b)** DSR ≥ 0.95，族累计 **N = 135**（RESEARCH.md §3：截至 Round 31 非线性/融合族 ≥ 134，加本次 1）。
  因族内其他试验不是在可比收益序列上测得的 Sharpe，跨试验 Sharpe 离散度按**零假设下的估计方差**
  `var_SR = 1/(T−1)`（每期单位，T = 日收益个数）预先声明，经 `quant_math.performance.deflated_sharpe_ratio`
  （本轮新增 `sr_variance` 参数）计算。对**两条**序列都计算：策略净日收益（绝对）与相对 R0 的日主动收益；
  **两者都 ≥ 0.95 才算 (b) 通过**（取更严格的解读，不留选择余地）。
- **(c)** 2019–2024 六个完整年中，至少 4 年净超额（年内复利 策略 − R0）为正；2025（1–8 月）单独报告，
  不计入。

通过 ⇔ (a) ∧ (b) ∧ (c)；否则 FAIL。

**描述性报告（不进入裁决）**：逐年策略/R0/超额表；毛 vs 净（把逐日成本 = 显式费用 + 冲击 + 相对参考价的
滑点 加回日收益得"毛"，差为成本拖累）；评估器 turnover（日均成交额/NAV）、成本 CNY；最大回撤（历史峰值，
含初始资金）、Sharpe、PSR、Sharpe 自助 CI；评估器自带无摩擦全 A 等权基准；容量（每个信号日原始前 50 名中
min(0.10 × ADV20) × 50，取中位与 10 分位）；OOS rank-IC 诊断（仅用标签退出 ≤ 2025-08-29 且干净的行，毛口径）。

## 8. 试验数 / Trial accounting

本预注册 = **1 次试验**（ridge）。E1 设定 GBM（试验 2）**本次不运行**；若以后运行，须先提交本文件的修订
（写明 GBM 设定、N 变为 136、两者的选择规则），再运行。R0 是对照、不计试验。R0 smoke（2017Q1）不是试验。
族累计 N 由 134 → 135。

## 9. 信任分级与产物 / Trust class and artifacts

产出数字的信任四元组：{窗口 = 首次执行日 → 最后执行日（2019-01 → 2025-08），N = 135，
`research_certified_panel_st_incomplete`（沪/北 2026-07-27 之前 ST 状态 UNKNOWN，按非 ST 处理；
走式年度扩窗 OOS），artifact = `runtime/research/cycle32_e1/`}。

运行命令（worktree 代码）：

```bash
PYTHONPATH=<wt>/src:<wt> QUANTAGENT_HOME=/home/shanhefu/QuantAgent/runtime/research/cycle32_e1/qhome \
  AI_quant_venv/bin/python3 <wt>/scripts/e1_econ_test.py --output /home/shanhefu/QuantAgent/runtime/research/cycle32_e1/run1
```

（`QUANTAGENT_HOME` 只把模拟器的 virtual-broker 审计日志引到实验目录，数据一律走绝对路径。）

## 10. 已知局限（事先声明）

- 打分宇宙来自 2026-07-29 构建的 `full_universe` 数据集，构建时剔除了 t+1 停牌（471 行）与入场价缺失
  （5,792 行）——全库约 0.06% 的行用了 t+1 信息，方向上使策略略有利；不修正，入账披露。
- 沪/北历史 ST 未知（按非 ST），策略可能买入当时的 ST 股；评估器报告 `st_unknown_buy_value_share`。
- R0 与策略资金规模不同（1e9 vs 1M），冲击与最低佣金的相对影响不同；见 §6 理由。
- 单一路径、单一 seed 的自助法；周频调仓日固定为网格（未做调仓日相位敏感性）。

## 11. 执行偏差记录 / Deviations（运行中追加）

> **更正（2026-12-22，独立审计）**：原标题称 D1/D2“均在任何 R0 或裁决数字产生之前提交”，**不成立**。策略结果自 05:56 起可见；
> R0 等价性探针的 NAV（前 96 个估值日）写于 18:29 与 19:01，R0 于 19:02:11 重跑，而 D2 提交于 19:02:51。
> 影响：无。D2 只收紧标准（N 135→147），N=135 时同样 FAIL。预注册本身（05:38:56）确实早于预测产物（05:39:35）。

- **D1（2026-11-25，计算等价实现，不改 R0 定义）**：R0 第一次运行（PID 1042991，05:42 启动）在
  `OrderBook.history_of` 的全表扫描下呈 O(E²)：12.6 h 只到第 68/323 个信号，且每 8 个信号的耗时持续增长
  （7→147 min），按趋势需约 180 h。修复 = 按订单索引事件（提交 `f4ff0b0`，返回的事件与顺序完全相同），
  有单元测试对照全表扫描。等价证明：R0 前 20 个信号日（96 个估值日、63,627 笔成交），旧代码（`f74b320`）与
  新代码的 NAV 文件**逐字节相同**（sha256 `76a642ebde86ac1b66317948aebecc0ede5b9925fa8048da5f946f9cdc60e64b`，
  最大绝对差 0.0；墙钟 2,304 s vs 349 s），证据在 `runtime/research/cycle32_e1/r0_equiv_probe/`。
  旧进程于 2026-11-25T19:02:08+09:00 终止，R0 于 19:02:12 在 `f4ff0b0` 上重跑。策略书已在旧代码上跑完
  （844 s），按上述等价性不重跑。R0 的定义（全部合格名字 1/n、1e9 CNY、同一信号日与评估器）未改变。
- **D2（2026-11-25，多重检验 N 取更严格值）**：§7(b) 原定 N = 135（= 134 + 1）。Cycle 32 持久试验台账
  （main `bd92b52`，`quantagent.research.trial_ledger`）经独立复核把非线性/融合族基线更正为 **146**
  （旧 134 把 R29 E1 只算一次）。沿用已知低估的 N 不保守，故 **裁决用 N = max(135, 台账 N) = 147**；
  N = 135 的 DSR 仍一并报告，标注为非约束。DSR 对 N 单调不增，此修订只会让 (b) 更难通过。
  其余阈值与定义不变。
