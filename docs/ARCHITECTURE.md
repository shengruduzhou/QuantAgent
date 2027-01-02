# 系统架构 / Architecture

本文描述**实际运行**的系统，由 AST 引用图 + CLI 注册 + JobRunner 白名单 + crontab + CI 推导。治理规则见 [GOVERNANCE.md](GOVERNANCE.md)，
数据见 [DATA.md](DATA.md)，运维见 [OPERATIONS.md](OPERATIONS.md)。

## 1. 入口 / Entry points

| 入口 | 位置 | 说明 |
|---|---|---|
| CLI | `quantagent`（`quantagent.cli:app`，Typer） | 47 个顶层命令（含 `paper` 子命令组）；`QUANTAGENT_ENABLE_LEGACY_CLI=1` 只再开放做T 复现命令 `run-do-t-overlay-v8` |
| Web API | `python -m services.quant_api` | FastAPI，同时托管 `apps/quant-ui/dist`（React VNext） |
| JobRunner | `services/quant_api/services/jobs.py` `COMMANDS` | 网页能启动的 7 个命令（4 个 CLI + 3 个脚本），统一经 `scripts/job_supervisor.py`；其余命令只从命令行运行 |
| 定时任务 | 用户 crontab（8 条） | 见 OPERATIONS.md §定时任务；systemd 单元已删除 |
| 混合模型的一晚 | `scripts/hybrid_tonight.py`（人工起，每个交易日） | 收齐当天数据 → `hybrid_later_tables.py`、`u0_flow_tables.py` 建表 → `hybrid_evening.py` 在名单日打分、出名单、重算核对；只供查看（LIST_C37），不经过委托路径 |
| 财报组合的前向纸面账 | `scripts/fund_forward.py`（人工起，每月末） | 名单与账本（FUND_F33）；估值 `scripts/fund_forward_value.py` 在所有者同意以前拒绝运行（第 36、60 个月除外） |
| CI | `.github/workflows/*.yml` | 全量 pytest（按 `requirements/ci-constraints.txt` 精确安装）+ 依赖审计 + 5 个 smoke 脚本；每周 `Dependency Drift` 用范围内最新版本跑全量 |
| 规范评估器 | `scripts/baseline_protocol.py` variant C | 唯一可信收益数字入口 |

## 2. 研究链路与权威模块 / Live flow and authoritative modules

```
数据   quantagent.data.ashare (adapters/units/contracts/readiness)  ← scripts/u0_*.py
  │    gold: scripts/build_u0_full_universe_gold.py → data.ashare.gold_bridge / execution_panel
因子   factors.alpha101 / gtja191 / cicc_ashare80 / alpha181；DSL factors.expr；
  │    LLM 闭环 factors.factor_synthesis（synthesize-factors-v7，受 expression_safety 约束）
数据集 data.dataset_builder.v7_training_dataset（拒绝 post-decision 列）
训练   training.v7_experiment（run-full-real-training-v7）；training.ft_transformer_trainer（train-v8-deep）
对比   research.model_comparison（audit-nonlinear-factors）；fusion.search（search-factor-fusion）
预测   training.v7_predictor；portfolio.multi_horizon_blender
组合   portfolio.v7_target_weights.build_candidate_weights（只输出 target_weights）
回测   backtest.strict_v8 → backtest.ashare_execution_simulator(_impl)
  │    → execution.order_manager / virtual_broker / fill_simulator / cost_model
评估   backtest.paper_report；quant_math.performance（PSR/DSR/MinTRL）；backtest.quarantine
纸面   paper.continuous_execution / daily_loop → execution.paper_adapter → paper.broker + paper.risk.RiskEngine
```

单一来源（同一概念只在这里实现，其他位置应委托它）：

| 概念 | 权威实现 | 已知残留重复（ROADMAP P1-3） |
|---|---|---|
| A 股交易规则（涨跌停、整手、T+1、印花税日程） | `market_rules/ashare.py` | `quant_math/ashare.py` 已委托；do-T 研究路径 3 份 `_symbol_limit_band`（`execution/intraday_features`、`training/do_t_roundtrip_labels`、`research/intraday_dot_ev_backtest`）**不等价故未委托**：无日期（创业板 2020-08-24 前应为 10%）、`920xxx` 北交所按 10% 而非 30% |
| 交易成本 | `execution/cost_model.AShareCostModel` | 未改（改默认值会改规范数字）。`market_rules.trading_costs` 佣金 2.5 vs 3.0 bps；`quant_math/transaction_cost.CostModelConfig`（`backtest/engine.py`、`fill_model`）佣金 2.5 bps 且**印花税固定 5 bps 不分日期**（2023-08-28 前每笔卖出少收 5 bps）；`intraday_fill.CostConfig` 3.0 bps、固定 5 bps 印花税、滑点 8 + 价差 6 bps。冲击定律三处默认均为 10·√p bps |
| 绩效指标 | `quant_math/performance` | Cycle 32：`strict_v8`、`paper_report`（显式 `ddof=0`）、`backtest/engine.py`、`multi_objective_loss`、`beta_decomposition` 的 Sharpe/回撤已委托（≤1e-12）。年化口径仍各异（见 ROADMAP P1-3）：观测频率年化（strict/paper）、固定 252、`beta_decomposition` 244、`(1+均值)^252`（`v7_experiment`、`model_comparison`）、`engine.py` 指数 252/len(nav) |
| 截面 rank-IC | `factors/evaluation.cross_sectional_rank_ic` | Cycle 32：13 处已委托（各自最小截面数 1/2/3/5/20/可配置、inf 处理经显式参数保留，冻结拷贝等价测试）。未委托：`fusion.schemes.factor_ic_series`（常数截面返回 ~1e-17 而非 NaN）、`training/v7_experiment._rank_ic`（先排名后丢 NaN、退化日记 0.0）、`training/diagnostics`（按月混合，非逐日）、`scripts/factor_full_judgment`（全宇宙排名后再筛可交易）、冻结的 `regime_weight_meta`、`scripts/forward_daily_inference.py:337/350`（cron FRESH 链上的 `--validate` 诊断：pandas spearman、无最小截面数）、`scripts/factor_diagnostics.py:99`（宽表 `corrwith` 于全截面排名、`--min-stocks`）、`scripts/eval_fundflow_daily_factor.py:30` 与 `intraday_dot_ev_fundflow_monitor.py:62`（做T 资金流，≥20 名且因子取值数 >5 / ≥50 名）。非 IC（因子间相关/新颖度/单调性，不属本概念）：`factor_synthesis` 1121/1943/1951、`evaluate_discovered_factors` 83/400/405、`lifecycle` 300、`prune_and_cost_price_factors`、`factor_diagnostics.py:127` |
| 走式切分 | `training/splitters.py` + `quant_math/purged_cv` | 若干私有 `_walk_forward_splits` |
| 风控 | `paper/risk.RiskEngine`（订单路径上的唯一一个） | `risk/kill_switch`、`risk/risk_gate` 只服务 `production-readiness` 报告 |
| 组合风险预测（因子暴露、协方差、跟踪误差） | **无**：没有通过验证的实现 | ENG_RISK33 的两个因子模型（市场+7 风格；再加申万一级行业）预注册验证均 **REJECTED**（2026-12-23，见 RESEARCH.md），从未接线，代码已从树中删除（最后一版在提交 `6bf2555`）。`risk/portfolio_risk.py`、`portfolio/portfolio_beta_model.py` 是启发式，不是风险模型 |
| 时点股本 / 市值 | `data/ashare/share_capital.shares_asof` | `security_master` 的 `total_shares`/`float_shares` 是当期快照，用于历史即前视 |
| 时点申万一级行业 | `data/ashare/industry_sw.industry_codes`（表 `pit/industry_sw/`） | 当期快照行业图用于历史即前视；现有消费方尚未切换（ROADMAP） |
| 存储路径 | `config/paths.quant_paths()`（`QUANTAGENT_HOME`） | — |
| 通达信/同花顺日线公式（`metric/`，所有者的指标） | `factors/chart_formula`（解释器与筹码分布近似；复权委托 `gold_bridge.apply_adjustment`）；个股页经 `services/quant_api/services/chart_formulas` 取用 | 分时公式不计算；`factors/technical_indicators` 是研究用特征，语义不同（起始值、缺失值） |
| 一只股票的全历史日线（页面展示，前复权到最后一根） | `services/quant_api/services/stock_history` | 只供展示，不供研究：含 FRESH 窗价格，登记在 `tests/test_u0_extend_panel.py` 的读者名单里 |
| 多重检验试验数 N（DSR 输入） | `research/trial_ledger.TrialLedger.family_count` | Stage-4 `research/experiment_governance.ExperimentLedger`（仅 Stage-4 路径，无 CLI 调用方） |
| 标签口径戳与混用拒绝 | `data/label_contract`（`write_labels_file` / `require_label_convention`） | `factors/executable_labels` 的 `forward_executable_return_*` 用 schema 字段而非文件戳 |

## 3. 安全边界 / Safety boundary

- 终态 `LIVE_DISABLED`：实盘意图在 agent/routing 之前即被 `safety.operating_mode`
  拒绝；`execution/qmt_gateway.QMTGateway` 默认 `dry_run=True`、
  `live_trading_enabled=False`，仓库内没有任何生产构造点。
- LLM / agent 只产出证据、观点、约束与因子表达式；优化器只产出 `target_weights`；
  只有 `OrderManager` 把权重转成订单意图。
- 纸面账户：订单前 `check_order`、开盘与每笔成交后 `check_portfolio`；日亏 = 开盘权益 5%
  当日停买；回撤 20% 人工解除的只减仓锁；无行业图拒买。
- 研究被否决（退出码 3，`rejected`）≠ 工程故障（`failed`）。

## 4. Web 工作站 / Workstation

- UI 规则、设计系统与代码地图见 [UI.md](UI.md)。
- 页面 → API → 产物：`services/quant_api/runtime_indexer` 索引 `runtime/` 产物，
  `services/run_results.py` 从运行自己的产物推导结论（缺失即缺失）。
- **为什么只有一个外壳**：旧 AppShell 无法在不增加耦合的前提下支持多标签、分屏和共享上下文；VNext 通过浏览器与回归
  QA 后旧外壳即删除，不留并行入口，回滚走 Git。
- **为什么融合搜索不输出单一最优**：最大超额、最大年化、最小回撤、样本外稳健互相冲突，所以输出 Pareto 前沿；因子先做
  逐日横截面排名归一再融合，否则权重编码的是量纲。规则见 [AGENTS.md](../AGENTS.md) "Alpha Foundry"。
- 议事会协议及 v2 取代 v1 的理由见 [GOVERNANCE.md](GOVERNANCE.md) §5。

## 5. 刻意保留但不在主链上的代码 / Retained off the main path

| 模块 | 为什么保留 |
|---|---|
| `reconciliation/*`、`streaming/*` | Module One/Two 四引擎复合回放证据（`scripts/module1_composite_replay.py`、`module1_fault_injection.py`；报告写入 `runtime/reports/engineering/`） |
| `backtest/microstructure_simulator`、`data/microstructure/*` | Phase-2 微观结构证据脚本 |
| `rl/*` | 预注册结论 DO NOT ENABLE；保留 harness 以便复现，默认不进入任何生产路径 |
| `backtest/trace_proven_strict_v8`、`execution/live_model_trust*` | 生产证据封装（模型信任证书） |
| `execution/qmt_gateway`、`safety/readiness_tiers` | 实盘接缝与就绪证书契约（安全边界） |
| `fundamental/*`、`data/providers/{financial_cache,pit_cache,akshare_financial_provider,tushare_financial_provider}` | PIT 基本面方向的基础（ROADMAP P1-1）：带 `available_at` 的报表缓存与 `pit_wide_merge_statements` |
