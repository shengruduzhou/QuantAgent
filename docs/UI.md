# 工作站 / Workstation（UI 规则与代码地图）

本文是工作站规则的**唯一正文**，对 `apps/quant-ui/**` 与 `services/quant_api/**` 的改动有约束力。运行与部署见
[OPERATIONS.md](OPERATIONS.md)，任务控制与策略实验室规则见 [AGENTS.md](../AGENTS.md)。

## 1. 规则 / Rules

### 外壳与信息架构

- 只维护 `apps/quant-ui/src/vnext` shell 与其注册页面。禁止恢复 legacy shell、`?ui=legacy`、第二套路由、第二套
  backend/schema 或单体工作站样式表；`src/pages` 下的 domain page 只在 VNext shell 内使用。回滚走 Git 历史。
- 一个 Global Command Bar、一个分组 Module Rail、携带上下文的 Workspace Tabs、可折叠 Operations Dock；
  不在第二个菜单里重复这些动作。
- 决策总览与训练实验室是所有 domain page 的结构基线：`WorkbenchHeader`、最多 6 项的 `WorkbenchMetricStrip`、
  可审计主画布、右侧 evidence/operation inspector、底部全局 Operations Dock。
- Dashboard 回答系统 / 数据 / 模型 / 组合 / 风险 / 下一步；配置与执行放在专门的 workstation。
- Dashboard 有一个主导叙事，风险与健康是明确的次级层；避免等权 KPI 墙、过小的终端字体、过度边框和低对比元数据。
- 风险雷达图不得作为主要风险决策视图；优先规则、限额、阈值条、违规与可执行队列。
- 回测主上下文只能单选；多实验进入独立 Compare，最多 4 项。模型 / 因子比较也最多 4 项。
- Help 永远留在 QuantAgent 内；vn.py / VeighNa 仅作为 version-pinned design and capability audit source。

### 数据诚实

- 每个显示的数字都能追溯到产物；页面只用真实 API / runtime 数据，不得用 mock / fabricated metric 填空，不给交易建议。
- Empty state 必须解释缺少的 artifact、保持的安全状态和下一步操作，不得留下大面积无说明空白。
- 所有日内 overlay 文案写 `T+1 合规做 T` 或 `T+1 Analysis`，永远不写 `T+0`；做 T 的负结论（无可实现 edge）保持可见。
- 因子发现沿用 `synthesize-factors-v7` 与统一 JobRunner：证据 → 受限 DSL → schema → PIT/leakage → compute →
  IC/decay/correlation/regime → portfolio impact → human review → registry gate。LLM 与 network 均需显式、分离确认。
- 大型 TickFlow/runtime 文件保持服务器侧：网页只提交受限 Runtime 路径；coverage/duplicate scan、quarantine
  transfer、DataRecorder 与 cleanup 都必须内存有界、可取消、可审计。

### 设计系统

- `apps/quant-ui/src/vnext/styles/tokens.css` 是**唯一** semantic 颜色 / 字号 / 间距 / 动效来源，三主题
  （night / dawn / day）定义同一套 token 名。页面禁止写死 hex；缺少的颜色先补进 tokens 再使用。
- 颜色语义分三族，互不重叠：`ui.*`（交互与系统态：azure / violet / cyan / amber）、`status.*`（治理裁决：
  emerald / amber / crimson，必须带文字标签）、`market.*`（A 股**红涨绿跌**，只用于价格与收益数字单元格）。
- `foundation.css` 的七个原语 `atlas-surface`（可带 `data-rail` 信号轨）、`atlas-eyebrow`、`atlas-figure`、
  `atlas-chip`、`atlas-grid`、`atlas-meter`、`atlas-empty` 优先组合使用，不要新造一套。
- 图表统一经过 `EChart` theme adapter，颜色取 `useVNextChartPalette()`（与 `--viz-*` token 一一对应）；禁止写死只在
  深色模式可读的轴线、tooltip 或 dataZoom 配色。
- K 线和时序图：滚轮只缩放、左键拖拽只平移、slider 可直接调整窗口，键盘提供 pan/zoom/latest/all；React rerender
  后保留手动窗口。

### 验证

前端改动后运行 `npx tsc --noEmit && npx vitest run && npx vite build`（API 托管构建出的 `dist/`）。持久的设计决定写进本节。

## 2. 代码地图 / Code map

| 部分 | 位置 |
|---|---|
| 外壳、标签页、命令面板 | `apps/quant-ui/src/vnext/shell`、`vnext/workspace` |
| 路由注册 | `apps/quant-ui/src/vnext/shell/WorkspaceRoutes.tsx` |
| 页面 | `apps/quant-ui/src/vnext/*`、`apps/quant-ui/src/pages`；API 客户端 `src/api` |
| API 路由 / 服务 | `services/quant_api/routes`、`services/quant_api/services` |
| 产物索引与适配 | `services/quant_api/runtime_indexer`、`services/quant_api/adapters` |
| 任务白名单 | `services/quant_api/services/jobs.py` `COMMANDS` |

路径一律经 `quant_paths()` 解析。实时进度用 SSE。

## 3. 对象语义映射 / Object mapping

| UI concept | Existing code / artifact | Confirmed data | Adapter action |
|---|---|---|---|
| 股票池 | `reports/v8/**/hybrid_stock_pool.parquet`（历史产物，仓库内已无生产者） | symbol、sector、scores、action bucket、rank | direct + normalize |
| K 线 | market panel | OHLCV + amount + tradability flags | filter by symbol/date and downsample |
| 因子定义 | FactorRegistry、Alpha101/181/CICC/GTJA source | meta or source-derived formula/description | AST/source catalog |
| 模型训练 | FT metrics/config/schema、registry | training history、features、horizons、GPU/config | direct |
| 模型推理 | predictions parquet、ensemble composite | alpha/composite/horizon scores | direct |
| 买卖信号 | order audit `side` + status | buy/sell, quantity, price, status | map to BUY/SELL |
| 做 T 信号 | Do-T decision/EV/overlay artifacts | actions/pairs/entry/exit/qty/edge | map to T_BUY/T_SELL |
| 仓位 | position history、holdings_daily、target weights | shares or weights depending artifact | direct; derive only when inputs exist |
| 买卖数量 | order audit / realized trades / Do-T overlay | quantity/filled_quantity | direct |
| 风控 | risk events、RiskGate、KillSwitch、position state | event type/reason/violations | direct + categorize |
| 止盈止损 | position state / Do-T `state` | hard/soft/trailing/profit/stop states | direct when logged; no inference from price alone |
| 撮合 | VirtualBroker / FillSimulator | status、fill qty、avg price、message | direct |
| 交易成本 | AShareCostModel / strict realized trades | commission/stamp/transfer/impact or aggregate cost | direct/derive with provenance |
| 收益曲线 | nav.csv / pnl.csv | nav、daily_return | direct |
| 回撤 | NAV | not always stored as a column | derive from running max |

## 4. Runtime 产物 / Runtime taxonomy

### 4.1 Backtests

Strong signature：

```text
<dir>/backtest/metrics.json
<dir>/backtest/nav.csv
<dir>/backtest/pnl.csv
<dir>/backtest/trades.csv
<dir>/backtest/realized_trades.csv
<dir>/backtest/failed_orders.csv
<dir>/backtest/risk_events.json
<dir>/backtest/selected_stocks.csv
```

strict V8 trade fields：

```text
trade_date, client_order_id, status, filled_quantity, avg_price,
last_message, symbol, side, quantity, reference_price
```

realized trade fields：

```text
symbol, buy_date, sell_date, quantity, buy_price, sell_price,
gross_pnl, cost, net_pnl
```

同名 `trades.csv` 不代表一定是成交回报。例如：

- strict V8 order blotter：可映射 `Trade`。
- board-chase touch table：研究事件，不含 side/quantity，不映射 `Trade`。
- Do-T discovery daily table：研究汇总，不含逐腿成交，不映射 `Trade`。

Adapter 必须先做 schema capability detection，禁止按文件名直接假设成交语义。

### 4.2 Models

Strong signature：

```text
ft_transformer.pt
ft_transformer_config.json
ft_transformer_feature_schema.json
ft_transformer_metrics.json
run_config.json
predictions.parquet
```

`ft_transformer_metrics.json` 已包含 `training_history[{epoch, loss, val_loss, finite_steps, nonfinite_steps}]`。

统一 Model Adapter 还识别：

```text
runtime/models/**/registry/*.json
runtime/models/**/policy.zip
runtime/reports/v8/**/policy.zip
runtime/reports/**/do_t_models.joblib
runtime/{models,reports}/**/*.{pt,pth,joblib,pkl,pickle,zip}
```

Specialized mapping：

- Deep FT：training history、config/schema、predictions、backtest metrics、checkpoint metadata。
- Registered Alpha：registry metadata、quality flags、可用 prediction path。
- RL Policy：training summary、strict verdict/evaluation、`weights_test.parquet`。
- T+1 model bundle：`do_t_models.joblib` + EV backtest report。
- Generic binary：至少进入 catalog 并展示 metadata-only issue，不再完全不可见。

Checkpoint 只作为 artifact metadata 暴露；API 从不 deserialize 或返回 binary content。

Indexer 不得无条件把 `latest.json` 视为最新 production model；必须检查 artifact 是否在 runtime 内、metadata、样本数和 production-ready/quality flags。

### 4.3 Factors

```text
runtime/data/v7/silver/factors/
runtime/reports/v7/factor_synthesis*/
runtime/reports/v8/factor_*/
runtime/reports/intraday_dot_factor_combo*/
```

当前 synthesized leaderboard 可以是 empty/null schema；UI 必须显示“本次搜索无 surviving factor”，不能伪造结果。

### 4.4 Selection

`hybrid_stock_pool.parquet` 字段（历史产物，生产命令已删除）：

```text
prediction, model_rank,
core_policy_score, core_sentiment_score, fundamental_quality_score,
cicc_* scores, sector_resonance_score, dip_buy_flow_score,
old_dealer_risk_score, trend_strength_score,
do_t_suitability_score, llm_stock_score, llm_confidence,
hybrid_score, action_bucket, hybrid_rank,
research_weight_hint, no_orders_generated
```

### 4.5 Do-T

两类 artifact 不应混淆：

1. `do_t_overlay` round-trip artifacts：明确 `buy_time/sell_time/buy_price/sell_price/quantity/net_pnl`。
2. factor-combo research artifacts：`entry_px/exit_px/requested_qty/filled_qty/fill status/reason/pred_*`。

旧 `paper/replay_2026/dot_overlay_trades.csv` 只有 daily `gross_ret/net_ret/state`，没有真实 minute price/quantity。UI 在该数据源上不得显示伪造的成交价和数量。

## 5. 缺失字段 / Missing-field policy

### 5.1 可以直接读取

- OHLCV、amount、tradability flags。
- strict backtest side/status/filled quantity/avg price。
- realized buy/sell price and net PnL。
- Do-T overlay entry/exit/quantity/net PnL。
- model score、training history、feature list。
- factor IC/quantile/decay，前提是对应 artifact 存在。

### 5.2 可以推导，但必须记录 provenance

- `amount = price * filled_quantity`。
- fee/tax/slippage：仅在 artifact 有 component 或明确 config 时推导；否则只给 aggregate cost。
- position after：从按时间排序的 filled trades 累积，必须遵守 T+1 ledger semantics。
- cash after：需要 initial cash + complete fill/cost history；缺一项则不推导。
- drawdown：从 NAV running max 推导。
- cumulative PnL：从 realized trades 累加。
- action subtype ADD/REDUCE：需与交易前 position 比较。
- stock name：通过 code-name map 标准化 code 后 join。

### 5.3 不可凭空推导

- 缺少 reason 时，不从盈亏猜测 signal reason。
- 缺少 factor contribution 时，不用 model feature importance 冒充单笔交易贡献。
- 缺少 minute pair 时，不根据日 K 线猜 Do-T 点。
- 缺少 stop event 时，不把亏损卖出自动标成 STOP_LOSS。
- 缺少 cash ledger 时，不显示伪精确 cashAfter。
- 缺少 independent factor trade artifact 时，不声明存在单因子买卖点。

## 6. 防御性处理 / Defensive handling

- Parser 返回 `status: ready | partial | empty | error` 与 `issues[]`。
- 所有 optional 字段返回 `null`，前端统一显示“暂无数据”。
- 文件读取失败不导致整个 runtime index 失败。
- Index cache key 至少包含 path、mtime、size。
- 大文件 metadata scan 与 row data read 分离。
- API path 参数不得逃逸项目根目录。
- 输出 path 一律 repository-relative。
- Production/live flags 不由 UI 自动开启。
- Large Parquet 只做 projection / filter / limit，禁止全表加载；`risk_events.json` 流式或分页读取；wide target
  weights 在 API 侧转成长表。
- `silver/gold` artifact 优先读对应 manifest，并保留 `available_at`、`point_in_time_valid` 与 PIT / quality 状态。

## 7. 已知不确定 / Known uncertainties

- 不同 V7/V8/V8.9 backtest bundle 字段并不完全一致。
- 多数 strict backtest trade audit 不包含逐笔 signal reason、factor contribution、cashAfter。
- 历史 Do-T artifacts 有的只有 daily return，没有 minute fills。
- 单因子 IC/quantile artifacts 分散，且并非每个 factor 都有独立 trade simulation。
- SHAP artifact 未发现统一格式；只在文件实际存在时展示。
- 部分 runtime JSON 保存了旧绝对路径；API 必须转换为项目相对路径或标记 external/stale，不直接暴露。
- `latest.json` 可能指向 test artifact，不能作为唯一 freshness source。
