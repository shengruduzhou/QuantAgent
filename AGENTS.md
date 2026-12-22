# QuantAgent 协作规则 / Contributor & Agent Guide

## 项目目的 / Project Purpose

QuantAgent 是面向 A 股散户现实约束的 PIT quant research system（部分命令名带 V7/V8 后缀，只是兼容命名）。仓库不是 toy LLM trading demo，不提供 financial advice，不承诺收益。研究输出必须经过测试、回测、风控、paper trading 和 live-readiness reporting，才允许讨论任何 live execution path。

当前状态：**RESEARCH / NOT LIVE READY**。实际架构与每个概念的权威实现见 `docs/ARCHITECTURE.md`，研究结论见
`docs/RESEARCH.md`，优先级见 `docs/ROADMAP.md`。

**不存在已验证的生产模型**：`configs/production_blend.json`（v8.9 FT-Transformer sleeves）标注为
`historical_unvalidated`，训练于被证伪的 v7 银层面板与前视 ST 宇宙，且 PBO 0.886（likely_overfit）；
在认证 r29 数据上重训并通过 `docs/GOVERNANCE.md` 全部闸门之前不得用于决策。

## A 股安全约束 / A-share Safety Constraints

- No live trading by default：默认禁止实盘交易。
- `QMTGateway` 必须默认 `dry_run=True`，`live_trading_enabled=False`。
- Agents never emit orders：LLM / Agent 只能输出 evidence、views、constraints、confidence、risk flags、audit logs。
- Optimizer never emits orders：Portfolio Construction 只能输出 `target_weights`。
- Only `OrderManager` converts target weights into order intents。
- QMT submit 前必须通过 risk gate、kill switch、execution constraint simulation、reconciliation。
- Production mode must not use synthetic fallback；mock data 只允许在 tests 和 smoke examples。
- 不允许新增任何 guaranteed profitability 或收益保证表述。
- 联网从不隐式发生（network access is never implicit）：默认离线，必须由 `--allow-network` 或等价开关显式打开。
- 任何需要拟合的预处理（标准化、截尾、填补、中性化、降维）只能在训练段上拟合；报告超额收益必须写明 benchmark 名称。
- **评测窗口纪律（2026-07 起）**：`configs/quarantined_windows.json` 定义禁评窗（被烧 holdout 2025-09-01→2026-05-18；冻结新鲜窗 2026-05-19+，正式首读 ≥120 交易日）。可信评测唯一入口 = `scripts/baseline_protocol.py` variant C（守卫 fail-closed）；任何数字引用须带 trust class；信任分级与改进验收规则见 `docs/GOVERNANCE.md`。

## Code Style / 代码规范

- Python code、comments、docstrings、function names、class names、variable names、test names、config keys 使用 English。
- Markdown 必须 Chinese-English mixed，以中文说明为主，保留关键 English terms。
- 新增财务字段必须同时定义 `report_period`、`ann_date`、`available_at`，否则不能进入 PIT cache。
- Optional dependencies must degrade gracefully；real-data commands must report actionable install/setup errors。
- 优先做 wrappers、adapters、integration seams，不删除仍被引用的 SOTA components。
- 删除 unused code 或 obsolete `.md` 前，必须证明未被 imports（含 lazy import 与 `globals()` 注册）、CLI、JobRunner 白名单、crontab、CI、tests、README、AGENTS 或 docs 引用；只被 tests / docs 引用的生产代码不算在用。
- **文档只有一套**：README、AGENTS、CLAUDE 与 `docs/{ARCHITECTURE,DATA,GOVERNANCE,OPERATIONS,RESEARCH,ROADMAP,UI}.md`、
  `docs/audits/HISTORY.md`、`docs/research/ledgers/`、`docs/research/preregistrations/`、`docs/governance/evidence/`、`docs/quant_foundations_external_sources.md`。新结论写进对应文档，
  不再新建每轮审计目录或根目录报告；审计原始材料放 `runtime/archives/audits/<round>/`。
- 所有 silver / gold artifact 必须伴随一份 `<lake_root>/manifests/<dataset>.json`（`quantagent.data.manifest.DataManifest`）。
- 大数据/模型/报告默认写入仓库下 `runtime/`，通过 `QUANTAGENT_HOME` / `QUANTAGENT_DATA_ROOT` 环境变量覆盖；测试把它指向临时目录，测试在仓库目录树内写任何文件都会失败（`tests/repo_write_guard.py`）。`quantagent.config.paths.quant_paths` 是单一来源。

## Real-Data Commands / 真实数据命令

`quantagent --help` 列出全部命令。最终收益数字只出自 `scripts/baseline_protocol.py`，下面的命令只产出候选。

```bash
quantagent storage-info-v7 --ensure
quantagent setup-qlib-v7 --region cn                # 只打印官方下载命令；加 --run 才下载
quantagent check-qlib-v7 --provider-uri <qlib> --symbols 600519.SH --raw-amount-field <field> --volume-scale-to-shares <n>
quantagent build-market-panel-v7 --provider-uri <qlib> --symbols ... --start-date ... --end-date ... --raw-amount-field <field> --volume-scale-to-shares <n>
quantagent build-akshare-v7 --symbols 600519.SH,000858.SZ --start-date 2020-01-01 --end-date 2026-05-15 --allow-network
quantagent build-valuation-v7 --as-of-dates 2026-05-15 --symbols 600519.SH --allow-network   # infrastructure probe only; research universes must be governed PIT inputs
quantagent build-labels-v7 --market-panel ... --label-convention delay1 --market-calendar ...
quantagent build-training-dataset-v7 --market-panel ... --labels ... --fundamentals-root ...
quantagent train-alpha-v7 --dataset ... --model lightgbm            # fail-loud if missing; ridge fallback only with --allow-model-downgrade
quantagent train-deep-alpha-v7 --dataset ... --horizons 1,5,20,60,120,126
quantagent predict-alpha-v7 --model-dir ... --feature-dataset ...
quantagent build-target-weights-v7 --predictions ... --market-panel ... --sector-map ...
quantagent run-full-real-training-v7 --market-panel ... --labels ... --sector-map ...   # dataset → train → predict → target_weights → backtest
quantagent run-strict-a-share-backtest-v8 --target-weights-path ... --market-panel-path ...
quantagent evaluate-alpha-v7 --metrics ... --paper-report ...
quantagent v7-live-readiness-report --metrics ... --paper-report ...
```

Qlib bundle 没有统一的成交额字段与成交量比例：`--raw-amount-field`（未复权成交额，CNY）与
`--volume-scale-to-shares` 必须来自对该 bundle 的核验，不得猜测。换算为
`raw OHLC = Qlib OHLC / factor`、`volume(股) = Qlib volume × factor × volume_scale_to_shares`；
参数通过校验不代表数据达到 production-ready。

## Acceptance Gates / 验收门槛

Model 不能标记 production-ready，除非：

- zero PIT violations。
- 每个 horizon 有足够 training rows、symbol coverage、date coverage。
- out-of-sample RankIC stability 为正。
- turnover-adjusted net return after cost 通过阈值。
- max drawdown 低于配置阈值。
- no single factor dominates unrealistically。
- 至少一个 adverse market regime 验证通过（`evaluate_adverse_regime` 真实计算 bottom-quartile-day rank-IC；旧的 `adverse_regime_passed=True` 硬编码已删除）。
- paper trading report exists before live readiness can pass。
- 结果不是只在 mock data 上成立。

## Data 防错铁律 / Data Anti-Footgun

- `AkShareSectorProvider` 必须用 per-board membership endpoint 或 local mapping；**绝不** 把所有 industry 当成 cross-join 应用到每个 symbol。
- 财务报表合并必须走 `pit_wide_merge_statements`：按 statement type 加列前缀（income_revenue / balance_total_assets / cashflow_operating_cash_flow / indicator_*），按 PIT 四键 outer-merge，重复 `(symbol, report_period, available_at)` 必须 raise。
- 真实数据 manifest（`DataManifest`）必须包含 provider、source paths、generated_at、row_count、date_range、symbols、schema report、PIT violations、duplicate rate、warnings 和 content hash。

## A股数据底座 / A-share Data Foundation

- 全宇宙（U0）行情、身份与 PIT 元数据的唯一入口是 `quantagent.data.ashare`；
  新增数据源必须实现 adapter + capability probe，而不是在脚本里直接发请求。
- 每一行落盘数据必须带 provenance（`source` / `source_endpoint` /
  `retrieved_at` / `available_at` / `quality_status`）；同一 symbol 的历史
  **不允许**跨供应商拼接，换源必须写 `SourceBoundary`。
- 单位与复权口径写进 contract 并**实测验证**：`volume` = 股（vendor 的"手"在
  adapter 边界 ×100），`amount` = CNY，面板 = raw 未复权。复权口径用
  `scripts/u0_adjustment_forensics.py` 以除权日因子回放取证。
- 存续期内没有 bar 的交易日不写 NaN 行，进 `session_gaps.parquet` 并分类为
  `SUSPENDED`（命中供应商停牌区间）或 `MISSING_UNEXPLAINED`。
- U0 关卡一律由产物推导（`quantagent.data.ashare.readiness`）；**禁止**把关卡
  写成常量 `True`，NOT_RUN 不得当作 PASS，缺证据即 NOT_READY_INTEGRATION。
- 缺失来源记 `BLOCKED_BY_DATA` 并列出**已实测过的候选来源**；部分覆盖（如仅
  SZSE 有简称变更登记）算 BLOCKED，不算通过。
- 详见 `docs/DATA.md`。

## Testing Commands / 测试命令

```bash
AI_quant_venv/bin/python3 -m pytest tests/ -q          # 全量
AI_quant_venv/bin/python3 -m compileall -q src services scripts
(cd apps/quant-ui && npx tsc --noEmit && npx vitest run)
git diff --check
```

## Provider 责任 / Provider Responsibilities

- Qlib：行情、technical factors、label generation、training slices、backtest base。
- TuShare / AkShare：财务报表、财务指标、估值字段、公告披露日期。
- TradingView public pages：sentiment / attention context，不作为基本面或行情真值。
- Policy、announcement、news 原文必须保留 `source / published_at / available_at / raw_hash / confidence`，以 `EvidenceRecord` 进入 `EvidenceStore`。

## Web 工作站 / Workstation

`docs/UI.md` 是工作站（外壳、设计 token、图表交互、空状态、缺失字段）规则的唯一正文，对 `apps/quant-ui/**`
与 `services/quant_api/**` 的改动**有约束力**，改动前必读。最重要的三条：只维护 VNext 外壳；不用 mock 或
推测值填补缺失；做 T 一律标注 T+1，不得写成 T+0。

## 因子融合工场 / Alpha Foundry（ATLAS L2）

- 融合搜索唯一入口 = `quantagent.fusion` + governed command `search-factor-fusion`。
- **`n_trials` 由枚举的搜索空间决定，任何 API/CLI/UI 都不得提供该参数**；
  它直接进入 Deflated Sharpe 的收缩项，可声明的试验次数等于可伪造的显著性。
- 拟合方案（`ic_weighted` / `ic_ir_weighted` / `inverse_volatility` / `genetic`）
  只能读训练段；对照方案（`equal` / `random_simplex` / `single_factor`）不读训练段，
  但**必须计入试验次数**，事后删除对照来美化 DSR 属于造假。
- 产出的是 **Pareto 前沿**而非单一最优；偏好权重只对前沿内候选排序，
  不改变候选生成、也不改变谁进入前沿。
- 回撤按调仓频率净值序列计算（每 horizon 日一期），UI 必须说明这是日频回撤的下界。
- 基准缺省为 `universe_equal_weight` 时必须标注它包含不可交易标的，会高估超额。

## 决策议事会 / Decision Council（ATLAS L5）

唯一协议为 **Council v2（11 岗、四阶段）**，由 `services.quant_api.services.council` 单一 registry 固定；
Strategy preflight 必须复用同一 registry，不得维护第二套角色 ID。角色、阈值、override 冻结字段以及 v2 取代
v1 的理由见 [docs/GOVERNANCE.md](docs/GOVERNANCE.md) §5。证据缺失记 `unknown`，永远不记 `pass`。

## 任务控制 / Job control

- 状态机：`queued → starting → running ⇄ paused →
  succeeded|failed|cancelled|rejected`。`starting` 表示进程尚未注册，此时
  pause/cancel 无信号可发；status 只有在 `Popen` 成功并登记进程后才变为 `running`。
- **`rejected` 是终态但不是失败**：运行走完了，是预先声明的研究闸门否决了候选
  （退出码 `3`，见 `quantagent.research.verdict`）。UI 必须把它呈现为**结论**，
  与 `failed`（工程故障）分开；产物完整保留，`research_verdict.json` 记录闸门、
  实测值与补救方向。闸门不得事后放宽来"通过"。
- 每个任务由 `scripts/job_supervisor.py` 包一层：它把 worker PID 和**真实退出码**
  写到 `<job>.status.json`。job 进程 `start_new_session=True` 且 stdout **直接写
  日志文件**（不走管道）——用管道时 API 一重启，训练就会阻塞在写满的 64KB 缓冲区上
  永远"运行中"。API 重启后按序恢复：状态文件里有退出码就据此结束；进程（supervisor
  或 worker 任一）还活着就重新接管并继续跟踪；两者都没有则记
  `exitStatusObserved=false` 并**如实说明退出状态未知**，不得直接断言 failed。
- `pause` 用 SIGSTOP、`resume` 用 SIGCONT，作用于**整棵进程树**：这是**调度**控制，
  不释放 RAM/GPU，UI 必须如实说明暂停的进程仍占用显存。
- 失败必须命名：`services/quant_api/services/job_diagnostics.py` 从任务自己的日志
  归类原因并给出补救动作；无法归类时记 `unclassified` 并附日志尾部，**不得猜测**。
- `retry` 只对 `failed` / `cancelled` 开放，且以**原参数**重放到原 output_dir；
  `succeeded` / `rejected` 重试会覆盖已有证据，应改为从策略发起新的运行。
- 每次 attempt 在 `Popen` 前持久化声明产物的 metadata fingerprint；退出码为 0
  仍要求每个 required output 相对该基线产生非空 regular-file 新证据。旧产物未变
  记 `output_evidence_stale`，旧版记录缺基线记 `output_freshness_unknown`，均 fail closed。
- 任务默认是 research 或 dry-run；浏览器只经 API 取数，从不直接读取 runtime 文件。
- JobRecord 持久化 `parameters`，否则任何已完成的任务都无法复现、重试或解释。

## Strategy Workbench / 策略实验室

- 策略 Web 启动统一走 `quantagent.strategy.v1` manifest 与
  `run-full-real-training-v7` allowlist；禁止另建浏览器内训练/回测实现。
- 策略链固定为真实输入校验 → manifest → Human Gate → dataset/factor/train →
  target_weights → A股回测 → risk/paper evidence。
- 用户输入的收益/回撤目标只是研究偏好，UI 不得把它渲染成真实或承诺收益。
- Web API credential 只允许进程内存或服务器环境变量，禁止 URL/argv/log/Runtime/
  localStorage；只向命令声明的 provider 注入。
- 不提供 arbitrary Bash；新执行能力必须登记 allowlisted command（`services/quant_api/services/jobs.py`）、路径边界、
  控制开关、credential provider 和测试。
- **策略是有版本历史的实体，不是一堆文件**：同一 `id` 的多次保存是版本，
  `GET /api/strategies` 每个策略只返回一行（附 `versionCount` / `runCount`）。
  删除走归档（`runtime/archives/strategies/`），运行产物只有显式请求才一并删除。
- 每次启动登记一条 run（`runtime/strategies/<id>/runs.jsonl`），把策略版本、job、
  output_dir 串起来；缺了这条链，完成的运行就只是一个匿名目录。
- 结论由 `services/quant_api/services/run_results.py` 从运行**自己的产物**推导：
  验收闸门、PBO/DSR/SPA、训练证据、成本后净值都带 `sourcePath`。**产物缺失即
  缺失**，不得渲染成 0 或 pass；短窗口年化必须带评估天数警告。
- 发起前必须做**可算的**前置校验，避免训练跑完才失败：
  基准标的是否真在所选面板内；`nSplits × 20` 是否 ≥
  `selectionMinOosDays + selectionMinHoldoutDays`。二者曾是出厂默认值，
  每次运行都在 ~62% 处中止。
- 运行对比上限 4 项，逐指标标注更优方向；跨研究范围/宇宙/评估窗口的运行不可直接比较，
  UI 必须写明这一点。
