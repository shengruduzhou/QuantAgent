# 路线图 / Roadmap（Cycle 33，2026-12-24）

只列未完成的事和仍然有效的限制。做完的工作见 [HISTORY](audits/HISTORY.md)，数字出处见 [RESEARCH](RESEARCH.md)、
[DATA](DATA.md) 与实验台账。条目编号被代码和文档引用，完成后保留。
原则：**先让结论可信，再追求结论更好；不为增加功能而扩张系统。**

## 目标 / Goal（项目所有者，2026-12-24）

- **年化净超额 ≥ 10 个百分点，愿景 30 以上；回撤低；成本真实。** 净超额 = 规范评估器 variant C 的净收益减同一评估器的 R0，
  并同时报告相对可投资指数的超额与绝对回撤。目标不改变任何闸门，也不是对收益的承诺。
- **做法**：基本面、价量、资金流、市场状态、情绪、政策多来源融合；用 LLM 提出的假设、符号回归和进化搜索寻找新的、讲得通的、
  不重复的因子；消融、逐年走式、独立样本外、多方统计审计（ALPHA_C33，P1-10）。
- **界线**：反复改进只用 2025-08-29 及以前的数据；盲测数据只做一次最终评估（GOVERNANCE R10）。检验力不足的失败不关闭方向（R9）。

## 现在能可靠做到的 / What works today

- 认证 r29 全宇宙数据（原始价、分红送转、三态涨跌停/停牌、退市、隔离窗干净）+ 规范评估器
  （variant C：T+1、法定印花税日程、整手、参与率、滑点、红利税、PSR/DSR/自助法 CI）。
- 带日期的退市、停复牌、ST（沪/北 2026-07-27 起）、申万一级行业、股本历史，均记录可用时点与出处。
- 统计工具中 DSR / PSR / SPA 校准良好；登记过的训练、排名与选择入口都先排除隔离窗（剩余限制见 P0-5）。
- 纸面账户：事件溯源、规范账本、风控接线（日亏停买、回撤只减仓锁可审计解除）、分红送转入账。
- 安全边界：`LIVE_DISABLED` 终态，订单只经 `OrderManager`。

## 不能做到的 / What it cannot do

- 没有已验证的成本后可交易 edge（透明量价组合 −11.73%/年 vs 等权 +6.89%；E1 ridge top-50 净超额 +2.26 pp，**无法判定**）。
- FRESH 窗还不能用作最终 holdout：面板完整性仍为 INCOMPLETE（P0-4）。2026-08-10 起连续 97 个运行日没有盲测下单记录（至 11-24 上游无数据，
  11-25 起 S1 失败连带三个候选）；2026-12-25 起 S1–S3 的行情、打分、下单重新全部成功，行情到 12-24。
- “生产 FT-Transformer”只是历史产物（前视宇宙 + 被证伪面板 + likely_overfit）。

## P0 — 数据与裁决的可信度 / Unblock

1. **FRESH 盲测管道。** ST 证据（ENG_ST31）、日历（至 2027-12-31）、逐候选隔离与退市整理期规则已就位；打分缺失的输入
   已补全，整窗于 2026-12-25 经项目所有者同意重打分，旧分数作第二结果（D-F7）。规则与偏离见 EXPERIMENT_LEDGER 的 D-F1 至 D-F8。未完成：
   - 06:00 链对 `www.szse.cn` 单点依赖：深市 ST 登记刷新不成功，当天就没有新行情（2026-12-23 发生）。数据源不应答时每半小时重试，
     2.5 小时内须完成；没有第二个带日期的深市来源。限时后备 ENG_ST33 **2026-12-24 由项目所有者决定启用**，最多 10 个交易日（EXPERIMENT_LEDGER D-F6）：
     两项审计都已批准。上限到 2027-01-05；启用以来登记都读得到，后备没有用过（至 12-25）。
   - 整理期证据的新鲜度只看登记表最新公告（任何类型）是否旧于 45 天，短于此的抓取中断看不见；应改为检查抓取标记的
     `retrieved_at` 与 `complete`（`scripts/u0_st_announcements.py` 写入但没有读者）。
   - 每日深市监控若撤下沪/北行，需重新预注册。
   - 逐只取数约 7 小时。收盘快照（ENG_EOD4，见 DATA.md）若连续 20 个交易日全量通过，可改用它补当日行情，须另行评审；
     目前 0 日：12-22 至 12-25 四天的收盘已存，尚未对账。采集没有定时任务（须所有者批准 crontab），错过的收盘无法补采。对账所需的 K 线约 12 小时取完一次，周末取一次即可覆盖一周。
   - 北交所没有带日期的退市来源：920305.BJ 因此使 U0 续接停在 INCOMPLETE；已进入收盘证据表的北交所证券日后退市，会使其后每日都不算全量。
2. **让旧生产 blend 退出决策路径。** `configs/production_blend.json` 已标 `historical_unvalidated`，fresh_blind 仍用它打分。
   候选模型只在 r29 认证数据上重训。
3. **v7 silver 面板 2026-05-19 前的 `is_st` 是当期快照广播（前视）。** 14.33M 行出处标签
   `tickflow:exchanges.get_instruments`：3,654 只中 0 只曾改变 `is_st`，231 只自 1999 起每行都是 ST；深市 2024 年 36,669 / 527,062 行与
   带日期证据不符。数据集构建器自 2026-11-25 起拒绝该标签（97fd3fb）。剩余：深市 2016+ 按证据重标，隔离用过它的研究结论。
4. **FRESH 面板的缺口（首次读取前必须解决或预先披露）。** 2026-12-23 补入 631 根（D-F1）之后（`health.json`）剩：5 只 / 240 个无解释内部空洞
   （沪市，05-19→07-24）和 600636.SH 的退市整理期 19 天，bar 可得但没有带日期 ST 证据；4 只供应商无数据。
   **两样都已有经过验收的来源（ENG_DATA34、ENG_ST35，DATA.md“第二来源对照”）**：缺的 255 根日线，以及下一条 70,224 行的带日期 ST。在副本上试写入，完整性由 INCOMPLETE 变为 COMPLETE。
   写入盲测面板之前还缺：S4 与整窗重打分的试算、台账登记（旧面板的结果作第二结果），然后由项目所有者决定（来源只许个人研究使用）。
   **沪市 2026-05-19→07-24 的 70,224 行 ST 来自当期快照**：可选池剔除、模拟器的 ST 买入拦截与 ±5%/±10% 涨跌停判定都用它；
   出处标签只拦 v7 训练构建器，**不保护 FRESH**。可能剔除日后才变 ST 的名字，使收益偏高。
   **修复已备好，等项目所有者决定（D-F10，2026-12-26）**：第二来源补 255 根日线与这 70,224 行的带日期 ST（误标 254 行 / 13 只）。副本上试算后面板为 COMPLETE；
   尚未应用，命令与撤回见 OPERATIONS。面板完整本身不打开首读。
   **首读条件**：登记的最早日期 2026-11-11 已过，但不足以首读。`scripts/fresh_blind_status.py --i-am-the-preregistered-first-read`
   列出文件能证明的未满足条件；2026-12-23 为三条：面板不完整、S1–S3 最近一次运行没有下单记录、S4 的回放证书（2026-07-23）早于最近一次运行；
   S4 按冻结方案在首读时批量回放：最近一次运行之后须重跑 `scripts/s4_batch_replay.py`（约 4 分钟），再以 `--first-read` 生成持仓。整理期规则已加上（D-F3）。
   S4 的质量分量已续到 2026-12-24（D-F9，ENG_S4Q35）；首读之前须再续写并查一次更正，否则证书为 NOT_READY。
   **还缺分红送转**：分红与复权因子须续到最后交易日、接入评估，并单独登记为一条偏离；没有做到，不得首读。盲测面板没有这些列，除权除息日会被记成亏损。续到 2026-12-25 的两张表已取得并核对（`u0/pit_2026-12-26/`，见 DATA.md），还没有程序读它们。
   首读的评估脚本（S0–S4，8/15/25 bps，主要结果与第二结果）还没有写；十三道闸门的算法已登记（EXPERIMENT_LEDGER）。
   **待项目所有者决定**：以今天的数据，这次盲测实际上不可能通过（真实超额 30 个百分点也只有 0.03% 的机会）；须在读取任何业绩之前，在“定下一个更晚的日期”与“重新登记一个写明检验力的检验”之间选择。统计审计与主管都不建议现在打开。
   **建议的做法（统计审计员的草案，2026-12-26，尚未登记；全文 `runtime/archives/audits/cycle33/forward_test/draft.md`）**：十三道闸门先不打开，另行登记一个只回答“扣除成本后是否跑赢等权组合 S0”的前向检验；
   通过也不动用资金、不放宽任何闸门。信号日从 2026-07-13（冻结之后）起算，第 240、480、732 个交易日（2027-07、约 2028-07、约 2029-07）各看一次。真实超额每年 10 / 20 / 30 个百分点时，
   到最后一次通过的机会约为 14%–28% / 43%–66% / 72%–91%，到第二次约为 4%–10% / 17%–33% / 38%–61%，所以有用的结论最早在 2028 年。代价：其间每日流程和这些模型都不能改。
   **该检查没有“已披露的缺口”这条路**：完整性只认 COMPLETE，而 P0-4 预计仍剩 6 只 / 259 个缺口与 70,217 行快照 ST。补不到证据时，
   须由所有者在看到任何业绩之前登记例外，否则永远不能首读。**它也不核对**清单中的数据集、特征表与配置哈希，
   以及 19e05f4 之后的候选定义变化；整理期规则（D-F3）就是一处，首读登记必须写明。（模型文件与存下的分数由打分程序每次核对，D-F7。）
5. **选择路径没有排除隔离窗（2026-12-23 统计审计，HIGH）：已修，统计与代码两方审计通过（2026-12-24）。** 已登记的训练、排名和选择入口
   先剔除标签触及隔离窗的行，再分折、筛因子、拟合；有值却无法证明结束日的标签使运行停止（结束日文件见 `docs/DATA.md`）；产物记录 `excluded_windows`；干净数据撑不起所要的折数时以“已阻止”（退出码 4）停止，不再静默少折。
   共用实现在 `backtest/quarantine.py`（`exclude_blinded_rows`、`clip_to_clean_dates`、`last_clean_date`），没有放行开关。
   策略页启动前的检查按同一规则算出运行会保留的日子，默认 7 折。
   - 已覆盖：`run-full-real-training-v7`、`train-alpha-v7`、`train-deep-alpha-v7`、`train-v8-deep`、`synthesize-factors-v7 --legacy-ga`、
     两个 `run_factor_research_cycle*`、`evaluate_factor_library_v7.py`、三个日内/资金流脚本；审计未列出的 RL 奖励消融和 FT 折续跑也已修。
   - 守护测试：`tests/test_blinded_data_never_trains.py`（改写隔离窗价格与标签，结果逐位不变）、
     `tests/test_every_training_entry_point_excludes_blinded_data.py`（新入口不登记就失败）。
   - **干净只表示不在隔离窗内，不表示未见过**：2024-07→2025-08 是 SEARCH 段，已被多轮研究用于选择，其结果是 `searched_validation`，
     不是 `clean_oos`；试验数须按族累计。
   - **旧产物仍不得用于选择**（都读到了隔离窗）：`runtime/` 下的 `reports/{v89_closed_loop,intraday_dot_*,dot_selective*,board_chase,llm_validation,monthly}`、
     `stage6_*`（末折最晚到 2026-05-07，`stage6_policy_search_v89ens`）、`stage7_longshort_spread`、`stage7_riskcontrolled_beta`、
     `stage8_sector_rotation`、`stage13`、`models/{v88_rl_overlay,v88_rl_pit*}`、`state/factor_loop_memory_v89.jsonl`。
     没有当前 `excluded_windows` 记录的指标文件、因子定义和因子记忆，程序拒绝重判或沿用；旧记忆里的表达式只算“已试过”。
   - 没有结束日的标签只在行情按交易日数可能触及隔离窗时才被拒绝（20 日标签约为 2025-07-10 以后）；更早的标签若所属股票停牌数月，
     仍可能读到窗内价格，只有结束日能看出来。
   - 仍不检查：预先算好的宽因子表（`--cached-factors-path`）里由旧搜索合成的列、`predict-alpha-v7` 使用的旧模型。
     `run_walk_forward_deep_training`（没有命令调用）用它要报告的那一折做早停，启用前须另切验证段。
   - 待用户决定是否删除：`intraday_dot_ev_fundflow_monitor.py` 与 `eval_fundflow_daily_factor.py` 的数据源只有最近的日期，
     全在 FRESH 窗，现在每次都拒绝运行；`intraday_dot_ev_backtest.py` 的默认持仓从 2026-01-05 开始，默认日期同样拒绝。
6. **认证面板 r33（ENG_PANEL33，2026-12-26）：已构建、逐条对照并验收，E 已运行（数字暂不公开，见 `docs/DATA.md`）。** 改正深市 ST 结束日、沪市 ST、涨跌停例外、退市整理期、
   均价与成交量的价格尺度（内容与仍未知之处见 `docs/DATA.md`）。两方审计已通过 `a5276651`。尚余：合并后立即重跑盲测打分程序的 `--validate`，再以单独的提交逐个切换读者；默认仍是 r29。
   用于盲测窗的沪市 ST 证据须另经项目所有者同意。

## P1 — 研究有效性 / Research validity

1. **E1 类组合的成本后检验：已完成，FAIL（2026-11-27；独立审计 2026-12-22）。** 净超额 +2.26 pp，95% CI [−6.9, +10.6]；检验力只够发现
   约 12–15 pp 以上的超额 ⇒ **无法判定**，不是“没有 edge”。按预注册停止日频量价 long-only 方向，转向低换手的基本面数据；
   瓶颈是换手成本（16.4 pp/年）；更慢的组合构造须另行预注册。基本面检验（FUND_C33，项目所有者 2026-12-24 定为只做一次、至少 3 pp）的程序在 `cycle33/fund-runner` 分支，
   数据构建在 `cycle33/fund-reader` 分支，未合入，尚未计算任何收益。
2. **统一标签口径为 delay-1。** `build-labels-v7` 的 delay-0 使短周期 IC 虚增最多 53%；口径戳与拒绝混用已完成（DATA.md §1）。
   剩余：用 delay-1 重建尚在使用的 v7 delay-0 产物。
3. **收敛重复实现并做一次预注册重基线。** 交易成本 5 份（佣金 3.0 vs 2.5 bps；冲击系数相差 100×）、
   绩效指标 8 份、rank-IC 约 10 份（最小截面数不一致）、做T 路径的 3 份涨跌停拷贝。
   以 `execution/cost_model`、`quant_math/performance`、`factors/evaluation`、`market_rules/ashare`
   为唯一实现。冲击定律改为波动率缩放会改变规范数字，需预注册并经用户批准。
   **Cycle 32 状态（不改数字的部分已完成）**：rank-IC 13 处委托 `cross_sectional_rank_ic`、绩效 6 处委托
   `sharpe_ratio`/`max_drawdown`（冻结拷贝等价测试 ≤1e-12）。**仍需预注册重基线才能统一的差异**（数值例）：
   - `paper_report` Sharpe 用 ddof=0：n=20 时比 ddof=1 高 2.6%；回撤不含初始资金点：初始 100 万、NAV 90/95/96 万
     → 报 0% 而真实 −10%（`strict_v8` 报 10%）。
   - `backtest/engine.py` 年化指数 252/len(nav)（应为收益数）：11 点 NAV 1.00→1.10 报 +788% 而非 +1004%。
   - `v7_experiment`/`model_comparison` 年化 `(1+日均)^252`：同一 252 日序列 −22.0% vs 几何 −25.2%。
   - `beta_decomposition` 用 244 日、其余 252：Sharpe 差 1.6%。`v7_experiment` Sharpe 分母 `std+1e-12`、退化时 0.0。
   - `v7_experiment._rank_ic` 先排名后丢 NaN 标签（例：0.832 vs 0.800）且退化日记 0.0 计入均值（例：0.5 vs 1.0）。
   - `fusion.factor_ic_series` 常数因子截面：n=7 时得 5.6e-17（计入均值），n=8 时得 NaN。
   - `information_coefficient` 的 HAC t 按输入行顺序而非日期排序计算自协方差（非重叠 t 已按日期排序）。
   - 成本：`backtest/engine.py`/`CostModelConfig` 印花税固定 5 bps（2023-08-28 前少收 5 bps）；佣金 2.5/3.0 bps 并存；
     冲击三处默认一致（10·√p bps），未见 100× 差异。`search-factor-fusion` 默认对单边换手（Σ|Δw|/2）收 8 bps，
     而一次往返的显式费用（11–16 bps）加每边 5–8 bps 滑点约 21–32 bps，净收益因此偏高；模型比较默认 12 bps。做T 3 份涨跌停拷贝与 `market_rules` 不等价（无日期、920xxx）。
4. **持久化多重检验台账。** 规则与基线见 RESEARCH §3。未完成：非 RD 的 `synthesize_factors`（`--legacy-ga`）尚未入账；
   Stage-4 `ExperimentLedger`（无 CLI 调用方）与 `TrialLedger` 待统一；台账被截断或删除后仍能校验通过（计数可下降），需要外部高水位标记；
   RD-Agent `begin_run(planned_trials=0)` 并发时不预留，存在竞态。
5. **退役 v7 银层面板。** 约 89 处引用改为经 `quant_paths` 的单一常量指向 U0/r29，随后归档。
6. **重叠标签 IC 的 t 值**已改用非重叠 cohort，筛选用 |t| ≥ 3。零假设校准（AR(1) φ=0.98 因子、600 面板 × 750 日 × 50 名）：|t|>1.96 的拒绝率
   h=5 HAC 7.7% vs 非重叠 3.2%，h=20 HAC 11.8% vs 3.3%；非重叠 |t| ≥ 3 为 0.17%。标签期限无法推断时非重叠 t 为 NaN，
   `lifecycle` 的 validated 不可达（有意 fail-closed）。未决（会改变门的数字，需预注册 + 重基线）：
   RD-Agent 门 `factor_synthesis._nonoverlapping_ic_tstat` 先删未定义日再分 cohort（后续日串入相邻 cohort），且无合格 cohort 时以 0.0
   代替 NaN；`information_coefficient` 在整日无行时同样串组，有交易所日历时应先 reindex。
   注意：因子或收益本身有持续性时，非重叠 t 仍会过大，不得当作 N(0,1) 喂给 p 值或 DSR。
7. **纸面 ↔ 回测摩擦一致。** 纸面目前按收盘价零滑点成交；需要统一成本/冲击模型，并让纸面风控
   对可成交限价的名义金额留容差（直接改限价会让恰好 10% 权重的订单被单票上限拒绝）。
   **网页下单：** API 里的 `PaperOrderService` 没有接行情来源，任何委托都会因 `market_data_unavailable` 被拒，所以还没有下单页面。
   做法：委托针对下一个交易日，等那天的行情写入面板后再按统一的成本模型成交；上线前需两位审计复核。
   未配置 `QUANTAGENT_PAPER_SECTOR_MAP` 时纸面账户拒绝一切买入；默认应读已发布的带日期申万一级行业（见 DATA.md）。
8. **E2（非线性设定消融）：随 P1-1 的 FAIL 搁置**（同一日频量价方向）。原计划在 P1-1 之后、按修订后的预注册（加入 rank 目标线性对照、选择折延长到 2019）。
9. **把未测量当作正常值的默认值，单独预注册一轮再改**（会改变数字；按影响排序，2026-12-23 审计）：
   - `data/v7_dataset_builder.py`：未知 ST 填 False，按 10% 涨跌幅处理，+5% 涨停日读作可买（已复现，**唯一影响训练数据的一处**）。
   - 只在默认关闭或无人运行的路径：缺 ST 当非 ST（`training/v7_experiment.py` 的 ST 过滤、`universe/filters.py`）；
     `fundamental/market_valuation.py` 的 PEG 用增长率绝对值；`forensic_accounting.fraud_risk_composite` 跨日期排名，含前视。
   - 只在已停用的实盘路径或对账回放：缺停牌/退市字段当可交易（`risk/risk_gate.py`、`quant_math/ashare.py::is_tradable`、
     `streaming/matching.py::_try_fill`）；`backtest/engine.py` 无委托时 `fill_ratio` 记 1.0。
   - 只在做T 路径（`scripts/intraday_dot_ev_backtest.py`，不能从网页启动）：三份涨跌停拷贝；另有两个资金流脚本把沪市 B 股代码发往深市。

10. **多来源新因子的发现与融合（ALPHA_C33，项目所有者 2026-12-24 的目标）。** 顺序：
    (a) 预注册草案的统计审计与登记；(b) 资金流与事件数据：融资融券、大宗交易、龙虎榜、机构席位、大股东增减持
    （`scripts/u0_flow_tables.py`，2012 → 2025-08-29），逐表逐年核对已退市股票是否齐全、单位、恒等式与交易所原始数据；
    (c) GPU 因子引擎与现有 DSL 逐值比对；(d) 进化搜索、LLM 假设卡、符号蒸馏与整套搜索的零分布；(e) 低换手、低跟踪误差的构造；
    (f) 逐年走式与消融，最多 5 轮；(g) 最多两个候选：先在 2013–2018 做一次性的反向样本外检验，再另行预注册前向的最终评估（约三年才有八成把握）。财务数据在 FUND_C33 跑完之后才加入。
    新引擎可用后，退役 `factors/factor_synthesis.py` 的遗传搜索与 RD-Agent 循环。

## P2 — 工程 / Engineering

1. 无入口可达的命令、脚本与模块已在 Cycle 33 删除（方法与取回方式见 HISTORY）。**仍待决定**：`train-deep-alpha-v7`（runtime 无任何 deep 产物，但 predictor 引用它）。
2. v7/v8 后缀的 CLI 模块改为领域名并保留别名（JobRunner 命令 ID 不变）。
3. 因子计算改为直接输出宽表 float32（长表 object 列占用约 33×内存）。
4. 单一证券主表加载器（现有 4 份，8 个 U0 脚本读的是没有退市日期的那份）；北交所单位错误簇隔离；
   行业图改为 PIT（带日期申万一级行业已发布，见 DATA.md；现有消费方尚未切换）。
5. UI：回测 → 纸面的跳转（纸面账本没有记录订单来自哪次回测，要先由下单方写入）。
6. cron：删除从未运行的做T 资金流行与空转的回填行（用户 crontab）；决定 stage10 去留：它每天复用 2026-06-30 的概念板块文件，
   仍记为正常。保留的话，过期的缓存必须记为失败。
7. `runtime/` 约 40 GB 可再生/过期数据的清理清单（需用户批准，见归档目录）：`runtime/data/v7/gold/training_dataset/` 里的 5 个旧训练集，
   共 41 GB（工作台按 1024 进位，写作 38 GB）：`training_dataset_alpha181_exec_v89_plus7clean_fund.parquet`、`…_exec_v89_plus8.parquet`、
   `…_exec_v88_rankfix.parquet`、`…_exec_v89.parquet`、`…_full_nosynth.parquet`。它们来自已被证伪的 v7 面板；最后一个仍是
   `scripts/factor_full_judgment.py`、`scripts/evaluate_discovered_factors.py` 和 `cli/v8_deep.py` 的默认输入，删除时一并改掉。
   `…_exec_v89_plus7clean.parquet` **不在其中**：盲测打分的检验要用它（OPERATIONS §1）。
8. 清理 76 个非祖先远程分支（需用户执行）。

## 冻结或放弃 / Freeze or abandon

| 组件 | 证据 | 决定 |
|---|---|---|
| RL（PPO） | 预注册 44 次运行全部为负 | 冻结：保留 harness，默认不启用 |
| LLM / 多 agent 交易推理 | 无任何可测增益 | 只保留证据摄取与因子表达式提案；不进入决策 |
| RD-Agent LLM 因子循环 | 接受门曾接受 48% 噪声 | 门已收紧；在有独立确认窗之前其产物不得进训练 |
| 做T、打板 | 无可实现 edge / 逆向选择 | 放弃 |
| v8.9 FT sleeves | 前视宇宙 + 被证伪面板 | 历史产物，不再使用 |
