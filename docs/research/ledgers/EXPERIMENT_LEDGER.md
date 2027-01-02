# EXPERIMENT_LEDGER — 实验台账（append-only，含失败）

> 每条必填：git hash / 数据 schema 或 sha256 / 窗口 / 完整命令 / 改动文件 / 假设 / 指标 / RSS 峰值 / 时长 / 结论。

---

## EXP-000 · 2026-07-03 · 回溯 PBO/DSR（Phase 2.5）— **DONE / 结论 likely_overfit**

- git: `d8e065c`（分析脚本入库 commit）；输入 sha：ensemble_search_plus7/_tmp 27 文件（census 记录）
- 窗口：SEARCH 2024-08-30→2025-08-29（242d，quarantine 零接触，断言强制）
- 命令：`AI_quant_venv/bin/python3 scripts/analysis/pbo_dsr_ensemble_search_plus7.py`
- 改动：新增分析脚本（analysis-only）
- 假设：生产 blend 选择可能是噪声选择
- 指标：PBO 0.886(S=8)/0.882(S=16)；IS 赢家 OOS 均秩 6.5/27；DSR 0.919@N27→0.875@N200；半窗 Spearman −0.12；重放保真 Spearman 0.9922
- 资源：RSS 峰 2.23 GiB / 435 s
- 结论：**REJECT 单点赢家选择**；族信号存续（27/27 正，中位 +54%）→ 派生 H-001

## EXP-P4 · 2026-07-03 · 隔离守卫实施（Stage A）— **DONE / 19 tests + 3 smokes 通过**

- git: `e06ca86`；改动：`configs/quarantined_windows.json`、`src/quantagent/backtest/quarantine.py`、`scripts/baseline_protocol.py`、`tests/test_quarantine_guard.py`
- 验证：单测 19 passed；CLI 冒烟（quarantined→exit 3；clean 2025-06→08 运行正常；override 运行+trust_class 戳+日志 1 行）
- 资源：秒级/`<2 GiB`

## EXP-PB · 2026-07-03 · 生产可复现物化（Stage B）— **DONE / 数值全等**

- git:（Stage B commit，见 git log）；改动：`configs/production_blend.json`、`scripts/materialize_production_composite.py`、`tests/test_production_blend.py`、`run_v89_closed_loop.sh`（sleeve 默认 short+mid + blend 步切换）、旧 PRODUCTION_CONFIG 盖戳
- 验证：blend 等价单测 3 passed；from_composite 与 from_sleeves 两模式 vs 冻结 winner artifact `identical_values=True, max_abs_diff=0.0`（1,410,354 行）
- lineage：plus7clean sha256 `272e4736…`（8.1G 全量，28s）

---

## EXP-001 · 2026-07-03 · 族稳健 blend（H-001）— **DONE / H-001 未获接受（信息量高）**

- git: aa5b322（执行时 HEAD）；输入：ensemble_composite.parquet（sha 见 production_blend.json）
- 窗口：SEARCH 2024-08-28→2025-08-31（quarantine 断言）；k=10 固定；variant C；N=4 预注册
- 命令：`AI_quant_venv/bin/python3 scripts/analysis/exp001_family_robust_blend.py`
- 结果（CAGR / maxDD / 换手 / 最差季度）：
  C1 先验平均 +38.7% / 20.2% / **0.051** / −18.1%；C2 生产 rank(1,1,0) +73.2% / 14.5% / 0.159 / −10.3%；
  **C3 rank 中位 +54.0% / 12.6%(最佳) / 0.336(超标) / −8.4%(最佳)**；C4 rank(1,1,1) +67.8% / 21.2% / 0.155 / −28.4%
- 判定：无聚合配置全门通过（C3 仅败于换手门）⇒ H-001 按预注册标准**不接受**；C2 保持 likely_overfit 标签。
  诚实注记：本窗=C2 自己的选择窗，比较结构性偏向 C2；全员 2024-12→2025-02 亏损（族级 regime）。
  C1（曾用作 holdout 信任锚）在窗内明显弱 + 换手 0.05 过低（raw-score 平均导致排名僵化）。
- 资源：63.5s / RSS 2.46 GiB；产物 runtime/reports/v89_closed_loop/exp001_family_blend/（<1MB）

## EXP-002 · 2026-07-03 · C3 换手 EMA（H-002）— **DONE / H-002 全门通过（带窗口注记）**

- git: aa5b322；窗口/评测同上；N=3 预注册（α∈{0.3,0.5,0.7}，per-symbol ewm(adjust=False)）
- 命令：`AI_quant_venv/bin/python3 scripts/analysis/exp002_turnover_ema.py`
- 结果：C3_raw +54.0% / DD 12.6% / turn 0.336 / worstQ −8.4% →
  ema0.3 **+82.5%** / 14.1% / **0.022** / −3.0%；ema0.5 +71.4% / 18.0% / 0.041 / **+27.6%（四季全正）**；
  ema0.7 +74.0% / 14.5% / 0.077 / +5.4%（四季全正）
- 判定：三个 α 全部通过（换手 ≤0.10 且 CAGR/最差季度未劣化 −3pp）⇒ **H-002 接受**：EMA 平滑把换手压 4–15 倍且不弃收益。
  ⚠ 注记：绝对量级属被复用的 SEARCH 窗，仅机制可信（降换手成本 + 牛腿持有效应）；窗内只有一个回撤事件，慢书的"慢出场"风险未被检验。α 加冕**推迟**至 walk-forward/FRESH 窗（不做在本窗挑 max 的事）。
- 累计试验台账：blend 族 37+4+3=**44**
- 资源：59.5s / RSS 2.1 GiB；产物 runtime/reports/v89_closed_loop/exp002_turnover_ema/（<1MB）

## EXP-004 · 2026-07-03 · 长 sleeve 诊断（H-004）— **DONE / 诊断结论已档**

- git:（P-E 后 HEAD）；窗口 SEARCH，PIT 纪律 = 每 horizon 限 `label_end < 2025-09-01`（h120 评估止于 2025-03-06）
- 命令：`AI_quant_venv/bin/python3 scripts/analysis/exp004_long_sleeve_diagnostic.py`
- 结果：长 sleeve h120 ICIR 2.24（全族最高）且唯一 bear-regime 非负 IC（h60 +0.069）；但与 mid 秩相关 0.783（高冗余）；k10 静态掺长伤最差季度（−2.6%→−16%/−26%），k30 掺 0.5 微升（+12.6%→+15.5%）
- 判定：weight=0 在 k10 生产书**当前可辩护**；熊市保险价值 + 宽书交互 → 派生 H-005 两个候选设计（未立项）。试验数 +0（诊断）
- 资源：2.6s / RSS 0.91 GiB；详见 LONG_SLEEVE_DIAGNOSTIC.md

## EXP-008 · 2026-07-04 · H-008 走式验证 — **RUNNING（GPU 已授权）**

- 协议：WALK_FORWARD_PROTOCOL_H008.md（4 折 expanding、embargo 126 交易日、候选 N=6 预注册、选择指标先验=中位折 CAGR、全 gate；累计 N=50）
- git: `4ac8e8b`（runner+evaluator 入库）；启动 2026-07-04；runner=`scripts/analysis/run_wf_h008.py`（RAM 48G/OOM 重试一次/磁盘 6G 守卫，逐 sleeve ledger → `wf_h008/runner_ledger.jsonl`）
- F1/short_5d 起跑实测：GPU util 99%；评测驱动 `exp008_walkforward_eval.py` 待重训完成后执行（F4 复用生产 retrain，零 GPU）
- 纪律：新鲜窗零接触（guard 强制）；候选定义冻结；无中途调参
- **执行事故链（全部按协议中止+诊断，候选/超参零改动）**：
  ①abort#1（git 3b9b23d 前）：runner 未设 `QUANTAGENT_HORIZON_ASSIGNMENT` → F1 short/mid 训在 17/20 特征（prod=22）→ 作废重训；同时发现 8192/1024 长 sleeve 配置在生产史上从未成功；新增**机械 schema-parity 门**
  ②abort#2（5d57906）：长 sleeve 在生产同款 2048/128 下仍 OOM → 诊断出 `--train-micro-batch` 在 dates_per_step=1 下是 **no-op**（按日分组无从再切）+ 碎片化贴顶；expandable_segments 单独不够
  ③abort#3（c0939b1→29e4c63）：加 activation checkpointing（梯度精确，等价冒烟 6 位小数一致）后长 sleeve 训完 5.3h，**被 schema 门拒绝：fold=178 特征 vs prod=90** → 挖出未记录的生产血统 `QUANTAGENT_JUDGMENT_MAX_FACTORS=64`（finish_long_plus7.sh；已补录 production_blend.json lineage）
- 副产品：trainer 获得 `--activation-checkpointing`（Phase 8 资产）；生产 lineage 补全两个 env 依赖；浪费 GPU ≈6.5h（全程有账）

### EXP-008 终局（2026-07-06）— **完成 / C3+EMA 按预注册门 REJECTED（不采纳），相对优势记录在案**

- 重训 9/9 成功（schema 门全过）：short 25–33min、mid 27–40min、long 176–255min；RSS 峰 18.7G；GPU 有效 ≈13h
- 评测：24 次 variant-C（+8 次 15bps 敏感性）；RSS 峰 1.9G/197s；产物 `wf_h008/{wf_summary.json,candidate_fold_metrics.csv,stitched_daily_returns.csv,cost_sensitivity_15bps.json}`
- **折表（CAGR）**：F1(bench−2.6%)/F2(**bench−33.1%**)/F3(+69.4%)/F4(+46.5%)：
  C1 −5.2/−55.2/+29.1/+78.2（中位+12.0，最差−55.2）｜C2 −8.9/−33.0/+82.2/+56.6（+23.8，−33.0，**换手 0.28–0.70/日超 R3**）｜C3中位数 −7.9/−29.7/+39.4/+71.1｜**C3_ema0.7 −6.9/−29.9/+73.0/+77.8（中位+33.0，最差−29.9，worstDD 25.0%，DSR 0.736 全场最高）**
- 15bps 敏感性：C3_ema0.7 中位衰减 −8.8%（F2 几乎不动 −29.9→−30.2）；C2 −22%（F2 −33→**−52.7**）
- 门判定（C3_ema0.7）：胜过 C2 门 ✓、DD 门 ✓（C2 自己 worstDD 31.5% ✗）、成本门 ✓、行业门 ✓、新鲜窗零接触 ✓；**换手门 ✗（max 0.259 > 0.10 承诺；SEARCH 窗的 0.02–0.08 不外推）**、**统计门 ✗（fold-block PBO 0.833 粗粒度、DSR 0.736<0.95）** ⇒ 预注册规则下不采纳
- **科学结论**：①C1 信任锚被走式否定（全场最差）②C2（现生产候选）不稳健：worstDD 超门 + 换手在压力折爆表 ③C3_ema0.7 = 当前证据下最优配置（4/5 轴占优）但族级共同失败模式 = **F2 型崩塌折（2024H1 微盘股崩）无一幸免** → 缺的是回撤/regime 暴露控制层，不是 blend 选择 ④换手本身窗口依赖
- 试验数台账：blend 族 50（含本次 6 复评）；生产配置**不变更**（无 proposal，按指令）

## EXP-009 · 2026-07-06 · 暴露控制 overlay（H-009，N=3 先验）— **DONE / 全部 REJECTED**

- git f52a0f2；12 次 variant-C；102s / RSS 1.8G；产物 wf_h008/exp009_overlay/
- R1 回撤分档 ✗(worstDD 27.0%>25.0%)；R2 MA60 ✗(仅换手 F1 0.360)；R3 波动分档 ✗(中位 26.0%<28.0%)
- 机制：R2 方向正确（F2 +7.1pp、worstDD 23.1%）败于横盘 whipsaw churn → H-010

## EXP-010 · 2026-07-06 · R2 滞回修复（H-010，N=2 先验，**本线最终迭代**）— **DONE / 全部 REJECTED，线关闭**

- git（见 HEAD）；8 次 variant-C；70s / RSS 1.83G；产物 wf_h008/exp010_hysteresis/
- R2a 确认滞回：**风险端全周期最佳**（F2 −16.8%、worstDD 19.9%、中位 +33.2%、F3 +117.9%）但 F1 换手 0.362 ✗（whipsaw >5 日，每切换交易半书）；R2b EMA gross：换手 ✓ 但 F2 −38.0% ✗（双向迟钝）
- 累计 blend+overlay N=**55**；无生产提案；**结构性结论：churn 应在书构建层解（Track A 持有期/节流），不在 overlay 层**；R2a 封存待 FRESH 窗

## EXP-003 · 2026-07-03 · 新鲜数据入库+冻结（H-003）— **RUNNING（用户已批准）**

- 发现①：TickFlow SDK 2026-06 破坏性变更（`start_date/end_date`→epoch-ms `start_time/end_time`）导致日更脚本静默失效 = **panel 冻在 2026-05-18 的根因**
- 发现②：SDK 现默认返回**今日向前复权**历史（600519 05-18 close 1292.31 ≠ panel 1323.00）；`adjust="none"` 与 panel as-of-day 基准精确相等；volume 单位 = 手（panel = 股，×100 换算，实测 49,661×100≈4,966,097）；amount/OHLC 完全一致
- 修复：`update_market_panel_daily.py` 改 epoch-ms + `adjust="none"` + volume×100（含注释审计线索）
- 冒烟纪律：连通性冒烟**不写 panel**（`--max-symbols` 部分追加会因 `> last` 过滤永久毒化后续全量追加——已识别并规避）
- 冻结守卫先行：2026-05-19→2027-12-31 已入 quarantined_windows.json（frozen_future_holdout），数据未落地前评测已 fail-closed
- **首轮摄取 QC（2026-07-03 夜）**：appended 73,284 行 / new_max 2026-07-02，但 ①**2026-05-19 整日缺失**（TickFlow 掉首日，两次实测复现；根因修复=start 提前 3 天缓冲）②**1,281/3,653 symbols 全窗失败**（限流；每日覆盖 3,637→2,361）③05-20 的涨跌停旗标错用 05-18 prev-close
- 修复：`scripts/repair_fresh_window_20260704.py`（count=40 全量重取 + 3 次退避重试 + 仅插缺失行不覆盖 + **全窗旗标重算** + tail 备份）后台运行中；完成后 QC → FRESH_HOLDOUT_FREEZE_MANIFEST.md

## EXP-011 · 2026-07-06 · 书构建层 churn 控制（H-011，N=5 先验，Track A 第一批）— **DONE / 全部 REJECTED（0/5），churn 机制本身被证明**

- git 注册 `1994cd4`（先注册后跑）；40 次 variant-C（20×8bps + 20×15bps）；327.6s / RSS 2.02G；产物 wf_h008/exp011_book_churn/
- 中途一次协议中性修复：实现层防失控 assert（书≤40）与注册定义（B3 无上限）矛盾 → 放宽到 500，候选零改动
- **折表（8bps CAGR）**：B1 −6.2/−43.0/+81.2/+91.5；B2 +14.5/−40.4/+62.4/+79.8；B3 +6.5/−31.6/+66.4/+86.2；B4 +15.0/−40.1/+74.2/+67.1；B5 +7.5/−33.5/+77.0/+60.6（载体基线 −6.9/−29.9/+73.0/+77.8）
- **门判定**：G1 换手 B2 0.041/B3 0.015/B4 0.034 **✓**（4–17× 优于 0.10 承诺；B1 0.153/B5 0.140 ✗）；**G2 worstDD 全员 ✗（30.8–37.4% vs 25.0%）；G3 F2 全员 ✗（全部劣于基线 −29.9%）**；G4 中位全员 ✓（+34.0~+41.1% vs +33.0% 基线）；G5/G6/G7 全过
- **发现①**：churn 已解——换手门在书层用一行规则即可过，且中位 CAGR 反升、F1 由 −6.9% 翻正至 +15.0%
- **发现②（拒绝主因）**：**慢书在崩塌折死得更惨**——载体的每日重选=隐性崩盘防御（分数衰减→快速换出崩塌名字）；keep-zone/锁仓/节流的每一天延迟都直接变成更深回撤；B5 的 confirm-5+0.1/日 ramp 太慢无法抵消。churn 控制与崩盘生存在本信号族上**结构性冲突**
- **发现③（评测器稳健性）**：k=10 折级 CAGR 有 **±3pp/1–2bps 扰动噪声 + 偶发 >20pp 盆地跳变**（B1/F1 bps 扫描 −6.2/−4.2/−8.4/−6.1/+17.2% @8/9/10/12/15bps；已验证确定性+无输入变异）⇒ EXP-008..011 所有 <5pp 折级差异在执行路径噪声内；F2 失败非噪声（5/5 同向 2–13pp）
- PBO 0.833（粗粒度不变）；DSR@N=60：B3 0.885 最高、载体 0.872，无一 ≥0.95；累计 N=**60**
- 结论：无生产提案；B2/B3/B4 机制封存为构件；**下一步=结构性变化而非参数挖掘**（k=30 宽书 + 路径噪声带测量 → H-012 另行预注册；4 折 k=10 挖掘已到收益递减点）

## EXP-012 · 2026-07-06 · k=30 宽书结构稳健性（H-012，N=3 先验）— **DONE / 全部 REJECTED（0/3），基础设施级发现**

- git 注册 `66560e2`（先注册后跑）；48 次 variant-C（4 书 × 4 折 × bps∈{8,9,10}）；407.7s / RSS 1.90G；产物 wf_h008/exp012_widebook/
- **折表（8bps）**：W1 素 k30 −4.6/−31.8/+70.1/+95.8（maxTurn 0.397）；W2 k30+部分调仓 +9.1/−39.4/+58.6/**+96.4**（maxTurn **0.015**）；W3 C2@k30 −8.9/−37.9/+58.3/+41.8（maxTurn 0.508）；REF k10 载体 −6.9/−29.9/+73.0/+77.8
- **门判定**：W1 ✗G1/G2/G3；W2 ✓G1（6× 裕度）✓G4（中位 +33.9% 全场最佳）✗G2（32.3%）✗G3（F2 −39.4%）；W3 ✗G1/G3/G4（中位 +16.4%——现生产候选信号加宽即崩）
- **发现①**：素加宽反而更抖——k30 每日重选换手 0.30–0.51 > k10 的 0.11–0.26（排名边界穿越随 k 增长）；宽书必须配平滑机制
- **发现②（基础设施级）**：**W2 的 bps 噪声带 0.007 vs k10 载体 0.088 = 12× 收窄**（F4 三点位完全一致 +0.964）——全周期唯一折级差异可信的配置形态；W3 噪声带 0.195（C2 信号+集中调仓=最脆）
- **发现③**：崩塌折与书宽无关（W1 −31.8/W2 −39.4/W3 −37.9 vs k10 −29.9）——**F2 暴露是信号级**（模型族在崩塌期持续把崩塌段排前），任何书变换不解，只有 regime 暴露控制（R2a 型）碰到过它（F2 −16.8%）
- PBO 0.667（↓自 0.833）；DSR@N=63 全 <0.95（W1 0.786 最高）；累计 N=**63**
- 结论：无生产提案；**周期结构图完成**：换手已解（partial-adjust 任意 k）+ 路径噪声已解（W2 形态）+ 崩塌未解（书层任何宽度均不可解）⇒ 唯一未测组合 = 低 churn 书 × 快速 R2a de-risk → H-013（本周期最终折接触批次，硬停止条款）

## EXP-013 · 2026-07-06 · 低 churn 书 × 快速 de-risk 合成（H-013，N=2 先验）— **INVALID（处理从未被施加）→ 触发 INC-E1 重大发现**

- git 注册 `4fd2b20`（先注册后跑）；24 次 variant-C；产物 wf_h008/exp013_synthesis/
- 表面结果（S1/S2 与 W2 基线折表几乎逐点相同、换手 0.008–0.018、mean_gross 0.68–0.88）触发执行取证：**R2a flip 日 invested fraction 0.998 纹丝不动 → overlay 从未表达**
- 判定：**INVALID-AS-DESIGNED**（非 REJECTED——处理未施加，无信息量）；硬停止条款照常生效：H-008 4 折冻结至 FRESH 首读或用户重开
- 取证链（3 探针）→ 根因 = **INC-E1 执行模拟器跨日订单去重缺陷**（见下一条与 EVALUATOR_ORDER_DEDUP_BUG.md）

## INC-E1 · 2026-07-06 · 执行模拟器跨日 (symbol,side) 静默吞单 — **全评估栈级缺陷，已证实+量化，修复方案待用户批准**

- **机制**：`OrderManager._make_id` 确定性 sha1（signal_id="manual" 恒定）+ `_submit_all` 对 history 已有 id 静默 `continue` + 模拟器全期共用一个 manager 且从不 `reset_daily_counters` ⇒ **每只股票整个回测最多买一次、卖一次**，重复同向订单无审计地消失
- **4 行复现**：tw=[0.50,0.25,0.50,0.50] 单票 → d3 回补单消失，仓位永停 25%
- **量化**：①F1 C3_ema0.7 k10 素书：意图订单值 **81.6% 被静默丢弃**（1,796 单/141.6M vs 成交 31.9M，当日意图口径）②W2×恒定 0.5 gross：首日 48.5% 正确、随后每日+4~5% NAV 爬回满仓 ③W2×R2a flip 日 invested 0.998 不动
- **影响面**：全部 variant-C（含 +17.3% 信任锚、EXP-000..013、PBO/DSR 重放）；失真分层=素书中度（重入场+drift 再平衡被丢）/平滑书重度（增量全丢，"低换手"是伪影）/overlay 首卖可执行但 re-risk 回补全丢；**EXP-011 发现③的路径噪声大部分即本 bug**（毫厘成交差决定谁先占 history 槽→级联）；基准线不受影响（不经模拟器）
- **纪律**：EXP-008..013 全部结论戳 `pre-INC-E1`，修复重跑前不得引用；红线"trusted evaluator 语义变更先问"→ **补丁只提案未应用**（两行修复：日循环 reset_daily_counters + signal_id 带日期）；回归契约测试入库 tests/test_order_dedup_regression.py（xfail strict=True，修复落地即强制摘标）
- **为什么以前没炸**：单测用逐日新 manager/唯一 signal_id；重放保真=坏模拟器 vs 同一坏模拟器（Spearman 0.9922）；只有"同名多次同向交易"书型显形——本周期书构建实验第一次系统性触碰
- 再验证顺序提案（修复批准后）：单测→信任锚（v8.9 rankfix +17.25%、plus7 holdout 族）→EXP-008 折表→EXP-009..013→PBO/DSR 全量；≈2-3h CPU
- 累计 N=**65**（EXP-013 两候选照记，虽 INVALID）

## INC-E1 修复 PROMOTED + 再验证级联 · 2026-07-06 · **用户批准 → trusted-evaluator 默认修正，全部 pre-INC-E1 数字重跑**

- **批准**：用户 2026-07-06 明确批准 "Promote fix + full re-validation"（红线"trusted evaluator 语义变更先问"满足）
- **修复**：`fix_cross_day_order_dedup` 默认 False→**True**（commit `7f09453`）；日循环 `reset_daily_counters()` + 按日 `signal_id=bt-YYYYMMDD`；置 False 可复现 pre-INC-E1 旧模拟器（取证用）；OrderManager.reconcile 新增 signal_id 参数（默认 "manual"，实盘幂等路径不受影响，模拟器是唯一调用者）
- **验证**：buy→cut→rebuy 默认 3/3 成交（旧 2/3）；`tests/test_order_dedup_regression.py` 摘除 xfail 标记（现断言修正行为）+ 新增旧路径复现测试（flag=False→2 成交）；95 execution 测试全绿；生产 materializer 字节等价**不受影响**（只 blend sleeve 分数，不经模拟器）

### 再验证① EXP-008 折表（corrected，commit `2825c97`）— **重大反转**
- 命令：`AI_quant_venv/bin/python3 scripts/analysis/exp008_walkforward_eval.py`（默认拾取修正后 sim）；产物 wf_h008/{wf_summary,candidate_fold_metrics,stitched_daily_returns}，pre-INC-E1 副本存 wf_h008/pre_inc_e1/；报告 EXP008_CORRECTED_INC_E1.md
- RSS 峰值 **2.0 GiB**；时长 **210s**；CPU-only；零重训；零 fresh-holdout 接触（4 折全 OOS<2025-09-01，guard 武装）
- **换手 3–13× 上修（核心伪影）**：C3_ema0.7 maxTurn 0.259→**1.035**；C3_ema0.3 0.070→**0.643**；全候选 0.57–1.35/日 → **EXP-011"换手已在书层解决"被推翻**（是被丢的增量单，非低 churn）
- **DSR 崩塌**：C3_ema0.7 0.736→**0.026**；全候选 DSR<0.05 → N=50 多重检验校正后**无任一 blend 有显著换手调整后 Sharpe**
- **中位折 CAGR 崩塌**：C3_ema0.7 +33.0%→**+1.3%**；C3_ema0.3→+7.8%（现最佳）；C3_ema0.5→+3.9%；incumbent C2 +23.8%→**−24.6%**（现全场最差）；全候选中位超额 vs 基准为负（−24%..−34%）
- **F2 崩塌更深**：−53.7%..−70.9%（vs bench −33.1%）；C3_ema0.7 最不坏 −56.7%
- **15bps 敏感性（重生成 corrected）**：C2 每折 −47%..−78%；C3_ema0.7 −31%/−65%/+8%/+1% → 真实换手下极端成本敏感
- **fold-block PBO 0.833→0.167**（一致平庸，非利好信号）
- **方向守恒**：EMA 平滑仍碾压快速逐日重选书（C1/C2/median）→ H-008 定性结论（平滑有益、C2 非强锚）存活，但经济性摧毁、换手门普遍严重违反

### 再验证② 信任锚 v8.9 rankfix k50 clean-OOS（corrected）
- 命令：`baseline_protocol.py --predictions .../v89_rankfix_20260613_1044/ensemble_composite.parquet --top-k 50 --start 2024-08-09 --end 2025-08-29 --score-column composite_score --variants C_flags_eligible_delay1`
- **corrected ann +30.09%**（vs pre-INC-E1 +17.25%——但后者窗口更长含 2026 回撤，不可直接比）；**excess −35.23%**（bench +65.32%，clean bull 窗口大幅跑输被动等权）
- **关键洞察**：INC-E1 对收益方向**不定**——k10 快书隐藏换手成本（修正后收益↓）；k50 牛市窗口冻结回补（修正后收益↑）。诚实结论不变且被强化：strat 在 clean 窗口大幅跑输等权基准

### 再验证③ EXP-011 book-churn（corrected）— 进行中，见下批次
- pre-INC-E1 副本存各 exp0{09..13}/pre_inc_e1/；EXP-011/012/013 硬编码 BASE 门槛为 pre-INC-E1 载体值，需按 corrected 载体重判（在报告中重裁，非改脚本）

### 再验证④ EXP-010 R2a hysteresis overlay（corrected，EXP010_CORRECTED_INC_E1.md）— **R2a 崩塌优势坐实为伪影**
- 命令：`AI_quant_venv/bin/python3 scripts/analysis/exp010_hysteresis_overlay.py`；77s，RSS 1.9 GiB；pre 副本 exp010_hysteresis/pre_inc_e1/
- pre-INC-E1 R2a F2 **−16.8%**（周期最佳风险画像）= 伪影：de-risk 卖出后 bug 丢弃全部 re-risk 回补单 → 书冻结防御。修正后 R2a 正常回补付真实往返
- **corrected R2a**：F1 −20.3%/DD14.5% · **F2 −48.5%/DD28.2%**（vs 载体 −56.7%/33.9% = +8pp CAGR/+6pp DD）· F3 +16.7%（vs +33.4% 上行被稀释 17pp）· F4 +14.7%（−7pp）；换手 0.74–0.86，mean_gross 0.68–0.88
- **结论**：R2a 是真实但温和且有成本的崩塌对冲（非免费午餐）。**书层 B2_minhold10 全面碾压 overlay 层 R2a**：B2 崩塌改善更多（−40.2% vs −48.5%）且中位收益↑（+36.4%）而 R2a 崩塌改善少且稀释收益 → **churn/崩塌控制归属书构建（min-hold）而非 gross 切换 overlay**，修正数据更强支持 Track A 优于 overlay 线
- **Track D 再定范围**：gross-exposure RL overlay 的基线机制（R2a）已被书层压制 → RL 价值（若有）应为 min-hold 书之上的 turnover-aware 控制器，非独立 gross scaler
- N 不变（冻结候选重跑）。EXP-009 raw overlay (R1/R2/R3) 与 EXP-012 wide-book 修正重跑待做（同属 user-authorized 再验证，无新 trial）

## H-015 双轨换手比较（EXP-015，Track L vs Track H）· 2026-07-07 · **Track L 验证 / Track H 拒绝（成本不生还）**
- track: dual；候选 8（4L+4H，先验冻结 registry H-015）；N 65→**73**；命令 `AI_quant_venv/bin/python3 scripts/analysis/dual_track_eval.py`；产物 exp015_dual_track/{results.json,dual_track_metrics.csv}；报告 DUAL_TRACK_RESULT_H015.md
- 数据：wf_h008 冻结 sleeve 预测 + silver panel（sha 见 H-003 manifest）；窗口 H-008 F1–F4（全 OOS<2025-09-01，guard 武装）；bench eqw-all-A；corrected sim；8/15/25bps
- RSS 峰值 **2.06 GiB**；13m25s；CPU-only；零重训；零 fresh 接触
- **净指标（8bps median CAGR / median excess / maxTurn / F2 / med@25bps / DSR）**：
  - L1_c3ema07_minhold10 **+36.4% / +14.4% / 0.202 / −41.0% / +24.1% / 0.055**（最佳整体）
  - L4_c3ema07_reb10 +31.8% / +9.9% / 0.190 / −46.5% / +21.8% / 0.041
  - L3_midlong_minhold10 +27.4% / +5.5% / 0.200 / **−33.0%（最佳崩塌）** / +16.9% / 0.040
  - H4_short_minhold3 +16.8% / −12.0% / 0.627 / −51.8% / **−10.7%（25bps 死）** / 0.004
  - L2_midlong_ema07 +12.0%（plain 无 hold→churn 1.01 弱）；H1/H2/H3 全负（churn 1.2–1.44，25bps −48~−57%）
- **门**：Track L L1/L3/L4 各 **4/5**（仅差 worstDD：崩塌折 35–37% vs 载体 33.9%）；Track H H4 4/5 但**差关键 med@25bps 门**（成本生还=H 轨定义门），其余 1–2/5
- **PBO 0.0**（L1/L4 一致占优→IS 最佳从不 OOS 低于中位）；**DSR 全 <0.06**（N=73 生产统计门不过）
- **结论**：**Track L 验证为稳健路径；Track H 因不生还真实成本被拒绝**。换手控制（min-hold/reb-throttle）而非周期是杠杆（L2 plain churn 1.01 弱，加 min-hold→L3 +27.4%；快信号 H4 min-hold-3 亦被救 +16.8%）。最佳稳健 = **L1_c3ema07_minhold10**（首个中位超额为正 +14.4%，vs 载体负）；最佳防御 = L3（F2 −33.0%）。**均非生产就绪**（worstDD ~36% 崩塌折 + DSR<0.06）；折已重挖，FRESH 为仲裁。无生产提案。

## Track C 因子批次 1（defensive/low-turnover，DUAL_TRACK_FACTOR_BATCH_PLAN.md）· 2026-07-07 · **1 survivor: D1_low_vol_20**
- track: C（因子生成）；候选 7（先验冻结）；命令 `AI_quant_venv/bin/python3 scripts/analysis/dual_track_factor_batch.py`；产物 FACTOR_CANDIDATE_LEDGER.csv
- 窗口 2023-07-03..2025-08-29（pre-quarantine，断言）；PIT-safe DSL（quantagent.factors.expr）；116s，RSS 2.70 GiB，CPU-only，零 fresh 接触
- **验收逻辑修正**（第一版 bug：sign-agnostic accept 收了负 IC capacity-trap + 去相关把 D1/D7 双杀）→ 现要求 oriented-positive IC + 低换手 + 成本生还 + (defensive)崩塌 IC≥0 + 去相关簇保最优
- **survivor: D1_low_vol_20 = −TsStd(Returns(Close,1),20)**：rank_IC10 +0.080 / ICIR +0.35 / 换手 0.074（≈13.5 日持有）/ **F2 崩塌 IC +0.080（崩塌期仍有效=防御）** / LS@25bps +0.0045（成本生还）→ 正是 H-015 残余崩塌（信号级）所需杠杆
- D7_downside_range redundant（0.91 corr D1）；D6_vol_compression reject（换手 0.329>0.15，但 ICIR 0.48 最高→留待中换手批次）；D2/D3/D4/D5 reject（负 oriented IC=反转/流动性溢价，long 侧=capacity trap）
- **物化计划**：注册 synth_low_vol_20（不入生产）；下一步集成测试 = D1 rank 以 0.3 权重 tilt corrected C3_ema0.7 载体 × L1 min-hold-10 书，看是否改善 F2 崩塌/worstDD；数据集重建延后至集成测试证成。FRESH 仍为仲裁

## EXP-016 · D1_low_vol_20 集成测试（H-015 物化计划）· 2026-07-07 · **防御因子 tilt 修复崩塌/DD，代价=中位收益减半（真实 trade-off）**
- track: dual（Track C 因子 → Track L 书集成）；候选 1 新（D1 tilt w=0.3；w=0 复现 L1 已计）；N 73→**74**；命令 `AI_quant_venv/bin/python3 scripts/analysis/dual_track_d1_integration.py`；产物 exp016_d1_integration/results.json
- 载体 = corrected C3_ema0.7 rank ⊕ 0.3×D1 rank；书 = min-hold-10（L1 赢家）；corrected sim；8/15/25bps；4 折；200s，RSS 2.14 GiB，零重训，零 fresh 接触
- **D1 tilt vs L1 baseline**：中位 CAGR8 +36.4%→**+18.6%**（减半）；worst fold/F2 崩塌 −41.0%→**−27.1%（+14pp，全测最佳崩塌）**；**worstDD 36.6%→24.8%（−12pp，现过门<33.9%）**；median@25bps +24.1%→+9.2%（仍生还）；换手 0.198（不变，D1 低换手不加 churn）；F4 +71.2%→+35.9%（牛市上行被稀释=防御代价）
- **结论**：D1 防御 tilt 精确修复 H-015 残余崩塌/DD 失败（唯一未过的 worstDD 门现过），代价=中位收益减半（低波 tilt 让出高动量牛市上行）。**真实风险/收益权衡非免费午餐**：Calmar 0.99→0.75（中位降幅>DD 降幅），但绝对 worstDD 与崩塌生还大幅改善。最佳 drawdown-adjusted/崩塌生还候选 = **L1_d1tilt_w30**（worstDD 24.8%、F2 −27.1%、中位 +18.6%、25bps 生还 +9.2%）；最佳原始 CAGR = L1 baseline（+36.4%）。w 不扫（避免 fold 调参）；FRESH 为仲裁。均非生产就绪（DSR 未测新配置，折已重挖）。无生产提案。

## EXP-017 · 基本面质量 tilt 集成（H-017 阶段2）· 2026-07-07 · **REJECT 崩塌防御——长短 IC 不等于长多书改善**
- track: dual（Track C 基本面→Track L 书）；候选 1 新（quality tilt w=0.3）；N 74→**75**；命令 `dual_track_d1_integration.py --factor quality`（复用泛化后的集成 harness）；产物 exp017_quality_integration/results.json
- 载体 = corrected C3_ema0.7 rank ⊕ 0.3×QF_quality rank（roe+net_margin+gross_margin 按日 rank-mean，+1 日 lag）；书 = min-hold-10；206s，RSS 2.64 GiB
- **quality tilt vs L1 baseline**：中位 +36.4%→**+34.2%**（几乎不减，远好于 D1 的减半）；**F2 崩塌 −41.0%→−45.1%（更差 4pp！）**；worstDD 36.6%→37.8%（略差）；**F1 弱折 +1.5%→+7.8%（改善！DD 15.6→12.4%）**；F3/F4 稀释；median@25bps +24.1%→+20.9%（仍强）；换手不变 0.196
- **关键方法论发现**：因子的**截面长短 crash-IC（+0.08）不等于集中长多 top-10 书的崩塌改善**——quality 在全宇宙 long-short 崩塌有效，但并入动量 top-10 书后崩塌反而略差。D1 低波有效因其直接剔除高波崩塌名（对长多书有效），quality 是弥散基本面特征。
- **判定 REJECT 崩塌防御**（未改善崩塌/DD——实际瓶颈）；但 quality **改善 F1 弱/平折**且几乎零收益代价 → 潜在 regime-conditional（弱/震荡市）用途，非崩塌防御。三方对比：L1 baseline（+36.4%/F2 −41%/DD 36.6%）vs L1+D1（+18.6%/−27.1%/24.8%）vs L1+quality（+34.2%/−45.1%/37.8%）。**D1 低波仍是唯一验证的崩塌杠杆。** 均非生产就绪，FRESH 仲裁。无生产提案。

## EXP-018 · 板块轮动 tilt（sector relative strength）· 2026-07-07 · **REJECT——顺周期，崩塌灾难性恶化**
- track: dual（Track C 板块→Track L 书）；候选 1（sector_rs tilt w=0.3）；N 75→**76**；命令 `dual_track_d1_integration.py --factor sector_rs`（复用泛化 harness + `factors/sector_rotation.sector_relative_strength`，零新模块）；产物 exp018_sector_integration/
- 载体 = corrected C3_ema0.7 rank ⊕ 0.3×板块20d相对强度 rank；书 = min-hold-10；208s，RSS 2.17 GiB。**PIT 注记：sector_map=current_snapshot 成员=轻度泄漏（成员稳定）**
- **sector_rs tilt vs L1 baseline**：中位 +36.4%→+34.8%（略降）；**F1 弱折 +1.5%→+16.3%（大改善）**；**F3 牛 +97.2%→+111.8%（改善）**；**F2 崩塌 −41.0%→−66.4%（灾难 −25pp！）** worstDD 36.6%→42.5%；F4 +71.2%→+53.4%；median@25bps +24.1%→+22.8%；换手不变
- **判定 REJECT**：板块动量顺周期——弱/牛市助力但崩塌灾难性放大（领涨板块崩得最狠，2024H1 题材崩盘）。坐实 Stage 8"naive 板块动量 whipsaws"。
- **三 tilt 综合（D1/quality/sector）统一图景**：F2 崩塌由顺周期/高波暴露驱动——仅**去风险**（D1 低波）能救；**加动量**（板块）放大；**弥散基本面**（quality）够不到集中长多书。**L1 baseline 仍是收益冠军（中位 +36.4%、超额 +14.4%），无 overlay 能在不炸崩塌的前提下提收益。** 均非生产就绪，FRESH 仲裁。

## EXP-019 · regime-conditional D1 低波 tilt（仅崩塌 regime）· 2026-07-07 · **ACCEPT（最佳 Calmar/风险调整收益）——首个改善 drawdown-adjusted return 的 overlay**
- track: dual（Track C 因子 × 崩塌 regime overlay）；候选 1（d1_regime w=0.5 crash-only）；N 76→**77**；命令 `dual_track_d1_integration.py --factor d1_regime --weight 0.5`（复用 gross_series R2a + D1，零新模块）；产物 exp019_d1_regime_integration/；198s，RSS 2.22 GiB
- 载体 = corrected C3_ema0.7；tilt = D1 rank，**权重 0.5 仅当 R2a 崩塌 regime（bench<MA60 confirm-5，t−1观测t执行）激活，其余=纯动量**；书 = min-hold-10
- **d1_regime vs L1 baseline**：中位 +36.4%→**+25.3%**（远好于静态 D1 +18.6%）；**F2 崩塌 −41.0%→−32.3%（+9pp）**；**worstDD 36.6%→22.1%（−14.5pp，全场最低）**；F1 +1.5→+2.6%(DD 15.6→11.5%)；F3/F4 稀释（+97→+53、+71→+48：R2a 在牛市回调期误触发施加防御 tilt）；median@25bps +24.1%→+16.5%；换手不变 0.197
- **5-variant Calmar 综合（中位CAGR/worstDD）**：baseline 0.99；D1 静态 0.75；**D1 regime 1.14（最佳）**；quality 0.91；sector 0.82。**regime-D1 是唯一改善风险调整收益（Calmar 1.14>0.99）的 overlay，非单纯拿收益换 DD。**
- **判定 ACCEPT 机制**（过"更低 DD + 更好崩塌生还，收益代价可接受"验收门）：最佳 drawdown-adjusted 候选。残余成本=R2a 触发器在牛市回调误触（不扫参调触发器=避免 fold-mining）。**收益冠军仍是 L1 baseline（+36.4%，用户容忍高 DD）；风险调整冠军 = L1+D1_regime（Calmar 1.14）。** 非生产就绪（DSR 未测新配置、折已重挖、需 FRESH）。无生产提案。

## EXP-020 · 2026-07-08 · PIT 估值+基本面训练集集成（H-020，数据工程票）— **DONE / ACCEPTED（PIT 全过，估值信号强）**

- git 注册：1a39ddd（先注册后建）；VALUATION_FUNDAMENTAL_INTEGRATION_PLAN.md
- 诊断：生产 plus7clean（327列）零 firm-level 估值/基本面值，仅 missing_* 占位；但 LONG 腿 select_features 已按名 whitelist（架构缺口=数据缺口）；silver/fundamentals/metrics_panel.parquet 已是 PIT 面板（3654 syms，announce_date+available_at，eps/bps/ocfps/roe/margins/growth/debt）；valuation silver 目录空
- 复用：metrics_panel 原样、enrich merge_asof PIT 模式、trainer name-pattern、修正 strict_v8；新增 build_valuation_fundamental_features.py（TTM 去累计+比率+分位，向量化 rolling-rank）+ merge_valuation_fundamental_into_training.py（分块 RAM 安全）+ audit_val_fund_pit.py + ic_precheck_val_fund.py
- 产物：val_fund_quarterly.parquet（257k）+ val_fund_features.parquet（6.78M，57s/8.6G）+ training_dataset_alpha181_exec_v89_plus7clean_fund.parquet（6,781,038 行，行数不变，335 特征，feature_version=plus7clean_fund，schema_hash e815e492，55s/11G）
- TTM 自检：000001.SZ 2025Q3 eps_ttm=2.08 精确（去累计+滚动4Q）
- PIT 审计全过：G-PIT-3 as-of roe 4000/4000（修正同 available_at 多报表 tie-break：19.2% 组>1 报表，latest period_end 定序胜出）；G-PIT-4 当日截面分位 max|diff|=0.0；负 pb/pe=0%（亏损→NaN 设计）；max date 2026-05-13 隔离前，新鲜窗零接触；近年 pb/roe≈99.7% 覆盖
- IC 预检（隔离前，原始截面 rank-IC）：**pb vs 60d IC −0.091（t −28.9，ICIR −0.67）估值是强信号且此前缺失**；valuation_percentile +0.061（t +17.6）；pb_own_pctile_2y −0.063（t −25.6）；pe_ttm −0.035（t −10）。原始质量/成长 60d 弱负（roe −0.024、growth −0.012）=regime 混淆（小盘牛），作模型输入非 tilt
- 诚实排除（无 PIT 数据不造假）：PS/EV-EBITDA/股息率/分析师预期/turnover_rate/market_cap（无股本）
- 验收：本票纯数据工程，PIT 全过+覆盖达标+行数不变+schema 发出 ⇒ ACCEPTED；不动模型/生产；解锁 H-021 GPU 重训消融
- 累计 N：不计（数据工程票），维持 77

## EXP-021 · 2026-07-08 · GBM 消融：估值/基本面增量 alpha（H-021，N=4 先验）— **DONE / GPU (H-022) NO-GO，估值弱正/基本面负**

- git 注册：见 H-021 commit；LightGBM 截面 ranker，label=forward_return_60d 逐日 rank，train 2018..2022-12-31 / embargo / OOS test 2023-04..2025-08-29（隔离前，新鲜零接触）；494.6s；**峰 RSS 51.5 GiB（超 <16G 估计，未 OOM；后续须减特征/加流动性过滤降内存）**
- 折表（OOS mean rank-IC / ICIR）：A base(301) **0.18208 / 1.083**；B base+val(309) 0.18588 / **1.174**（Δ IC +0.0038，ICIR +0.09，pb/book_yield/earnings_yield 进 top15）；C base+fund(312) 0.18024 / 1.013（Δ −0.0018，**基本面伤 IC**）；D full(320) 0.17833 / 1.061（Δ −0.0038）
- **判定（先验门：B 或 D ΔIC≥+0.005 且新列进 top15 → GPU go）：无一达 +0.005 ⇒ GPU (H-022) NO-GO**。估值小幅正增量+改善一致性（ICIR）但 <门；原始基本面为噪声（regime 混淆，与 [[full-universe-deep-mlp-no-edge]] 及 EXP-017 一致）
- **诚实注记（方法学，非交付但重要）**：A base top15 由**逐日常量**特征主导（flow_margin_sh、idx_*_close、macro_shibor_1y）——这些无截面信息，作 regime/time 门；叠加全（含不可交易）宇宙 ⇒ 0.18 IC 夸大可交易 edge（phantom breadth，[[honest-baseline-truth]]）。估值标准 IC −0.09 大半已被 base 的 size/技术轴吸收 ⇒ 增量小=冗余，非"估值无用"
- **科学结论**：把原始估值/基本面塞进同一全宇宙模型不移动指针；提取估值价值的路径 = ①**可交易/容量约束宇宙**（去掉不可交易微盘 size 效应，估值冗余可能消失）②size 中性化后加估值 ③regime 条件化。⇒ 派生 H-022（CPU：cross-sectional-only base + 流动性可交易宇宙的估值增量重测；先于任何 GPU）
- 累计 N：+4 → 81

## EXP-022 · 2026-07-08 · 可交易宇宙估值增量（H-022，N=2 先验）— **DONE / 确认估值冗余（GPU NO-GO），跨宇宙复制**

- 控制 H-021 两混淆：截面-only base（250 特征，剔除逐日常量 idx/macro/flow）+ 可交易宇宙（eligible ∧ amount_mean_20d≥当日中位）；train 2018..2022 / OOS 2023-04..2025-08；73s；**峰 RSS 31.7 GiB（RAM 修复生效，vs H-021 51.5G）**
- 结果：A base_xs IC **0.15787** ICIR 1.067，top-decile 多头 60d **+4.58%（t+9.2）**，多空 decile +5.52%；B +val IC 0.15911（**ΔIC +0.0012**）top-decile 多头 +4.44%（**Δ −0.14pp**）多空 +5.36%。**8/8 估值列进 top15 重要度（模型用了它们）但净增量≈0，top-decile 多头反微降（轻微过拟）**
- **判定（先验门：ΔIC≥+0.005 或 top-decile 多头显著提升）：均不达 ⇒ GPU (H-023) NO-GO**
- **稳健结论（跨 2 宇宙×2 base 设计复制）**：估值/基本面作**原始输入**加进已含 alpha101/181+gtja191 的非线性截面模型，**无增量 OOS alpha**——现有价量因子库已张成估值信号空间（value/reversal/size 已被技术因子捕获），故估值虽有强 −0.09 **单因子** IC 但作模型输入冗余。**非"估值无用"，而是"此建模下冗余"**
- 保留价值：①PIT 估值面板已建可复用（regime 条件/防御 overlay/特定 regime 估值 tilt——EXP-017/019 已证条件价值）②诚实旗标：base 绝对 IC 0.16 偏高（先验因子库属性，非本实验引入；delta 结论不受影响，绝对值可疑留待未来泄漏审计）
- **对总任务的含义**：raw-CAGR 瓶颈**不在特征覆盖**（估值/基本面无增量预测力），在容量/book/执行（signal 多在不可交易名上=phantom breadth）+ 修正模拟器下的稳健性。特征线在无条件 alpha 上收敛
- 累计 N：+2 → 83

## EXP-023 · 2026-07-10 · 学习型 regime→tilt 权重元模型（H-023，N=2 先验）— **DONE / 两轴皆不过 ⇒ REJECT（先验门）；关键诚实发现：手设 overlay 的崩塌保护不可由因果学习复现**

- git 注册 e0a0ad1（先注册后建）；命令 `AI_quant_venv/bin/python3 scripts/analysis/regime_weight_meta.py`；产物 exp023_regime_weight_meta/results.json（含每次 refit 的全部学到权重 trace，可审计）；263s，峰 RSS 4.09 GiB，CPU-only，零重训，零 fresh 接触（IC/label 面板硬顶 2025-08-29，label 前向 10d 永不读隔离窗）
- 设计回顾：blend=(1−τ_s)·carrier+τ_s·tilt_s；组件 D1/quality/sector_rs（与 EXP-016..019 同函数同 PIT lag）；τ_s 与组件构成由 trailing（2018→t−11 embargo）regime 条件日截面 IC（h=10）**纯因果**学得，月度 refit；动量代理只作 τ 刻度。RW1=trend×vol 4 态；RW2=trend 2 态。carrier/book/sim/折全同 EXP-016..019
- **折表（CAGR8 / DD8 / CAGR25 / mean_τ）**：
  - RW1_4state：F1 **+16.4%**/7.6%/+8.7%/0.44 · F2 −32.7%/35.3%/−38.0%/0.19 · F3 +50.5%/11.0%/+35.9%/0.20 · F4 +54.9%/10.3%/+43.5%/0.34
  - RW2_2state：F1 +4.4%/12.7% · F2 −45.8%/36.6% · F3 +90.1%/9.4% · F4 +44.1%/12.4%
- **聚合**：RW1 中位 **+33.4%** / worstDD 35.3% / Calmar 0.947 / F2 −32.7% / med@25bps **+21.3%** / maxTurn 0.202；RW2 +24.2% / 36.6% / 0.663 / −45.8% / +16.1%
- **门判定（先验，跑后未改）**：A 轴（中位>36.4% ∧ DD≤36.6%）：RW1 差中位 3pp ✗；B 轴（Calmar>1.14 ∧ 中位≥25.3%）：RW1 Calmar 0.947 ✗；RW2 两轴皆远 ✗ ⇒ **REJECT 学习型 regime 权重线（本建模下），停线，不看折改规则**。硬门全过：med@25 +21.3% 生还、turn 0.202≤0.25、全因果（embargo 断言）、零隔离接触
- **科学发现（比门判定更重要）**：
  1. **因果学习器 3/4 折胜 L1 baseline**（F1 +16.4 vs +1.5、F2 −32.7 vs −41.0、F4 DD 10.3% vs 基线折 DD 更深）且 3/4 折 DD≤11%；输在 F3 牛折稀释（+50.5 vs +97.2，τ≈0.2 让出动量上行）→ 中位差 3pp
  2. **无法复现 EXP-019 的 worstDD 22.1%**：trailing 2018→2023-06 数据里 crash-highvol 态 D1 IC<0.01（学习器学到 τ=0 不防护），而"D1 在崩塌有效"的手设知识来自 Track C 因子批的 2023-07..2025-08 评估窗——**与折重叠** ⇒ EXP-019 Calmar 1.14 部分是 fold-informed 设计的产物，非纯 OOS 知识。手设 overlay 系列（EXP-016..019）的可信度整体下调一级，FRESH 仲裁地位升级为必要非充分
  3. **vol-split 是真实信息**（RW1 中位 33.4% vs RW2 24.2%，F2 −32.7 vs −45.8）：2 态 pooling 稀释条件 IC 至阈下（RW2 mean_τ 0.04-0.23），4 态才可检测。regime 条件化方向本身有效
  4. 学到的结构可解释且随时间演化：早期（2023-06 trailing）up-lowvol 态 D1 主导（w 0.77）、crash-lowvol 纯 D1、crash-highvol 空；F4 期 mean_τ 升至 0.34（trailing 已含 2024 崩塌证据）——学习器"迟到地"学会了防护，正是因果性的代价
- **FRESH 首读预登记对比集（零新折使用）**：L1 baseline（收益冠军）/ L1+D1_regime（手设风险冠军，fold-informed 嫌疑）/ RW1_4state（纯因果学习者）——三者在 FRESH 窗（≈2026-11 首读）的相对表现直接检验"手设 overlay 是否过拟合折"
- 累计 N：+2 → **85**

## AUDIT-2026-07-10 · evaluator 有效性审计（IC 0.16）+ 数据能力分级 — **evaluator TRUSTED；IC 非泄漏；phantom breadth 定量；Tier A 裁定**

- 报告：EVALUATOR_VALIDITY_AUDIT_IC016.md + reports/tickflow/data_capability_tier.md；回归锁 tests/test_executable_label_convention.py（2 tests 过）；非选择性诊断，N 不变
- **标签审计**：生产标签实为 **delay-1 executable**（close(t+1+h)/close(t+1)−1，入场不可行行已剔除，scripts/build_executable_labels_dataset.py 有意设计）——1d 匹配 100%、60d 94.7%；同日泄漏通道不存在（corr(ret1,fwd60)=−0.0003）；两个保守向缺陷记录：①~5% 60d 标签建于 2026-07-04 panel 修复前（陈旧日历噪声，非前视）②未复权价标签低估股息（反价值偏置）。v7_label_builder docstring 文档漂移已修
- **IC 0.158 量级校准**（同宇宙/窗/标签单因子）：lowvol20 +0.110 / rev60 +0.089 / size +0.091 / low_price +0.075 ⇒ 250 特征 GBM 0.158 = 常规因子结构非泄漏；**GBM top-decile +4.58% ≈ rev60 单因子 +4.51%（模型 decile 级增量≈0）**
- **phantom breadth 定量**（eligible eqw 年化，2023-04..2025-08）：非流动下半 **+25.4%**/流动上半 +11.7%/top20% 流动 **+7.4%** —— breadth 溢价单调消失于流动性
- **数据能力 Tier A（仅 bar）**：TickFlow L2/分钟全 403（live 探针）；磁盘无任何逐笔/委托/深度数据；qlib 1min 仅 2020-09..2021-06；minute_bars 675 syms 大部分在隔离窗；fundflow_minute 仅 1 日×17 syms。微结构线（Phase 5D/7 高级做T）数据不可行；Tier C 最低采购规格已写入报告

## EXP-024 · 2026-07-10 · 冻结冠军容量研究（诊断，零选择，N 不变）— **机械可执行至 ~100M CNY；经济可信容量 ~10–30M；瓶颈=评估器无非线性冲击模型**

- 命令 `scripts/analysis/exp024_capacity_study.py`；产物 exp024_capacity_study/results.json；469s，RSS 1.94 GiB；书=冻结 L1 + L1+D1_regime（RW1 同 carrier 池/换手，结论可迁移）；AUM 格 {1/10/30/100/300M}（依实测持仓 ADV 23–39M、流动性 rank ~0.10 选定）
- **持仓流动性画像（关键）**：冠军书 97% 书日在宇宙流动性下半，中位 rank **0.10（底 decile）**；10% 参与帽下单名日可交易中位仅 2.7M CNY ⇒ **+36.4% 冠军是微盘非流动策略，恰在 phantom-breadth 溢价段选股**
- 8bps 线（L1 中位）：1M +36.4% / 10M +34.0% / 30M +34.8% / 100M +34.8% / 300M +28.3%（300M 帽强制慢入场反降 worstDD 30.8%——附带平滑）；25bps 线：30M +23.9% / 100M +25.1%。d1_regime 全格稳定 +24~28%、DD 19–22%
- **诚实判读**：微小退化是**线性 8bps + 10%/日参与**假设的产物——底 decile 流动性名以 10% 参与率成交的真实冲击 ≫25bps。故：①参与帽机械可行性证实（订单可跨日建仓，~10 日持有期吸收 2–3 日建仓）②25bps 敏感线 −10pp 中位 ③**可辩护容量声明 = 10–30M CNY（≈$1.5–4M）近基线收益；>30M 不可证（评估器缺 √participation 冲击模型 = 容量声明的硬缺口）**。failed 计数随 AUM 降（530→82）= 小 AUM 的最小手数舍入伪影，非容量信号
- 对 Phase 4 问题"edge 是否经济真实"：**小规模真实**（25bps 生还、入场过滤、参与帽下成立）；**机构规模未证且当前不可证**。下一评估器能力票（若立项）：√冲击模型 + 成交量分布执行

## TICKFLOW-INTEGRATION-2026-07-12 · 整合审计 + 能力清单 + volume/amount 回归锁（非选择性工程票，N 不变）

- **审计结论：现有集成已是单一连贯架构**（TickflowProvider SDK 适配器 fail-loud + batch→逐标的回退 + adjust= qfq；router 日/分钟优先级已挂 tickflow；探针脚本；前向 depth 采集器已备但被 403 阻塞）——按治理规则**不重建**，只补缺口
- **OpenAPI 实取核对**（api.tickflow.org/openapi.json，3.1.0）：19 paths/21 ops 与基线清单**零漂移**；Kline/Quote schema 均强制 volume+amount；财务端点过滤键=period_end（PIT 风险确认：不得当发布时间用）
- **2026-07-12 重探**（scripts/probe_tickflow_capabilities.py 扩展）：权限与 2026-06-24 一致（11→12 OK：新探 universes.batch=OK；14→15 FORBIDDEN）；**新发现：WebSocket quotes+depth = 独立付费加购**（"当前套餐不支持 WebSocket"）→ §4.7 实时流两通道全关，实时快照只能走 REST 批量轮询
- **新产物**：reports/data/tickflow_capability_manifest.json（机器可读，25 ops，10 SUPPORTED/15 UNAUTHORIZED，逐 op：权限证据/快照 vs 历史语义/PIT 适用性/实现位置/分类标签）+ reports/tickflow/factor_capability_matrix.csv（CICC 基本面/低频价量/高频三族 20 行，含 BLOCKED_BY_DATA 诚实标注：换手率/自由流通市值因子缺 shares 端点、分析师预期无源、Tier B/C 微结构全阻塞）
- **volume/amount 端到端核查：无丢失**（历史 P0 已修：adjusted_prices 静默未复权、qfq/raw 刻度混用）——silver 面板活跃行 100% 非空、隐含 VWAP/close 中位 1.001（股数/CNY 单位正确）、gold 数据集两列在册；**回归锁 tests/test_tickflow_volume_amount.py（6 tests：归一化保值/缺列保 NaN 不造 0/窗口过滤/权限分类器/面板单位漂移守卫/gold schema）**
- **财务数据来源澄清（重要历史事实）**：盘上 silver/fundamentals + tickflow_fin_quarterly 为**早期财务权限尚在（≤2026-05）时拉取的存量**（announce_date 在册，EXP-020 PIT 审计过）；当前刷新 403 → 增量刷新路径 = akshare/tushare（已有 provider）
- **遗留限制（如实）**：分钟/深度/财务/WS/批量K = 采购决策项（missing_permissions.md P1-P3 优先级不变）；instrument master 原始 ext payload 未单独物化（sector_map 为投影，够用）；quotes 前向采集无 bronze 原始层（快照仅供 live 路径，不入回测）

## EXP-025 · 2026-07-13 · 有据价量因子批次 3（H-025，N=13 先验，fu_20260713 任务）— **DONE / 6 accept · 6 reject · 1 discard；全部判定由先验门直接给出**

- 预注册：H-025 先写入 registry（含 13 个冻结 DSL 公式、方向、全部门槛、新颖性门 0.85、中换手 track 规则）后才执行；preregistration.json 同步存档（runtime/reports/full_universe/fu_20260713/）。诚实注记：registry 追加发生在跑前（文件时间戳可证），git commit 在同 session 跑后合并提交——与 H-023 的"先 commit 后跑"相比是流程弱化，已如实记录。
- 命令 `AI_quant_venv/bin/python3 scripts/analysis/factor_batch3_pv.py`；236s，峰 RSS 3.21 GiB，CPU-only，零 GPU，零 variant-C，零隔离/FRESH 接触（loader 断言）；新磁盘 <1 MB。Stage A 静态验证 = tests/research/test_factor_batch3.py 6 tests 全过（no-lookahead/finite/columns/dup-expr/门槛扩展/batch-1 向后兼容）；tests/test_v7_factor_expr.py 8 过（DSL 回归）。
- **共享 scorer 扩展**（dual_track_factor_batch.score_factors，向后兼容默认值，回归测试锁定）：turnover_caps 按类、max_ref_corr 新颖性门、cost_decay_classes 中换手成本衰减门；REF 集扩至 5（+rev60、+pv_ret_corr 既有 survivor 族代理）。
- **结果表（窗 2023-07-03..2025-08-29，h10 主）**：
  | 因子 | IC10 | ICIR10 | turn | F2crash | LS@25 | refcorr | 判定 |
  |---|---|---|---|---|---|---|---|
  | M3_pv_corr_neg_20 | +0.077 | **0.75** | 0.134 | **+0.110** | +0.985bp | 0.31 | **accept** |
  | M4_volume_quiet_5_60 | +0.072 | 0.68 | 0.123 | +0.047 | +0.958bp | 0.44 | **accept** |
  | M7_vov_neg_20 | +0.069 | 0.39 | 0.084 | +0.074 | +0.533bp | 0.83 | **accept**（贴近新颖门） |
  | M10_vol_cv_neg_20 | +0.059 | **0.76** | 0.121 | +0.044 | +0.672bp | 0.47 | **accept** |
  | M12_cgo_vwap60_neg | +0.080 | 0.53 | 0.090 | **+0.117** | **+1.118bp** | 0.66 | **accept**（approximation 标注保持） |
  | D6R_vol_compression_regate | +0.049 | 0.48 | 0.329 | +0.009 | +0.632bp（衰减 8%） | 0.24 | **accept**（中换手 track，batch-1 遗留 TODO 兑现） |
  | M1_max_ret_neg_20 | +0.084 | 0.50 | 0.083 | +0.084 | +0.721bp | **0.859** | reject（新颖门——与已物化 D1 低波族冗余，门起效的设计目的） |
  | M8_semivol_neg_20 | +0.052 | 0.22 | 0.079 | +0.056 | +0.194bp | **0.859** | reject（同上） |
  | M2_skew_neg_20 | +0.044 | 0.43 | **0.165** | +0.058 | +0.506bp | 0.56 | reject（换手门） |
  | M9_liq_shock_neg_20 | +0.050 | 0.53 | **0.512** | +0.027 | +0.518bp | 0.25 | reject（换手门） |
  | M5_clv_20 | **−0.012** | −0.09 | — | −0.032 | −0.560bp | 0.51 | reject（先验方向判错，照纪律不翻符号：A股高收盘位置=追高=反转牺牲品） |
  | M6_overnight_neg_20 | **−0.012** | −0.14 | — | +0.001 | −0.040bp | 0.21 | reject（隔夜负溢价假设在本宇宙/窗不成立） |
  | M11_fip_20 | +0.000 | 0.00 | — | — | −0.004bp | 0.08 | discard（FIP 不迁移到 A 股弱动量环境，IC≈0） |
- **科学解读（诚实旗标全带）**：
  1. 6 个 accept 的 IC 量级（0.049–0.080）落在本宇宙已知单因子带内（lowvol 0.110 / rev60 0.089，见 IC016 审计）——**筛选级证据，非书级收益声明**；phantom-breadth 警告适用（筛选宇宙含不可交易微盘，capacity_rmb 列 0.06–0.15 亿元量级）。
  2. 最强轮廓 = M3 量价背离（ICIR 0.75 + 单调性 1.0 + crash +0.11 + 新颖 0.31）与 M12 CGO 近似（成本后 LS 最高 + crash 最佳 +0.117；但其本质含 60d 反转-to-VWAP 成分，refcorr 0.66 如实在册）。
  3. 新颖性门首战履职：M1 MAX 效应各门全过却被 0.859 拦下——证明"再多一个波动族因子"确实是库里已有信息（若无此门，本批会虚报 8 个 survivor）。
  4. 方向纪律成本 = M5/M6 两票（若允许事后翻符号会"变成" survivor——正是 batch-1 判例要防的容量陷阱路径）。
- **处置（预注册先验，跑后未改）**：6 survivor **不物化进生产、不做书级集成、不触冻结冠军三元组**（19e05f4）；记入 FACTOR_CANDIDATE_LEDGER_batch3.csv + factor_gap_matrix，排队 **post-FRESH 下一代 carrier/模型**候选池。最高信任标签 = `candidate_research_only_not_fresh_holdout_validated`。
- 累计 N：因子筛选族 7+7+13=**27**；全库 85 → **98**。

## EXP-026 · 2026-07-13 · 统一因子整合 + CPU 增量消融（H-026，N=4 先验，fu_20260713_h026）— **DONE / GPU_NO_GO（门控模型下全组不过）；关键诊断发现：survivor 信息真实但对非线性基座冗余、对线性模型有超门增量**

- 预注册 commit **f2931d7**（先注册先提交后跑，修复 EXP-025 流程弱点）；产物 runtime/reports/full_universe/fu_20260713_h026/*；累计 N 98 → **102**（消融族 4+2+4=10）。全程 CPU、零隔离/FRESH 接触（断言）、Track A 标签 fixed_cohort_searched_validation。
- **C1 统一注册表**（factor_master_registry.{parquet,csv}，156 行）：生产 judgment schema 联合 **127 特征**（short 22/mid 22/long 90，含 18 synth/llm）+ 池 7（D1+6 个 H-025）+ RC7 复合 + conditional 5 + 历史 reject 审计 16；**复议=0**（无一满足四类失效条件，逐行理由在册）；exact duplicate=0。
- **C2 exec 标签重评**（delay-1 executable 自建，t+1 涨停/停牌入场剔除；原 H-025 同日指标保留）：**7/7 survivor 在可执行口径下成立**——M12 execIC20 +0.087/LS25 +1.87bp/d/crash +0.141；M7 +0.074；D1 +0.081；**RC7 复合最强 execIC20 +0.096/ICIR 0.65/crash +0.131**（分散化生效，vs 成员相关 max 0.728）。筛选信号非同日入场假象。
- **C3 去冗余**：池内互 |ρ| max 0.826 < 0.90 ⇒ 0 集群剪枝，M3=全 7（如实记录，不造假试验）。
- **Phase D 消融**（LightGBM=门控模型，参数逐项同 EXP-022；3 purged expanding 折，embargo 62 交易日；label=gold exec forward_return_20d 逐日 rank；tradable 宇宙 2.0M 行；376s，峰 RSS 34.6 GiB）：
  | 组 | ΔIC 逐折 | 中位 ΔIC | Δ 顶十分位中位 | 门 A/B |
  |---|---|---|---|---|
  | M1 (+D1) | −0.0005/−0.0018/+0.0006 | **−0.0005** | −0.0002 | ✗/✗ |
  | M2 (+6) | **+0.0051**/−0.0011/+0.0019 | +0.0019 | −0.0003 | ✗/✗ |
  | M3 (+7) | +0.0013/+0.0001/−0.0007 | +0.0001 | −0.0006 | ✗/✗ |
  | M4 (+RC7) | +0.0022/+0.0035/+0.0007（**3/3 正**） | +0.0022 | +0.0008 | ✗/✗ |
  M12 全 3 折进 top-15 importance（F3 加 M7）——模型**使用**新列但净增量 < 门（+0.005）。**判定：GPU_NO_GO，Phase E 不进入，严格回测 0 次**（strict_backtest_leaderboard.csv 存根+理由）。
- **Ridge 诊断（预注册 report-only，不参与门判定）**：M2/M3 中位 ΔIC **+0.0058（3/3 折正，数值超 +0.005 门）**vs GBM +0.0019；M1≈0；M4 +0.0006。**科学解读：survivor 信息真实存在，但相对 250 特征基座是"非线性可重构"的——GBM 能从既有库自行合成，线性模型不能。门控模型=LGBM 是跑前锁定的，ridge 不得翻案（拒绝事后换门）。**
- **发现汇总**：① 特征收敛结论第三次复制（EXP-021 估值/EXP-022 基本面/本票价量 survivor）；② 增量呈 regime 集中性：M2 唯一折级通过 = F1（2022 熊市，+0.0051），F2（2023 修复）为负——与 batch-2/EXP-017 "conditional value" 模式一致，支持 conditional_reserve 处置而非无条件模型输入；③ M3(全7)<M2(6)<M4(复合)：相关原始列稀释，复合是更稳的递送载体；④ **线性层假设**（入 IDEA_QUEUE，不在本票跑）：池的正当出路可能是 carrier 的线性 rank-blend 层（repo 书级正是线性 blend）而非 GBM 特征空间——书级集成依 EXP-023 教训推迟至 post-FRESH。
- **Track B**（universe_repair_audit.md）：INCOMPLETE_BY_DESIGN——修复需上市/退市主表（tushare stock_basic L/D/P）+ ~1,500 新股 TickFlow 回填（2–6h 网络）+ cohort 外退市股探测；精确命令/新脚本规格/三风险（新股 phantom breadth 加重、benchmark 变、旧数字不迁移）在册。完成前一切"全宇宙"表述 = fixed_cohort。
- **最终决定：REJECT_INCREMENTAL_FACTOR_POOL**（本周期，GBM 特征空间用途）；7 survivor + RC7 维持 `candidate_research_only_not_fresh_holdout_validated`，处置不变（post-FRESH 下一代 + 线性层假设排队）。资源合计：C1-C3 117s/2.7G + Phase D 376s/34.6G + ridge 130s/32.6G，全部 CPU，新磁盘 ~340MB（new_factor_panel 缓存，可清）。

## EXP-027 · 2026-07-13 · 线性残差 alpha + LTR + 替代表格模型基准（H-027，13/15 trials 执行，fu_20260713_h027）— **DONE / 全部 13 候选不过门 ⇒ REJECT_ALL_ALTERNATIVE_MODELS；核心发现：H-026 线性增量在正确交叉拟合下反转（残差 sleeve 学到反基线赌注）**

- 预注册 commit **4ca88e2**（先注册先提交后跑）；产物 runtime/reports/full_universe/fu_20260713_h027/*（OOF 预测全持久化）；E2/E3 条件 blend 因组件全败**未跑**（不造假试验）⇒ 实际 +13，累计 N 102 → **115**。全程禁窗零接触（断言）；Track A `fixed_cohort_searched_validation`。
- **两处如实注记**：① B0 重生成与 EXP-026 M0 有行序级差异（F1 IC 0.1126 vs 0.1140；LGBM bagging 对行序敏感）——H-027 内部全部配对比较对同一 B0，一致性不受影响；② X0/X1 首跑因 xgboost 3.2 API 误用（qid_eval_set→eval_qid）失败，修复后 stage1b 重跑（代码缺陷修复，非新试验）。
- **结果矩阵（vs B0 逐折 IC 0.1126/0.1778/0.1294；门=8 项 AND，全体不过）**：
  | 候选 | 中位 ΔIC | 逐折 ΔIC | 要点 |
  |---|---|---|---|
  | L1/L2 残差 ×λ{.1,.2,.3} | −0.002…−0.007（单调恶化） | 全负 | **残差预测本身 IC = −0.09/−0.15/−0.09（全折负）**：交叉拟合残差目标下，7 池因子学到的是"反基线"（预测均值回归），非正交 alpha；Ridge≡ElasticNet（差 <0.0002），非正则化特异 |
  | C1 CatBoost LambdaMart M3 | **+0.0003** | +0.0027/+0.0003/−0.0249 | **经济门 3/3 全过**：top-decile 换手比 **0.76**（−24%），costadj25 中位 +0.00017/日 vs B0 −0.0001；但 F3 IC 塌 −0.025、pooled t=−3.86 ⇒ g1/g3 拒。唯一结构性有趣候选 |
  | LG1 rank_xendcg M0 | −0.075 | 全负（F1 0.038 vs 0.113） | 排序损失远逊逐日 rank 回归目标 |
  | X0/X1 XGB rank:ndcg | −0.094/−0.088 | 全负 | 固定 topk-8-pair 配置严重欠拟合（117s/6 fits=NDCG@100 早停即停）；照预注册不重调 |
  | T0/T1 TabM（默认架构,k=32,VRAM 12.2G） | −0.013/−0.011 | 全负 | 深度表格低于树基线 1.1–1.3pp；T1>T0 微幅（池对 NN 有点用=线性可提取性一致）|
  | R1 RealMLP-TD（VRAM ≤3.1G） | −0.013 | −0.013/**+0.005**/−0.017 | 唯一单折胜 B0（F2）；换手 ~0.20 恒低；中位仍远不过门 |
- **七问定答（任务书 §8）**：①H-026 Ridge 增量**不生还**——它是"线性 vs 线性"的对比产物，对 GBM 基线做残差正确交叉拟合后反转为负；②与正则化无关（L1≡L2）；③排序对齐损失**未**胜过回归目标（xendcg/rank:ndcg 大败；LambdaMart IC 平但换手−24%）；④TabM 仅达树基线之下，无证据替代 FT/树（与 FT sleeve 不同标签/宇宙不直接可比）；⑤无候选达严格回测（0 次，按门规则）；⑥全场唯一改善（C1 经济门）来自**更低换手**而非预测质量；⑦GBM-输入路线与残差 sleeve 路线**关闭**（三次复制+一次交叉拟合证伪）——post-FRESH 剩余正当路径：(a) LambdaMart 型 top-list 稳定化作为**书层**换手削减机制（IDEA_QUEUE #14 新增），(b) RC7/M12 作 carrier **线性 blend 组件**（IDEA_QUEUE #13 修订：绝不可作 GBM 残差）
- 资源：stage1 873s/35.4G + stage1b 117s/33.0G + stage2 536s/33.4G RSS、VRAM 峰 12.22G（≤20 限）、OOM 0、合计 ~25min 计算；OOF+IC 存档磁盘 ~0.4GB（≤2GB 限）。
- **决定：REJECT_ALL_ALTERNATIVE_MODELS**；严格回测 0；冻结 FRESH 三候选零变更；全部结果 `searched_validation` / `candidate_research_only_not_fresh_holdout_validated`。

## EXP-028 · 2026-07-13 · 冻结策略定稿基础设施票（H-028，非选择性，N 不变=115）— **DONE / 基础设施决定：NOT_READY_REPRODUCIBILITY（前向打分保真 0.846 < 0.99）；次阻塞 INCOMPLETE_HISTORICAL_UNIVERSE；冻结书数值复现 PASS；容量声明大幅收紧**

- 预注册 commit **d444872**（§8 终选规则 configs/preregistered_evals.json 在读任何 FRESH 表现前写定提交）。全程零候选选择、零调参、零 FRESH 表现读取。
- **冻结候选清单**：runtime/reports/h028/frozen_candidate_manifest.json（S0-S4 全参数 + sleeve 预测 sha256 bb712c34/5e74683e/5a11a38f + panel sha b6508f4d + exp023 结果 hash 31d3a5b3）。
- **数值复现（Track C 内嵌，fail-closed 门）**：S2 中位 +36.37% vs 冻结参考 +36.4%（差 3bp）✓；S3 +25.32% vs +25.3%（差 2bp）✓ —— 冻结书经修正 sim 全链路重建**数值复现通过**。
- **关键负发现 1（决定性）：v8.9 前向推理保真探针 FAIL** —— forward_daily_inference --run-dir retrain_plus7 重算 vs 训练期 composite 逐日 spearman **均值 0.846 / 最低 0.821**（要求 ≥0.99）。含义：FRESH 窗（预测止于 2026-05-07 之后）的候选打分**现在无法忠实生成**——每日盲跑与批式读时打分同被阻塞。根因假设在 forward_fidelity_certificate.json（rank 宇宙口径/akshare idx 现值 vs 数据集存值/残余因子漂移）。**P6-v89 移植修复 = FRESH 首读的关键路径**。
- **事故（如实）：探针 validate 窗落入隔离窗**（2026-04-23..05-07）——脚本 --validate 无视 --end 且无 P4 守卫（守卫缺口）。已登记 runtime/state/holdout_access_log.jsonl；所读 rank-IC 判废弃永不引用；守卫已补（validate 尊重 --end + 隔离断言 + 环境变量例外通道留痕）。保真结论（0.846）保留——其为可复现性诊断非表现读数。
- **关键负发现 2：固定 cohort 从未包含科创板与北交所**（Track A 主表实测：STAR 0/610、BSE 0/327；另缺 ChiNext 571/SH 主板 230/SZ 主板 146；listed 覆盖率 66%，post-2020H2 缺 1,769/1,870）。"等权全A" benchmark 实为"等权沪深主板+创业板 pre-2020H2 cohort"。主表 5,888 行已建（akshare 双源，358 退市），回填未执行 ⇒ **INCOMPLETE_HISTORICAL_UNIVERSE**（命令/风险在 track_a/universe_quality_report.md + survivorship_bias_report.md）。
- **Track B 交付：√冲击模型**（src/quantagent/backtest/impact_model.py，η=1.0 base/2.0 stressed **在观察任何候选结果前冻结于 prereg**；analysis-layer opt-in 不动可信评测器默认；9/9 单元测试过含零量/低ADV/缺波动/超参与帽/部分成交）——IDEA_QUEUE #11 兑现，EXP-024 声明的评估器硬缺口关闭。
- **Track C 非选择性审计**（387s，RSS 2.0G，40 sim + 8 overlay，无赢家宣布）：
  | 书 | 1M 8bps→sqrt_base→stressed | 30M 同链 |
  |---|---|---|
  | S2 L1 | +36.4% → **+30.8%** → +25.4% | +34.8% → **+9.0%** → **−11.9%** |
  | S3 L1+D1 | +25.3% → +21.0% → +16.7% | +24.0% → **+0.4%** → **−18.6%** |
  **容量声明修订（本审计最重要经济产出）**：EXP-024 "10–30M 可辩护" 收紧为 **"~1–10M 舒适；30M 在 η=1 √冲击下不可辩护（stressed 为负）"**。15bps 全格与 10M 线性格亦在册（historical_strict_metrics.csv）。S4 = EXP-023 在册 + 转移论证；S1 = SEARCH 窗在册（不跨 H-008 折）——覆盖方式如实记录。
- **Track D 交付：盲化前向骨架**（runtime/paper/fresh_blind/ 全树 + SHA-256 哈希链 ledger（验证 VALID）+ Fernet 加密表现 + 运营健康-only 状态器 + **提前解盲拒绝（exit 2，尝试本身入账）**；daily runner 烟测：对 FIDELITY_CERT_FAILED 正确 fail-closed 阻塞下游）。cron 行已文档化未安装（打分步 PENDING 时安装无意义）。
- **§7 首读资格（权威日期）**：**2026-11-11** = 第 120 个 FRESH 交易日（面板真实日历 32 天 + akshare 交易所日历 88 天，程序化计算，fresh_first_read_eligibility.json）。
- **基础设施决定：NOT_READY_REPRODUCIBILITY**（主）；NOT_READY_UNIVERSE（次，显式在册）。执行模型 = READY（Track B 完成）；冻结书复现 = PASS。**FRESH 首读关键路径 = P6-v89 保真修复（根因清单在 certificate）→ 保真 ≥0.99 认证 → 盲跑/批式打分解锁**。修复窗口充裕（117 日历日）。
- 改动文件：impact_model.py + tests、exp028_track_c.py、build_security_master_h028.py、fresh_blind_daily.py、fresh_blind_status.py、forward_daily_inference.py（守卫补丁）、configs/preregistered_evals.json、runtime/reports/h028/*、runtime/paper/fresh_blind/*。资源峰：RSS 35.4G（探针）/2.0G（Track C）；网络 = akshare 主表 ~2min + 探针 idx 特征；磁盘 +~50MB。

## EXP-029 · 2026-07-14 · v8.9 前向推理保真修复（H-029，纯 lineage 修复，非选择性，N 不变=115）— **DONE / FORWARD_FIDELITY_PASS（composite 0.99903 ≥0.99）；根因 = 七个 "+7" llm_* 因子整列静默 NaN（定义文件指错代）；2026-11-11 首读维持有效**

- 预注册 commit **1b47c3d**（黄金窗/层分解/修复规则/0.99 门先验冻结）；全程读数 ≤2025-08-29 断言，零标签零表现读取。
- **层分解定位（教科书式）**：L3a 推理层 = **1.0000 全 sleeve**（checkpoint/rank 归一化/blend 全部零缺陷）⇒ 失真在特征层。V1/V2/V3 判别：非群体（V1 不变）、额外行无害（V2≈1.0）、**NaN 掩码对齐即痊愈（V3 short 1.0000）**。warmup 420→1250 输出逐位不变（排除窗口预热）。
- **根因**：fwd-only NaN 1,515,400 cell = **恰好 7 列整列** = v8.9 "+7" 的 llm_* 因子（short 5/22、mid 2/22、long 0/90——精确解释 sleeve 保真 0.93/0.91/0.997 分布）。`forward_daily_inference.py` 只读 v8.7 时代 `eval_v87/accepted_definitions.json`；llm_* 定义在 `v89_closed_loop/pooled_eval_clean/accepted_definitions.json`。FT missing-mask embedding 将整列 NaN 变为系统性错误 token——**值漂移几乎无关（L1 绝大多数列 ≥0.998），缺失掩码就是一切**。
- **修复（只恢复冻结语义）**：synth/llm 从两个定义文件合并计算（去重）；附带 `--sleeve-scores-output`（S2-S4 需每 sleeve 分数）。零模型/因子/宇宙/组合变更。
- **证书（修复后，双跑）**：composite 日中位 **0.99903** / 最低 0.99871；sleeve 中位 0.99786/0.99801/0.99695（全 ≥0.99）；top-10 重合 0.242→**0.816**、top-50 0.354→0.885；**确定性重跑差 = 0.0**；64/64 日无缺；schema hash 全对齐（artifact_lineage.json）；隔离零访问。→ runtime/reports/h028/forward_fidelity_certificate.json（passes=true，取代 07-13 失败版）+ runtime/reports/h029/{forward_fidelity_report.md, layer_comparison.csv, daily_score_fidelity.csv, topk_overlap.csv, stage2_summary.json, stage3_results.json, stage3b_population_tests.json, artifact_lineage.json, reproduction_environment.lock}。
- **残留（如实）**：alpha045/gtja032/gtja036 值级漂移（构建后向量化重构类；仅 long sleeve，其 0.9969 仍过门）**未修**——若未来重建数据集必须复核；gold-only NaN 577 cell = 构建时代数据洞（面板已修复），对未来日期无影响。
- **对总线的意义**：H-028 的 NOT_READY_REPRODUCIBILITY 主阻塞**解除**；每日盲跑与批式读时打分解锁；**2026-11-11 FRESH 首读维持有效**（冻结时钟不变）。PASS 后动作（7 交易日运营影子测试 → cron 安装）随即启动，影子测试完成本质上需 7 个交易日墙钟。剩余次阻塞 = Track A 宇宙回填（独立数据票）。
- 资源：3× 特征重算 + 12× GPU sleeve 推理 ≈ 共 ~25min 计算；RSS ≤8G；VRAM «20G；新磁盘 ~700MB（fwd 缓存，可清）。

## INC-P1 · 2026-07-21 · 前向面板摄入分区内错采盘中未完成日线（partial intraday bar）— **已发现·已修复·已补救；无污染流入任何选择决策**

- **事实**：catchup 窗口末端取 `today`，而 TickFlow 在**盘中即返回当日未完成日线**。2026-07-21 的 catch-up 于 12:42 JST（11:42 CST，盘中）启动、20:14 完成，导致早批抓取的 symbol 落入**部分成交量快照**。实测：000001.SZ 面板量 124,327,200 vs 收盘终值 175,511,300（比 **0.708**，close 10.87 vs 10.84）；000002.SZ 比 0.699。估算约 1,800/3,487 行受染。
- **为何既有守卫全部失效（重要教训）**：①覆盖率守卫看不见——07-21 覆盖 3,487 = 07-20 同值，100%；②聚合成交量看不见——07-21 聚合 1.025×近期中位（真实应更高，部分bar把高量日压成"正常"）；③日频量比分布看不见——0.708 的部分bar落在正常日间波动区间内，直方图单峰无低位簇（我的第一次分布检验因此给出**假阴性**）。**唯一可靠检测 = 收盘后对少量 symbol 直接重取比对**（本次即由此确证）。
- **根因修复（防在源头）**：`catchup_panel_chunked.py` 增加**可用性钳制**——窗口末端永不超过"已发布收盘"（CST 15:30 规则），跑前实测：11:42 CST 情形下 last_available=07-20，本次事故不会发生。
- **守卫升级**：`coverage_guard.sh` 增加**值级 partial-bar 探针**（收盘后重取 6 个 symbol，量比 <0.95 即判定该日为部分日 → 备份后丢弃 → 重打分+重跑 runner）。覆盖率检查保留为第二道。
- **补救**：3,487 行 07-21 已丢弃（备份 `market_panel.pre_partial_drop_20260721_202035.parquet`），panel_max 回到 07-20（全覆盖）；rescore + runner 在受染面板上产出的当日 artifact 已作废并重跑（tmux `remediate`）。07-21 数据不丢失——次日 06:00 supervisor 在收盘后窗口干净重取。
- **纪律边界（关键）**：受染数据**仅**进入前向盲化影子测试的运营 artifact，**未**触及任何选择/调参/回测/FRESH 读数；冻结候选定义与 2026-11-11 首读时钟均不受影响。ledger 中受染那次 daily_run 记录保留（append-only），本条为其更正记录。
- **附带发现**：TickFlow 限速实测 **10 请求/分钟** ⇒ 全宇宙单遍 ≈6 小时（非 3 小时）。日更节奏据此确认为"次日晨取前一交易日收盘"的 T-1 模式（与 delay-1 执行假设一致），supervisor 的 MAX_ITERS=8 足够覆盖。

## H-031 · 2026-07-23 · VNext 集成 / 影子证书闭合 / 全宇宙数据就绪（**运营+数据票，非研究——零 alpha 研究/模型选择/因子挖掘/回测排名/表现解盲**）

- **Track I（分支血缘）**：H-030 四提交（6d23735/e42e478/5a10b5c/c63ee06）**已线性合入 main 且在 origin/main（可远程恢复）**；VNext + DataManager 工作叠加其上（177 提交），**非分叉**。重叠文件仅 1（tests/test_h030_operational_gates.py，被 35229a8 CI 提交**加强**非削弱——加了 fixture 化 supersession 覆盖）。三个 H-030 后端脚本与 H-030 blob **逐字节相同**。预期冲突区 = **0**；真实"集成"缺口 = 架构（脚本未注册为受治理命令、无 VNext 面）。产物：runtime/reports/h031/{branch_lineage.json, integration_plan.md}。集成分支 `agent/h031-vnext-integration`。
- **Track F（影子闭合）**：从 append-only ledger 重建权威影子注册表（非文件名），硬化 validator（新增：解密/提前解盲全局关卡、schema-hash 跨日稳定关卡、partial-intraday-bar 显式原因、accumulating 状态器 + 下一预期有效日）。**判定 = SHADOW_TEST_ACCUMULATING，2/7 有效日**（2026-07-21、2026-07-22）；排除 07-15/16（全失败）、07-17/20（data_status=FAILED，T-1 top-up backlog）。**未提前签证书**（正确）。13/13 gate 测试通过。
- **Track S4（批量重放保全）**：重跑 s4_batch_replay.py，**S4_BATCH_REPLAY_READY 复认**（exact/deterministic/archived 全真，26 cutoff、0 mismatch）；冻结学习器与存储 trace 哈希**未变**；唯一 delta = 前向归档追加增长（sleeve_scores 3.21→3.27MB、panel 502.36→502.43MB，benign，不影响 pre-quarantine 重放）。产物：runtime/reports/h031/s4_reverification.json。
- **Track U0（全宇宙数据就绪）**：新建三脚本（u0_provider_coverage/u0_build_security_master/u0_audit）+ 运行 assemble 合并 157 staged。**决定 = FULL_UNIVERSE_DATA_NOT_READY_COVERAGE**（integration PASS / provider PASS / coverage FAIL / pit FAIL）。覆盖 4,028/5,888；STAR(613)+BSE(327) **零覆盖**（NOT_PROBED 未回填，非 provider 无能）；1,860 BLOCKED_BY_DATA；PIT 字段 ST/停牌/退市日/公司行动 = BLOCKED_BY_DATA（磁盘无 PIT 源，**未伪造**）。产物：runtime/data/u0/{provider_coverage_matrix.parquet+csv(26 列), historical_security_master.parquet, pit_field_availability.json, full_universe_readiness_certificate.json+report.md}。
- **受治理命令**：JobRunner allowlist 新增 7（validate-shadow-days/certify-s4-batch-replay/build-u0-security-master/report-u0-provider-coverage/assemble-u0-full-universe/audit-u0-full-universe/backfill-u0-market-panel）——typed schema、Runtime-only 输出、backfill 显式 --allow-network fail-closed、无自由 shell 字段、fixed_args 子命令支持。
- **VNext 面**：新增 `/governance` 只读页（影子有效日/Track-F 健康/保真哈希/S4 就绪/U0 覆盖+PIT 关卡/缺席板块/血缘/受治理命令），复用 shell + semantic token + WorkbenchHeader/MetricStrip；"全宇宙训练"控制**保持禁用直至 FULL_UNIVERSE_DATA_READY**；后端 GovernanceService 存在性/关卡级字段 + **表现非披露断言（word-boundary，防 "unavailable"→"nav" 假阳）**。
- **测试**：backend 97 通过（quant_ui + h030 13 + h031 governed 26 + u0 artifacts 6）；frontend 36 通过（含 governance 5：禁用门/无 shell 字段/无表现泄漏/不可用态/主题）；tsc --noEmit 干净；vite build 成功（governance chunk 产出）；compileall OK。
- **H-032 预注册草案（未武装）**：runtime/reports/h031/full_universe_training_preregistration_draft.md，候选集恰四（U-B0/U-M0/U-M1/U-M2），**不重开模型园/因子搜索，不复用当前 Track-F FRESH 期**；下一代盲测时钟仅在 U0 就绪+历史验证+候选冻结后启动。
- 资源：RSS ≤3.8G（S4 重放/assemble）；无 GPU；新磁盘 ~0.3MB（u0 matrix/master）+ assemble 重写现有 panel（净增≈0）；网络 = 0（未跑 backfill fetch）。改动文件：scripts/{shadow_day_registry,u0_full_universe_backfill,u0_provider_coverage,u0_build_security_master,u0_audit}.py、services/quant_api/services/{jobs,governance,container}.py、services/quant_api/routes/api.py、apps/quant-ui/src/vnext/governance/*、modules.ts、WorkspaceRoutes.tsx、main.tsx、governance.css、tests/{quant_ui/test_h031_governed,test_h031_u0_artifacts}.py + GovernancePage.test.tsx、runtime/reports/h031/*、runtime/data/u0/*。

## H-032A · 2026-07-23 · 基于 main 的 U0 覆盖与 PIT 就绪闭合（**数据+运营票，非训练**；分支 agent/h032a-u0-readiness，从最新 main 切）

- **主线血缘核验**：H-031 提交 a9e8260 经 PR #19（cd9bcb9）合入，main==origin/main==cd9bcb9；a9e8260 从 main 与 origin/main **均可达**（非 squash）；8 项能力（governed 命令/GovernanceService/2 路由/影子 validator/S4 certifier/U0 master+coverage+assemble+audit）文件与测试等价核验通过（45 测试）。未搜索/恢复/重并旧分支。
- **Track F 连续性**：从 append-only ledger 重建权威影子注册表；**新增 2026-07-23 为第 3 个有效日 → 3/7，SHADOW_TEST_ACCUMULATING**（未提前签证书）；未把失败历史日转成有效日；下一预期有效日 2026-07-24。
- **Track S4**：冻结学习器/certifier/trace 三哈希全长比对**未变** ⇒ 按规则**不重跑**，S4_BATCH_REPLAY_READY 保全。
- **STAR/BSE 代表性探针（§6，26 符号活网探针，rate-limited、yield Track-F、published-close 钳制）**：连通性对照 600000.SH OK。**STAR 8/8 COVERED ⇒ FETCHABLE_NOT_PROBED（纯回填 backlog，非 provider/权限/身份问题）**；**BSE master 920xxx 10/10 COVERED，但已知真实 8xxxxx 代码 0/8 全 EMPTY，且 master 含 0 个 8xxxxx 代码（327 全 920xxx）⇒ BSE 身份完整性 BLOCKED_BY_DATA（无权威代码迁移表，供应商不服务 8xxxxx）**。产物 runtime/data/u0/star_bse_probe_report.json。
- **provider coverage 词汇强化（§5）**：新增 provider_retry_class（OK/FETCHABLE_NOT_PROBED/NO_RELIABLE_HISTORY/NOT_PROBED）+ source_boundary 两列（→28 列）；strict 词汇 EMPTY_PROVIDER_RESPONSE 取代 EMPTY。retry_class 计数：OK 4032 / FETCHABLE_NOT_PROBED 936 / NOT_PROBED 847 / NO_RELIABLE_HISTORY 73（和=5888）。
- **退市生存者偏差（§7）量化**：358 退市（6.1%），226 有行情、**132 无行情、0 有退市日**；退市日/区间 BLOCKED_BY_DATA ⇒ 阻止 READY（除非预注册规则许可有界排除）。
- **PIT 溯源（§8）**：每字段带 available_at/source/source_timestamp/source_hash（可得者）或 BLOCKED_BY_DATA（ST/停牌/退市日/公司行动/代码迁移）；不以现状重构历史、不 default-false。
- **有界后台回填演示（§10）**：governed backfill 加 --priority-boards（STAR/BSE 前置），18min 有界后台运行、yield Track-F、per-symbol 断点，**SIGTERM 优雅取消、锁安全释放、staged 保全**（演示可取消性）；实取回 4 个 STAR 全历史（证明端到端路径），完整板块回填=多夜后台任务。
- **bar-panel 门（§9）**：panel 内容哈希 331c118b…、15,407,050 行、4033 票、2026-07-23 止；重复键/退市后/未发布当日/负价/部分日 全 PASS；**eligible-null-close + suspended-representation FAIL**（绑定 suspension BLOCKED_BY_DATA，全宇宙 panel 缺 is_suspended 旗标）。
- **单一数据决定 = FULL_UNIVERSE_DATA_NOT_READY_COVERAGE**（integration PASS/provider PASS/coverage FAIL/bar_panel FAIL/pit FAIL；training_permitted=False）。新增第 8 governed 命令 probe-u0-star-bse（network 门控）+ priority_boards 参数。UI governance 面扩展（retry 类计数/backlog/生存者偏差/STAR-BSE 探针/回填进度）。
- **测试**：backend 53（h030 13 + h031 governed 34 + u0 artifacts 10，含网络 fail-closed 子进程、priority_boards、bar-panel、生存者、探针词汇）；frontend 36（governance 5 含生存者/探针断言）；tsc 干净；vite build OK；compileall OK；git diff --check 干净。资源：活网探针 ~3min（26 req）+ 有界回填 18min（4 STAR 全历史）；RSS ≤4G；无 GPU；新磁盘 ~数十 MB（4 STAR staged + probe report）。改动文件：scripts/{u0_provider_coverage,u0_build_security_master,u0_audit,u0_full_universe_backfill,u0_star_bse_probe}.py、services/quant_api/services/{jobs,governance}.py、apps/quant-ui/src/vnext/governance/{GovernancePage.tsx,GovernancePage.test.tsx}、tests/{quant_ui/test_h031_governed,test_h031_u0_artifacts}.py。

## H-032B · 2026-07-23 · TickFlow 原生 U0 条数据与 PIT 闭合（**数据+运营票，非训练**；分支 agent/h032b-tickflow-u0-closure，从最新 main）

- **主线核验**：H-032A（1ac7f37）经 PR #21（0a379dd）合入 origin/main，可达；12 项 H-032A 能力（含 8 governed 命令）文件+测试等价核验；从 0a379dd 切分支。
- **§3 TickFlow 能力基准（决定性根因）**：SDK 0.1.22，`api.tickflow.org`，paid。**`klines.get(count=10000)` 一次返回全历史（600000.SH 6352 行/0.4s；跨 Main/ChiNext/STAR/BSE-920 全 OK）；省略 count 恰返回 100 行 = 旧 ~100-bar "server cap" 的真因（缺 count 参数，SDK 默认 100，非服务器截断）**。`klines.batch` = PermissionError（无批量权限）。**实测硬限速 10 req/min**（RateLimitError "请求频率超限 (10/min)"；SDK 静默重试 429 掩盖了首估的 55/min；60/min 是 free-tier 默认）。产物 runtime/reports/h032b/tickflow_capability_{benchmark.json,report.md}。
- **§4 TickFlow 原生回填**：`fetch_full_history` 由 60 页回退循环改为单 `count=10000` 请求 ⇒ **每票 ~6s（10/min 下）vs 旧 ~400s（~64 页）= ~60x 提速**；REQ_INTERVAL 6.5s（10/min 守限）。修 trackf_busy() 假阳（裸子串匹配把监控 grep 当 Track-F → 精确匹配 `<name>.(py|sh)`）；修 priority-boards 尊重显式顺序（BSE 先于 STAR，原按符号字母序把 688<920）。有界后台回填 BSE-first，SIGTERM 优雅取消+锁释放，本会话 staged 54 BSE+24 STAR（全历史，count=10000 路径）。
- **§5/§6 BSE 身份修复（纠正 H-032A 过度分类）**：akshare 权威 BSE 列表 = **329 只全 920xxx、0 个 8xxxxx**；master 327 全在其中（重叠 327，缺 2=920079/920117），**0 个真占位码**。TickFlow instruments.get 识别 920002=万达轴承、830799 返回空 ⇒ **920xxx 是权威当前代码（BSE 已迁移），8xxxxx 是废弃旧码；H-032A "BSE 身份 BLOCKED" 是过度分类**。判定 **BSE_IDENTITY_CURRENT_RESOLVED**；仅老码迁移表 historical_symbol=BLOCKED_BY_DATA（次要，不阻塞条数据/当前身份）。产物 bse_code_mapping.parquet + bse_identity_audit.json。
- **§9 PIT 源审计（活探）**：klines 仅 OHLCV+身份（无 ST/停牌/涨跌停/status 旗标）；instrument.ext 仅当前快照（listing_date/当前 limit/股本，无退市日无区间）；**ex_factors=PermissionError（无除权因子权限）**。分类：ST=ALTERNATIVE_SOURCE_REQUIRED、停牌=TICKFLOW_CURRENT_ONLY、退市=ALTERNATIVE_SOURCE_REQUIRED、涨跌停 regime=TICKFLOW_CURRENT_ONLY、IPO=可派生、公司行动=ALTERNATIVE_SOURCE_REQUIRED。产物 pit_source_audit.json。
- **§8 条数据就绪证书**：4,107 票、BSE 54/STAR 24 现已覆盖、**boards_absent=[]（五板全在列）**、identity PASS、provider PASS、coverage FAIL（backlog）、quality FAIL（null_close/停牌旗标缺）⇒ **U0_BAR_NOT_READY_COVERAGE**。§10 严格 PIT 证书：BSE 身份 RESOLVED、PIT 4 字段 BLOCKED ⇒ **FULL_UNIVERSE_DATA_NOT_READY_PIT**。**§11 训练门 = PIT 决定；未 READY ⇒ 正式训练禁；条数据 READY 仅解锁 smoke（数据集/特征/内存/CLI）**。
- **§14 剩余时长估算（实测 10/min + count=10000）**：剩 ~1,782 票 ÷ 10/min ≈ **~3 小时**有界后台（对比旧分页路径 ~198 小时）。
- **Track F/S4 保全**：影子 3/7 ACCUMULATING（07-23 已计，未提前签证）；S4 冻结学习器哈希未变 ⇒ 不重跑，S4_BATCH_REPLAY_READY 保全。**未改 S1-S4/FRESH 钟/影子注册表/加密表现台账/冻结推理运行时**；未看候选表现。
- **新增 4 governed 命令**（→12 总）：benchmark-tickflow-capability、audit-bse-identity（网络门控）、audit-u0-pit-readiness、report-u0-bar-readiness。VNext governance 面新增 H-032B 分列面板（条 vs 严格 PIT 就绪、TickFlow 基准、BSE 身份、PIT 源审计）。
- **测试**：backend 121（h030 13 + quant_ui 全 + h031 u0 artifacts 10 + h032b 6：两决定分离/基准 count10000/BSE 非占位/PIT 词汇/count-single-request/优先序）；frontend 36（governance 5 含 bar/PIT/BSE 断言）；tsc 干净；vite build OK；compileall OK；git diff --check 干净。资源：活网基准+探针+PIT 探针 ~30 req；有界回填 ~4min×多轮（10/min）；RSS ≤4G；无 GPU；新磁盘 ~数十 MB（BSE/STAR staged + h032b 报告）。改动文件：scripts/{tickflow_capability_benchmark,u0_bse_identity,u0_pit_readiness,u0_bar_readiness,u0_full_universe_backfill}.py、services/quant_api/services/{jobs,governance}.py、apps/quant-ui/src/vnext/governance/{GovernancePage.tsx,GovernancePage.test.tsx}、tests/{quant_ui/test_h031_governed,test_h032b_tickflow_u0}.py。

## H-032C · 2026-07-24 · U0 TickFlow 回填完成与严格 PIT 闭合（**数据+运营票，非训练**；分支 agent/h032c-u0-finalize，从最新 main）

- **主线核验**：H-032B（a1b4178）经 PR #22（9d7a523）合入 origin/main，可达；H-032B 全能力（count=10000/6.5s pacing/BSE 920 身份/两证书/governed backfill/VNext bar-vs-PIT）文件核验通过；从 9d7a523 切分支。
- **Track-F 绝对优先（关键运营约束）**：本会话期间 Track-F **正在跑 catchup_supervisor + catchup_panel_chunked（timeout 10800=3h，会话内一直活跃，1500/3487 staged，正占用共享 TickFlow 10/min 预算）+ coverage_guard**。故所有 TickFlow 作业（回填、entitlement 复测）必须让路且本会话内主要在 yield。**未干预 Track-F、未偷其限速预算、未看候选表现**。
- **§3 TickFlow 回填**：`fetch_full_history` 保持 count=10000 单请求 + 6.5s pacing（10/min）；**未回退旧分页**。链式后台作业（entitlement 复测→回填 fetch --priority-boards BSE,STAR --max-minutes 240，均 yield Track-F、per-symbol 断点、可 SIGTERM 取消、独立锁、published-close 钳制、无重复 worker）已启动并**正确 yield 于活跃 Track-F**；当前 staged 235（54 BSE + 24 STAR）。**剩 ~1,782 FETCHABLE_NOT_PROBED 待 Track-F 空闲后 @10/min ≈ 3h 后台完成（断点可续跑），本会话因 Track-F 占用 TickFlow 未能实时完成——绝对优先所致，非缺陷**。
- **§4 覆盖对账**：master 5888 / TickFlow 覆盖 / BSE 权威 329 / STAR 613 / staged / panel 对账；**2 个缺失近上市 BSE（920079/920117）→ master_supplemental_additions.parquet（权威 provenance，不改冻结 H-028 母表）**；**双身份守卫：master 内 0 个旧 8xxxxx 码 ⇒ 0 dual-identity collision**（旧码仅存于 bse_code_mapping 的 historical_symbol=BLOCKED）；0 拒绝身份（仅加 akshare 权威 BSE 名）。runtime/data/u0/universe_reconciliation.json。
- **§6 TickFlow 权限复测**：governed 脚本 u0_tickflow_entitlement.py（yield Track-F，最多等 50min 否则写 DEFERRED）；已知状态（H-032B 昨测）ex_factors=PermissionError（无除权因子权限）、batch=PermissionError（无批量权限）、限速 10/min；**ex_factors 不可用 ⇒ 公司行动 = ALTERNATIVE_SOURCE_REQUIRED，绝不伪造复权身份**。
- **§7 严格 PIT 元数据溯源（真实闭合）**：新建 u0_pit_metadata.py。**3 字段闭合（带 symbol/effective_start/end/available_at/source/source_timestamp/source_hash 全 provenance）**：price_limit_regimes（7,328 区间行，交易所文档规则确定性派生：主板 10%/ChiNext 2020-08-24 起 20%/STAR 20%/BSE 30%）、ipo_special_limit_intervals（listing_date+规则派生）、**delisting_intervals（akshare SH+SZ 退市名单，367 退市日，此前=0）**。3 字段仍阻塞：st_intervals（无权威批量历史区间源=BLOCKED）、suspension_intervals（无权威区间源；不用 bar-gap 推断=ALTERNATIVE_SOURCE_REQUIRED）、corporate_action_identity（ex_factors 无权限=ALTERNATIVE_SOURCE_REQUIRED）。**历史绝不由当前元数据推断、未知绝不 default-false**。
- **§8 条数据决定**：**U0_BAR_NOT_READY_COVERAGE**（identity+provider PASS、五板全在列、coverage/quality 待回填）。**§10 严格 PIT 决定**：**FULL_UNIVERSE_DATA_NOT_READY_PIT**（阻塞字段 **4→3**：st/suspension/corp-action；delisting 已闭合）。**§11 训练门=严格 PIT；未 READY ⇒ 正式训练禁；条数据仅解锁 smoke**。
- **§13 剩余阻塞与精确源需求**：(a) 回填完成（TickFlow count=10000，Track-F 空闲后 ~3h）；(b) ST 历史区间（需交易所公告/名称变更历史，无 akshare 批量源）；(c) 停牌区间（需交易所停复牌历史）；(d) 公司行动身份（需 TickFlow ex_factors 权限开通 或 akshare 复权因子物化）；(e) 全宇宙 panel 加 is_suspended 旗标以分类 null-close。
- **Track F/S4 保全**：影子未改；S4 冻结哈希未变→不重跑。新增 3 governed 命令（→15 总）：source-u0-pit-metadata、audit-tickflow-entitlement（网络门控）、report-u0-reconciliation。VNext governance 面新增 PIT 闭合/退市日/对账/双身份显示。
- **测试**：backend 132 pass + 1 skip（entitlement 审计 skip=Track-F 后延未跑；h032c 6：delisting 闭合/provenance 列/PIT 反映闭合/双身份守卫/仅加权威/entitlement 契约）；frontend 36（governance 5 含 delisting 367+price_limit 断言）；tsc 干净；vite build OK；compileall OK；git diff --check 干净。资源：akshare PIT 溯源 ~6 req；无 TickFlow 主动占用（让路 Track-F）；RSS ≤4G；无 GPU；新磁盘 ~数 MB（PIT 区间表 + 报告）。改动文件：scripts/{u0_pit_metadata,u0_reconcile_universe,u0_tickflow_entitlement,u0_pit_readiness}.py、services/quant_api/services/{jobs,governance}.py、apps/quant-ui/src/vnext/governance/{GovernancePage.tsx,GovernancePage.test.tsx}、tests/{quant_ui/test_h031_governed,test_h032c_pit_closure}.py。

### H-032C 续跑（continue repair u0，2026-07-24）

- **§3 回填运行**：以 count=10000 单请求路径 + 6.5s（10/min）+ 全优先序（BSE→STAR→ChiNext→SH→SZ）后台启动；**全程正确让路 Track-F**——本会话 Track-F 正跑大规模 catch-up（catchup_supervisor+catchup_panel_chunked，实测 staged 1750/3487、~2.7h 且未完），持绝对优先且独占 TickFlow 10/min 预算，故 U0 回填正确 yield、本会话条覆盖**无法推进**（设计正确行为，非缺陷）。回填为有界后台/断点/可取消/让路作业，Track-F 空闲后自行推进；剩 ~1,784 票 ÷ 10/min ≈ ~3h。
- **§4 补充上市真正接入（修复半成品）**：先前 reconcile 只把 920079/920117 写入 master_supplemental_additions.parquet"留待未来重建"，**无任何消费者**。本续跑加 `load_master()`（backfill fetch+assemble）+ 等价 union（provider_coverage、build_security_master），去重且冻结 master 优先 ⇒ 2 只补充 BSE **真正进入回填 todo（1782→1784）与装配/覆盖矩阵/身份 master（master 5888→5890、BSE 327→329）**，零重复身份。
- **决定复算（含补充）**：BAR=U0_BAR_NOT_READY_COVERAGE（identity+provider PASS、五板全在列、coverage/quality 待回填）；PIT=FULL_UNIVERSE_DATA_NOT_READY_PIT（blocked=st/suspension/corp-action；delisting/IPO/price-limit 已溯源闭合）。训练门=PIT ⇒ 正式训练禁；条就绪仅解锁 smoke。Track F 3/7 未改；S4 哈希未变→不重跑。
- **测试**：backend 132 pass + 1 skip（新增 h032c 2：补充上市真进回填 master、union 去重冻结优先）；compileall OK；git diff --check 干净。改动文件：scripts/{u0_full_universe_backfill,u0_provider_coverage,u0_build_security_master}.py、tests/test_h032c_pit_closure.py。

## E1_ECON_C32 · 2026-11-25→27 · E1 类 ridge top-50 周频成本后经济检验（ROADMAP P1-1）— **FAIL（三项全不过）**

- 预注册 `docs/research/preregistrations/E1_ECON_C32_preregistration.md`（`f96a840`，先于任何预测/回测单独提交；
  偏差 D1/D2 `5aca94e`，先于裁决数字，但晚于策略结果与 R0 探针，见预注册 §11 更正）。代码 `f74b320`（runner + 评估器 opt-in `top_k=None`/`initial_cash`
  + DSR `sr_variance`）、`f4ff0b0`（`OrderBook.history_of` 索引，O(E²)→O(1)）、`410bcaa`/`5aca94e`（裁决 N）。
- 设定：158 个 R29 E1 量价特征（sha256 `af6aea28…c45`）截面 rank、ridge α=1e-3×n、目标=截面 rank 的 delay-1
  `forward_return_5d`；2016-01-04 起每第 5 个交易日为网格；测试年 2019–2025 年度扩窗，训练截止 = 首信号前 20 个交易日，
  标签退出 ≤ 截止且 `clean_label_mask` 干净；variant C、8 bps、1M CNY、top-50 等权；R0 = 同信号日全部合格名字 1/n、1e9 CNY。
  信号 323 个（2019-01-08 → 2025-08-27），估值窗 2019-01-09 → 2025-08-28（1,611 日）。
- **裁决**（trust `research_certified_panel_st_incomplete`，N=147，`runtime/research/cycle32_e1/run1/verdict.json`）：
  (a) 净超额 CAGR +2.26 pp（策略 16.80% vs R0 14.54%），配对平稳自助 95% CI **[−6.90, +10.63] pp** ⇒ ✗；
  (b) DSR（N=147，var_SR=1/(T−1)）绝对 **0.316**（Sharpe 0.86）、主动 **0.010**（主动 Sharpe 0.13）⇒ ✗；N=135（非约束）0.326 / 0.011；
  (c) 2019–2024 正超额 **3/6**（2019 −7.9、2020 +12.0、2021 +11.7、2022 +10.5、2023 −0.2、2024 −14.6 pp）⇒ ✗；
  2025（1–8 月，不计）+6.2 pp。
- 描述：成本拖累 **16.4 pp/年**（毛 33.2% → 净 16.8%；总成本 149 万 CNY，其中滑点 76 万、显式费用 69 万、冲击 3.7 万）；
  评估器 turnover 0.32/日；最大回撤 35.3%（R0 32.3%）；PSR 0.98、Sharpe 自助 CI [0.12, 1.71]；评估器无摩擦全 A 等权 14.92%；
  OOS rank-IC 诊断 0.096（322 周，正比例 81%，毛）；容量（前 50 名 min 0.1×ADV20 ×50）中位 2,358 万、10 分位 176 万 CNY；
  **54% 的买入金额落在当日 ST 状态 UNKNOWN 的名字上**（沪/北无历史 ST）。
- 资源：predict 2.6 min / RSS 25 GiB；策略 844 s / 10 GiB；R0 首跑因 O(E²) 12.6 h 只到 68/323 被终止，修复后重跑
  32.6 h / 23 GiB（仍明显超线性，未进一步定位）。等价证明：前 20 信号 NAV 逐字节相同（`r0_equiv_probe/`）。
- 台账：`nonlinear_fusion` 族入账 1 次（`runtime/state/trial_ledger.jsonl`，记录哈希 `1116694a…ccb9`）⇒ 族 N=147。
- **决策后果（预注册）**：日频量价 long-only 方向停止，工作转向数据（基本面/一致预期）。毛 IC 真实存在（0.096），
  但约一半毛收益被周频 top-50 的换手成本吃掉，剩余超额在统计上与 0 无法区分且逐年不稳。
- **独立审计（2026-12-22，由产物重算）**：净 16.80% / 14.54%、DSR 0.316 / 0.010、3/6 年、毛 33.16%、成本拖累 16.36 pp 全部复现；
  CI 重算 [−6.5, +10.4]（块长 5–60 时最宽 [−8.0, +12.2]）；未发现泄漏（7 折中重拟合 3 折，最大差 6e-5）。
  **检验力**：80% 功效下 (a) 单项需真实净超额约 12–15 pp，三项合取约 36 pp ⇒ FAIL = 无法判定，不是“无 edge”。
  **不利因素**（均不改变裁决）：现金拖累约 0.5 pp；未知 ST 约 1.5 pp（由深市名字粗估，沪/北无法核实）；两者修正后超额约 +4 pp。
  成本 = 15.6 bps × 每周双边 1.71×NAV；毛超额 18.0 pp（t=3.8，事后计算、未做多重性校正），其中 15.7 pp 被成本吃掉。
- **数据缺陷补记（2026-12-23）**：认证面板里 85 只北交所证券共 2,110 行的成交量是错的（DATA.md 已知缺陷：6 只 1,896 行大 100 倍，
  79 只 214 行小约 1,000 倍）。策略在这些行上成交 6 / 29,069 笔（成交额的 0.014%），R0 407 / 1,310,530 笔（0.021%）；
  冲击成本即使按 10 倍重算，策略侧只多约 16 元。这些行约占训练行的 0.02%，成交量类因子在其回看窗口内也受影响。裁决（无法判定）不变；
  数据在下次重建认证面板时更正。

## FUND_C33 · 2026-12-23→26 · 只凭公开财报选股的成本后经济检验（ROADMAP P1-1）— **PASS，但不得越过 R2（DSR 0.73 < 0.95）**

- 预注册 `docs/research/preregistrations/FUND_C33_preregistration.md`，登记提交 `4885f565`，先于任何收益；δ = 3.0 pp 由项目所有者 2026-12-24 定，只运行一次。
  六道数据门在登记的数据上全过；用随机得分的完整演练先跑通，估计约为零，裁决 FAIL，如应有的那样。
- 设定：单季 E/P、ROE、ΔROA（四季）三项等权排名，只用公告原文读出的首报值；申万一级行业 × 市值单元内取前 20%，前 40% 内保留；月频，等权，每月 298–690 只（平均 488，随可选股票数增加）；
  沪深 A 股，剔除市值最小的 30%；variant C，8 bps，2 亿元；基准书 = 同一可选宇宙全部等权，10 亿元。2016-01-29 → 2025-08-29，115 个月。
- **裁决**（`research_certified_panel_st_incomplete`；样本已被看过，不是 `clean_oos`；`slow_fundamentals` 族 N = 78）：主动收益 **+4.52 pp/年**，
  90% 区间 [2.21, 6.85]，95% [1.73, 7.31]，标准误 1.41（限 1.5）⇒ PASS。真值为零时误判 PASS 的机会：按实测标准误 5%；登记前的模拟（预注册 §5 的表，跟踪误差 4.65%，实测 4.5%）约 5.5%，因 G0 只放行标准误较小的样本而升到约 6.6%。
- **不能据此声称的**：
  (a) “至少 3 pp”：没有证明，按实测标准误，点估计约 2.3 pp 就能 PASS（登记前按较小的标准误写作 1.9）；
  (b) 通过多重检验：DSR 0.73（N = 78）/ 0.54（全库 N = 381）⇒ 不得越过 R2；
  (c) 现在仍有效：2021-01 起只有 +2.21 pp，90% [−1.49, 6.14]，含零；逐年主动收益之和的约三成来自 2017 一年；
  (d) 跑赢全部股票等权：基准书不含最小的 30%。策略 8.91%/年、基准书 4.09%/年；不计成本、含最小股票的全 A 等权均值（现实中做不到）9.74%/年。目标（≥ 10 pp）是对全部可交易股票的等权组合 R0 说的，与这里的 4.52 不是同一把尺；
  (e) 低回撤：最大回撤 38.8%（基准书 47.1%），高于 R4 的 30%；
  (f) 大市值也有同样的超额：只做市值较大的一半时为 +2.47 pp，90% [0.24, 4.74]，95% 含零；
  (g) 输入没有缺漏：裁决之后发现索引缺 83 份首份报告，约 5,000 个股票日用了上一份旧报告；没有重跑，影响没有量过。
- **已知的小误差（2026-12-26 由已记录的成交与核销算出，没有重跑，裁决不变）**：评估器把退市的股票一律按零核销，连被合并而换成别家股票的也算在内。策略一次核销也没有；基准书 25 次，共占净值 0.448%，
  其中 7 次的持有人其实得到了东西（600068、600723、002013、000666、600837、600705、601028，占 0.234%）⇒ 基准书每年少算约 0.026 个百分点，超额由 4.52 变为约 4.49。
  其余 18 次按零是下界：即使都按最后收盘价，也至多再少 0.022 个百分点。统计审计员由同一批记录重算，数字相同；每只退市股票的结局见 DATA.md。
- 成本：策略九年半共 2,247 万元（费用 1,039 万、滑点 1,109 万、冲击 100 万），买卖合计每日换手 1.9%；44.8% 的买入金额落在当日 ST 状态未知的名字上（r29，沪市无历史 ST）。
- **后果（预注册）**：冻结本配置，进入前向纸面账本；不动用资金，不读 FRESH；同一 composite 不在本样本上再检验。财报项进入 ALPHA_C33 须先修订其登记，本次 PASS 不算那里的证据。
- 产物：`runtime/archives/audits/cycle33/fund_c33_run/`（`verdict.json`、`g0.json`、`sealed/attempt1/`）；台账 `runtime/state/trial_ledger.jsonl` 24 条，末条 `1bbe9555…b6f6`。
  独立重算（另写的程序，由两本 NAV）：4.52，90% [2.20, 6.83]。12 项登记的次要重算已全部做完，没有一次改变裁决，结果都在预注册 §12；做完时台账 48 条，末条 `c2bbe9f2…8473`。

## ALPHA_C33 · 2026-12-26→27 · 多来源新因子的发现与融合，第一轮 — **有效（EFFECTIVE），但十四道闸门有两道未过：不得冻结为候选**

- 预注册 `docs/research/preregistrations/ALPHA_C33_preregistration.md`，登记提交 `d247eaa0`，先于任何收益；一次运行，没有用过 `--because`。台账 52 条，裁决是末条（序号 51），record_hash `3d233a4b…f415`。
- 设定：r33 认证面板，沪深 A 股；158 个已知因子，加每年重新搜索并接受的公式（三个种子各 20,000 条，零分布定门槛）；每个测试年只用之前的数据搜索、拟合（ridge 与 LightGBM 的名次各半）；
  250 只等权，行业 ±5 pp、市值三分位 ±10 pp、beta 0.9–1.1，每 5 日调仓；次日收盘成交，8 bps 加税费与冲击，3,000 万元；R0 = 全部可交易股票等权，10 亿元。2019-01 → 2025-08-29，1,611 个交易日。
- **裁决**（`searched_validation`，面板 `st_incomplete`；`alpha_discovery` 族 N = 317）：主模型相对 R0 的净超额（日对数收益之差的年化）**+9.89 pp/年**，95% 区间 [3.51, 16.11]，标准误 3.24。
  年化收益 26.25%，R0 14.77%，相差 11.48 pp；跟踪误差 6.5%；beta 0.900；最大回撤 32.9%，与 R0 相同；超额自身的最大回撤 11.5%。
- **“达到目标”的三个条件**：L > 0 ✓；两条净值按日历计的年化之差 ≥ 10 ✓（11.48，预注册 §7 写明用这个数）；R2–R4 全过 ✗。所以没有达到目标只因下面两道闸门。
  更正：2026-12-27 08:18 第一次写入时误用对数口径的 9.89 判第二条，写成“未到 10”；同日更正。台账里的裁决由程序按 §7 算出，不受影响。
- **闸门 12 / 14**。未过：**DSR 0.82**（须 ≥ 0.95，N = 317）；**最差一年的年内回撤 32.6%**（须 ≤ 30%）。
  过的：其余四个相位的中位数为主结果的 106%；亏损年 14%；2019–2021 与 2022–2025 两段中较小的 9.52 pp；15 bps 时仍高出 R0 10.08 pp，由 8 到 15 bps 只少 6%；平均持有 13.7 个交易日；每日换手 0.073；
  容量 9,715 万元；最少 250 只；最大行业 15%；最大单票 0.4%；年内回撤中位数 14.5%。
- 逐年（策略 / R0，%）：2019 29.2 / 23.6；2020 41.4 / 18.1；2021 34.0 / 24.5；2022 7.3 / −9.8；2023 22.8 / 8.1；2024 1.7 / 5.5；2025（至 8 月）43.1 / 33.5。
- **新数据来源没有证明有用**：主模型减去只用价量的模型 −0.58 [−2.94, +1.78] pp。资金流、交易事件与分钟线在这一轮没有增加收益。
- 其余四个模型（只作描述，不得升为主模型）：cards +11.83 [5.72, 18.10]；prices +10.48 [4.38, 16.78]；library +10.32 [3.93, 16.78]；ridge +10.00 [3.77, 16.19]。五个模型互相重叠，不是五次独立的证实；
  只用已知因子、不加任何新公式的 `library` 与主模型相当，所以**这一轮也没有证明自动搜索出的公式有用**。每年三个搜索模型各接受 20 条，都到上限。五个模型的 PBO 0.29，只报告。
- **一次中断**：2026-12-27 06:32 `year_2025` 一步显存不足而停（分配器碎片：已用 15.59 GiB，另有 6.89 GiB 留在太小的碎块里）；06:36 从停下的一步继续，只多设环境变量 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，
  代码、输入、版本与登记文本都没有变，台账因此没有新的“继续”一条。继续之前用随机数据把搜索在两种设置下各跑一遍，结果的摘要相同。08:04 写入裁决。
  统计审计员核对：七个年份与零分布的依据在中断前后相同，停下的那次没有留下 2025 年的结果，名单完成（07:08）之前没有定过价，所以不影响裁决。照实记下两点：停下时进程占用显存 22.8 GiB，超过预注册 §9 的 20 GiB；
  `made_from.json` 的时间是 06:34，日志写的继续时刻是 06:36。
- **不能据此声称的**（统计审计员的句子，2026-12-27 由保存的净值与名单另写程序重算之后写成）：
  (a) 达到目标：两条净值年化之差 11.48 过了 10，但十四道闸门有两道没过（DSR 0.82，要求 0.95；年内最大回撤 32.57%，限 30%），登记的裁决是“有效”，不是“达到目标”；
  (b) 真实超额有 10 个百分点：95% 区间是 3.51 到 16.11，只说明大于零；
  (c) 通过了多重检验：N = 317 时 DSR 为 0.82；同样的年份此前已被 E1 等研究用过，0.30 的加分也用到了 E1 的结果；
  (d) 新来源有用：加入资金流、事件与分钟线比不加少 0.58 个百分点，区间 −2.94 到 1.78，含零；这也不证明它们没有用；
  (e) 进化搜索有用：只用量价库的模型为 +10.32，主模型减它为 −0.43，区间含零；`cards` 的点估计最高，但它含 LLM 写的公式，也不是事先指定的主模型，不得据此改选；
  (f) 找到了已知风格之外的收益：裁决之后的描述性回归里，市值、反转、波动、换手与盈利收益率解释了每日超额方差的 64%，剩余每年 +0.4 个百分点（标准误 2.4）；风格组合不计成本且需要卖空，补回成本差后约 +3，仍不能与零区分；
  (g) 现在仍然有效：2024 年为 −3.6 个百分点；2024-01 至 2025-08 合计每年 +2.1，区间 −14.6 到 17.8；是否在衰减也看不出来；
  (h) 低回撤：全期最大回撤 32.9%，与 R0 相同；beta 约 0.90，它随市场下跌；
  (i) 更大的资金也能做到：只按 3,000 万元、收盘成交、8 与 15 bps 滑点算过；
  (j) 可以交易或已经证实：这是开发期结果，反向检验与前向检验都没有做。
- **裁决之后的核对（未登记，只作描述，不影响任何一轮）**：独立重算得 +9.893，95% [3.42, 16.08]；16 份净值与 14 份名单的哈希与台账一致。只看 2019–2024 年为 +9.78 [3.1, 16.1]，所以重跑的 2025 年不左右结果。
  - 没有发现不可能的成交：没有在涨停价、停牌、ST 或限制名单上买入，没有在跌停价卖出；最大一笔占当日成交量的 10%，超过 5% 的成交占金额的 0.55%。先后持有 4,053 只，最好的 10 只贡献 79 个百分点毛超额（逐日相加）中的 4.9。
    去掉最好的 16 天剩 6.5，同时去掉最差的 16 天为 10.3；去掉 2020 年剩 8.3，再去掉 2022 年剩 6.2。
  - **来源**：用 R0 自己的股票做成的市值、20 日反转、波动、换手、盈利收益率五分位多空组合解释每日超额，R² 0.64，剩余 +0.4 pp/年（标准误 2.4）；其中小市值约 5.4、低换手约 4.1。只扣 beta 时剩余 +11.3（标准误 3.1），用十个风格时 −3.0（2.1）。
    风格组合不计成本且要卖空，所以剩余被低估；补回约 2.8 的成本差后约 +3，仍不能与零区分。名单平均在市值的第 39–47 百分位、低换手的第 75、低波动的第 72–82。
  - R0 没有被压低：它比沪深 300、中证 500、中证 1000 与全指的全收益每年高 4.8–5.8 pp，比不计成本的等权少 0.8；它的全部退市核销（含被合并的公司）每年不到 0.07。策略的成本约 3.3 pp/年，R0 约 0.5。
  - 许多被接受的公式用到 `since(largest_fall, …)` 或 `unusual_day`；`largest_fall` 几乎只有封在涨跌停的股票才为零（九成是涨停），而名单本来就不买涨停的股票。审计员的读法（不是检验）：训练得分很高的公式因此没有带来收益。
- **后果（照登记）**：不得冻结为候选；反向检验（2013–2018）不动用；不动用资金。第二轮按设计 A 运行（ALPHA_C34），之后是成交时点的两个问题（ALPHA_C35）；混合模型（ALPHA_C37）与最后一轮（ALPHA_C38）无论如何都运行，设计不变。
- 产物：`runtime/archives/audits/cycle33/alpha_c33_run/`；公布的曲线与闸门在 `runtime/research/ALPHA_C33/`。

## ALPHA_C33 · 2026-12-26 · 裁决之后的描述部分：方法先于裁决写定（不裁决，N 不变）

预注册 §1 与 §6 承诺在裁决之后另算两件事：与各指数相比，以及用股指期货对冲 beta 之后还剩什么。写定这些规则时研究仍在运行，没有任何净值可看。
程序 `src/quantagent/research/index_hedge.py`，由 `scripts/publish_registered_run.py ALPHA_C33` 在核对裁决与净值校验码之后运行，写入 `runtime/research/ALPHA_C33/against_indexes.json`。

- **两本**：主模型相位 0（3,000 万元，8 bps）与 R0（10 亿元），只算这两本，2019-01 → 2025-08-29。
- **与指数相比**：沪深 300、中证 500、中证 1000 的全收益点位，从净值的第一个收盘价算起。报告年化增长、超额及其 95% 区间（与 §7 同一种自助法）、绝对最大回撤、超额的最大回撤、beta、逐年。
- **对冲**：卖出股指期货，两种都报告：始终用中证 500 期货；中证 1000 期货 2022-07-22 上市后改用它，此前用中证 500。
  - 账户 = 股票组合 + 股票市值 25% 的备用金（保证金；2019 年以来交易所的比例为 12%–15%），备用金不计利息。
  - 从开始买股票的那次收盘起（若在窗口的第一个收盘就买，则从第二个收盘起），每天收盘按 beta × 股票市值卖出整张合约；只卖不买，beta 为负时不持有。beta 是持股以来、过去 250 日对指数价格的斜率，不足 120 日取 1。
    张数、合约月份与 beta 只用前一晚已知的数。
  - 合约取前一晚持仓量最大的一张，最迟在最后交易日之前两个交易日离开，不换回更早的月份。每次买卖收合约价值的 1 bp。
  - 每月第一个交易日把备用金补足或把多出的转回股票；备用金少于一半时当天补。这些股票买卖按 8 bps 滑点加税费计。
    假定收盘卖股票的钱当天就能补进保证金：在中性序列上，补足之前备用金最低只有合约价值的 3.4%（2024-09-27 指数急涨），有 6 天低于 12%，实际须另备资金，否则会被追缴。
  - 对冲的账户只有八成是股票。所以另报一行“不对冲，同样留两成现金”：对冲本身改变了什么，只能与这一行比。
  - 报告年化增长、最大回撤、波动、剩余 beta、逐年，以及每年有几个百分点来自指数、指数的分红、超出分红的贴水、期货费用与补备用金的买卖。
- **数据**：`u0/index_futures/v1`（DATA.md）；所用品种与年份的数据门须为 PASS，否则不发布。
- **在中性序列上试过**（中证 1000 全收益本身，以及 FUND_C33 已公布的基准书；都不是候选）：2019-01 → 2025-08，卖出中证 500 期货的代价（贴水超出分红的部分）平均每年约为对冲市值的 7.1%
  （标准误按 HAC 约 1.2–1.5，按年分块约 1.7；逐年 1.1% 至 14.1%），约合整个账户 5.4–5.8 个百分点；中证 1000 期货 2022-07 以来约 7.7%（标准误约 2–2.7）；沪深 300 期货只有 0.9%（约 0.8–1.1），但它与偏小盘的组合不同步。
  用中证 500 期货对冲后，账户要不亏（备用金不计息），股票组合每年须比 beta × 中证 500 全收益多赚约 7 个百分点（按持股市值；这是本段样本按持仓量最大合约换月的平均）；要跑赢 1.5%–2% 的现金约需 9 个百分点。
  事后比较，固定持远季合约约为 5，未作为做法。
- **基准书（等权，不是候选）几种做法的年化与最大回撤**：不对冲约 11%、38%；不对冲、同样留现金约 9.5%、32%；用中证 500 期货对冲约 −5.3%、32%（中证 1000 期货接替约 −5.1%、30%）。
  所以在这段时间里，用中证 500 期货对冲并没有比多留现金少跌（中证 1000 期货接替少跌约 2 个百分点），两种做法都比多留现金少赚约 15 个百分点；剩余 beta 全期平均约 0，单个季度在 −0.37 与 +0.24 之间，大小盘之差仍在账户里（2024-01 至 02-07 用中证 500 期货对冲的账户跌 15.9%）。
- **审计（2026-12-26，裁决之前）**：代码审计员由原始文件逐字节重建两张表，提出 11 条，都已改（`292dee85`、`98833d9e`）；统计审计员用自己的程序逐日重算 1,617 个交易日，最大相对误差 5e-15，
  要求改正的措辞、标准误与“同样留现金”的对照已写入本节与网页。

## ALPHA_C34 · 2026-12-27 · 第二轮：加入三个财报项 — **有效（EFFECTIVE），同样两道闸门未过：不得冻结；不是第二次独立的证实**

- 预注册 `docs/research/preregistrations/ALPHA_C34_preregistration.md`，登记提交 `794c2647`，先于任何收益；一次运行，没有中断，没有用过 `--because`。裁决是台账第 56 条（序号 55），record_hash `44a7f133…8e61`，2026-12-27 08:52。
- 设定：第一轮的裁决是“有效”，所以照事先写死的规则跑**设计 A** = 第一轮的主模型，加上盈利收益率、净资产收益率、资产收益率变化三项（同一季度内的名次）与它们的缺失标记。其余（训练年份、名单、成本、R0、裁决规则）与第一轮相同。
- **裁决**（`searched_validation`；`alpha_discovery` 族 N = 319）：主模型相对 R0 的净超额 **+10.27 pp/年**，95% 区间 [4.10, 16.42]，标准误 3.13，1,611 个交易日。年化收益 26.71%，R0 14.77%，相差 11.94 pp；跟踪误差 6.3%；beta 0.916；最大回撤 32.9%，与 R0 相同；超额自身的最大回撤 10.3%。
- **闸门 12 / 14**，未过的与第一轮相同：**DSR 0.878**（须 ≥ 0.95，N = 319；连同财报项的试验共 397 次时 0.864）；**最差一年的年内回撤 32.57%**（须 ≤ 30%）。
  过的：其余四个相位的中位数为主结果的 99.8%；亏损年 14%；两段中较小的 9.56 pp；15 bps 时仍高出 R0 10.57 pp，由 8 到 15 bps 只少 6%；平均持有 14.6 个交易日；每日换手 0.069；容量 1.08 亿元；最少 250 只；最大行业 15%；最大单票 0.4%；年内回撤中位数 14.4%。
- 逐年（策略 / R0，%）：2019 31.5 / 23.6；2020 40.9 / 18.1；2021 35.2 / 24.5；2022 6.2 / −9.8；2023 20.4 / 8.1；2024 3.9 / 5.5；2025（至 8 月）44.7 / 33.5。
- **财报项没有证明有用**：主模型减去只有缺失标记的 `flags` 为 −0.28 [−1.94, 1.40] pp；减第一轮的主模型 +0.38 [−1.40, 2.18]，五个相位的平均差 −0.11。两个差都不决定任何事。
- **四条对照全部通过**：重新算出的第一轮得分逐格相同（最大相差 0）；第一轮的名单哈希相同；登记之前在显卡上两遍逐位相同；第一轮的名单重新定价，1,611 天的净值逐日相同。
- **不能据此声称的**（统计审计员的句子，2026-12-27 由保存的净值与名单另写程序重算之后写成）：
  (a) 第一轮得到了独立的证实：两轮每日超额的相关为 0.94，年份相同。真实超额为零而第一轮碰巧有效时，本轮也有效的机会约 68%；按第一轮实际的点估计近似推算，这个机会超过 99%；
  (b) 财报项有用：主模型减 `flags` 为 −0.28 个百分点，区间 −1.94 到 1.40，含零；这也不证明它们没有用，约 1.5 个百分点以下的贡献本来就看不出来；
  (c) 第二轮比第一轮好：两者之差为 +0.38，区间含零；五个调仓相位的平均差为 −0.11；
  (d) 达到目标：年化之差 11.94 过了 10，但有两道闸门没过，登记的裁决是“有效”；
  (e) 通过了多重检验：DSR 在 N = 319 时为 0.88，在 N = 397 时为 0.86，要求 0.95；
  (f) 找到了已知风格之外的收益：裁决之后的描述性回归里，市值、反转、波动、换手与盈利收益率解释了每日超额方差的 65%，剩余每年 +0.1 个百分点（标准误 2.3）；风格组合不计成本且需要卖空，所以剩余偏低约 2.5，补回之后仍不能与零区分；
  (g) 现在仍然有效：2024-01 至 2025-08 合计每年 +4.1，区间 −11.1 到 18.9，含零；2024 年为 −1.5；
  (h) 低回撤：全期最大回撤 32.9%，与 R0 相同；
  (i) 可以冻结或交易：R2–R4 没有全过，反向检验与前向检验都没有做。
- **裁决之后的核对（未登记，只作描述，不影响任何一轮）**：独立重算得 +10.274，95% [4.11, 16.21]；8 份净值与 7 份名单的哈希与台账一致；名单的哈希 08:45:16 先进台账，第一份净值 08:48:56 才写成。
  - 没有发现不可能的成交；没有一笔超过当日成交量的 10%。先后持有 3,892 只，最好的 10 只贡献 80 个百分点毛超额（逐日相加）中的 5.2，最好的 50 只 19.8。去掉最好的 16 天剩 7.0；去掉 2020 年剩 8.8，再去掉 2022 年剩 7.1。成本约 3.1 pp/年。
  - **来源**：加入三个财报项之后，换掉了四成多的股票，赚的还是同一份钱：偏小市值（约 5.9）、低换手（约 4.6）。250 只里有 107 只与第一轮不同，101 只与 `flags` 不同；而 `flags` 自己与第一轮也差 71 只，这是只加三列几乎全空的标记就会有的变动。
    名单在盈利收益率上的平均百分位由 0.54 升到 0.65，净资产收益率 0.50 → 0.60，资产收益率变化 0.47 → 0.60：财报项确实改变了名单，只是这些年没有因此多赚。
- **后果（照登记 §8）**：两轮的主模型都没有全过 R2–R4，所以没有第一个候选，反向检验（2013–2018）不动用；不动用资金。接着运行 ALPHA_C35 的两个问题；ALPHA_C37 与 ALPHA_C38 无论如何都运行，设计不变。
- 产物：`runtime/archives/audits/cycle33/alpha_c34_run/`。

## ALPHA_C35 · 2026-12-27 · 问题一裁决“上午更差”；问题二按规则不运行；N = 321

- 预注册 `docs/research/preregistrations/ALPHA_C35_preregistration.md`，从提交 `c767c02d` 运行一次，08:53 开始，没有中断；名单的哈希先进台账，第一份净值后写成。裁决是台账第 60 条（序号 59），record_hash `43d6bc8c…b148`，2026-12-27 09:22。
- **裁决**：同一份第一轮名单，改在次日 10:00–11:00 按时段均价成交，扣除成本后相对 R0 的净超额比次日收盘成交每年低 0.82 个百分点，登记区间 [−1.53, −0.28]，逐日区间 [−1.81, 0.17]。上午的净超额仍为正：+9.07 [2.76, 15.27]，收盘为 +9.89 [3.51, 16.11]；年份与名单相同，不是第二次证实。D 的两部分（名单 −0.83、R0 0.00）区间都含零，不能说名单本身在上午更好。15 bps 时 −0.88 [−1.56, −0.36]。
- **问题二**（按上午的标签重新学一遍）不运行。原因：底本 ALPHA_C34“有效”而问题一“上午更差”，ALPHA_C35 §5 在第一轮裁决之前已写定这一格为“不运行”。没有试过，所以不能说按上午学出来的名单也更差。没有冻结任何候选；2013–2018 年的反向检验没有动用。
- **独立统计审计 APPROVE**：净值与名单的哈希全部相符；对照的净值与成交逐位相同；从原始分钟文件重算 550 笔成交，没有一笔不符。另写程序重算得 −0.824 [−1.534, −0.278]。
- **不能据此声称的**：“上午成交会亏钱”或“上午不能买”；“已证明名单本身在上午更差”或“更好”；“按上午训练的模型也没有用”；“95% 的把握”而不说明登记的区间实际约盖住 90–99%；“每年正好少 0.82”；“收盘是最好的成交时间”（只比较了这一个小时）；把它推到其他时段、更大的资金或别的名单；“上午的结果又证实了一次有效”。
- **裁决之后的核对（未登记，只作描述，不影响任何一轮）**：D 逐年（逐日相加，百分点）2019 −1.52，2020 −1.41，2021 −0.91，2022 −0.39，2023 −1.15，2024 −0.36，2025（至 8 月）+0.47；前半 −1.16 [−1.90, −0.42]，后半 −0.49 [−1.56, 0.29]。
  逐笔看，10:00–11:00 买进的股票到收盘平均跌 14 bps，卖出的平均跌 8 bps；冲击成本约加倍，部分成交由 11 笔增到 2,828 笔。这与 D 相符，但不增加证据。
- 产物：`runtime/archives/audits/cycle33/alpha_c35_one/`。

## FUND_F33 · 2027-01-02 · 财报组合的前向纸面账：第一份计数的名单（信号日 2026-12-31）

- 账本 `runtime/paper/fund_forward/ledger.jsonl` 第 7 条（序号 6），2027-01-02 15:54:40（北京时间）写成，代码提交 `927c532b`，期限 2027-01-04 09:15，按收盘价在 2027-01-04 建仓（只记账，不下单）。
- `record_hash`：`e7a54c54bd441b50a9ebcae0bb30d53803a63fab32a2cf8c6620628c57dcb9f9`
- 可选 3,404 只，有得分 3,388 只（99.53%，高于 97%），选出 681 只。二十个交易日的成交额：12-04 至 12-21 取自续接面板，12-22 至 12-31 取自当晚快照；行业与股本两张表在 1 月 2 日取得，按信号日当时有效的记录取用。
- 巨潮自 2026-12-30 起拒绝本机，2027-01-02 16:32（日本时间）起恢复。公告问到 12-30：新增 33 条公告，没有新的定期报告。取数时两次请求至少相隔 1.1 秒（在程序之外放慢，登记的程序一字未改）。
  **更正（2027-01-02 晚）**：“恢复”说错了。应答的 199 次请求用的是 `http.py` 的浏览器名字；当晚以 `research-crawler` 再问，仍被拒绝。拒绝的多半是这个名字（HISTORY 第十七批）。数据是网站当天给出的原件，名单不受影响；此后各程序都停下，等网站同意。
- 已知的出入：股本与当晚快照比对 5,225 只，12 只不同，其中可选的 10 只，只有 300169.SZ 相差超过 1%；689009.SH 没有股本记录，没有得分；风险警示登记只到 12-29，所以 12-31 的状态按当晚快照里的简称判定（192 只），没有登记可以核对。
- 没有计算任何收益，也没有看过名单在 12-31 之后的价格。推送时间由远端记录，随后写入账本的下一条。

## ALPHA_C37 · 2027-01-02 · 混合多因子模型 — **有效（EFFECTIVE），一道闸门未过：不得冻结；不是独立的证实**

- 更早的裁决：第一轮（ALPHA_C33）有效，第二轮（ALPHA_C34）有效，成交时点（ALPHA_C35）问题一“上午更差”，问题二按写死的表不运行。四次看的是同样的年份。
- 预注册 `docs/research/preregistrations/ALPHA_C37_preregistration.md`，§1–§9 在第一轮裁决之前定稿并公开；登记提交 `8a2cca82`，2027-01-02 02:54 JST 推送，先于本轮的任何收益。一次运行，02:55 → 05:40，没有中断，没有用过 `--because`。裁决是台账第 64 条（序号 63），record_hash `668fbb28…fc30`。
- 设定：公司财报 53 列、公开文献里的价量与风险指标 64 列、日内成交 54 列、资金流与股东户数 24 列、自己找到的因子（158 个库因子与第一轮接受的公式）、市场状态 6 列；ridge、LightGBM、前馈网络、GRU 各占四分之一，目标是 5、20、60 日名次的平均，逐年重新拟合。公告四项、新闻联播与 2009–2013 年的旧财报没有过数据门，不在内。名单、成本、R0 与裁决规则与第一轮相同。
- **裁决**（`searched_validation`；`alpha_discovery` 族 N = 332）：主模型相对 R0 的净超额 **+12.83 pp/年**，95% 区间 [6.45, 19.47]，标准误 3.34，1,611 个交易日。年化收益 29.86%，R0 14.77%，相差 15.09 pp；跟踪误差 6.4%；beta 0.933；最大回撤 34.4%（R0 32.9%）；超额自身的最大回撤 9.5%。
- **闸门 13 / 14**，未过的一道：**最差一年的年内回撤 34.24%**（须 ≤ 30%；2024-01-02 → 02-05，R0 同期 29.71%）。
  过的：DSR 0.983（N = 332；连同财报项的试验共 410 次时 0.980）；没有亏损年；其余四个相位的中位数为主结果的 105%；两段中较小的 12.04 pp；15 bps 时仍高出 R0 14.28 pp，由 8 到 15 bps 只少 4%；平均持有 22.1 个交易日；每日换手 0.045；容量 9,735 万元；最少 250 只；最大行业 15%；最大单票 0.4%；年内回撤中位数 13.6%。
- 逐年（策略 / R0，%）：2019 29.8 / 23.6；2020 48.1 / 18.1；2021 40.5 / 24.5；2022 9.1 / −9.8；2023 24.8 / 8.1；2024 6.8 / 5.5；2025（至 8 月）44.2 / 33.5。
- **看不出任何一组单独有用或有害**（主模型减去掉这一组的模型，pp/年；不能相加，不决定任何事，任何一个都不得升为主模型）：公司财报 +0.46 [−1.19, 2.13]；文献里的价量与风险指标 −0.92 [−2.47, 0.58]；日内成交、资金流与股东户数 −0.32 [−1.70, 1.10]；自己找到的因子 +0.52 [−0.93, 1.98]；两个网络 −1.88 [−3.97, 0.34]。
- 成对差，不决定任何事：减第一轮的主模型 +2.93 [−0.30, 6.47]；减第二轮的主模型 +2.55 [−0.66, 5.84]。
- **裁决之后照 §8 的定义另算的描述**（`after.json`，不计试验，不决定任何事）：
  - 风格：五个风格（市值、低波动、低换手、反转、价值）解释每日超额方差的 35%，其中低换手约 4.8、小市值约 3.7 pp/年；剩余 +5.2 [−1.2, 12.2]。风格收益不计成本且需要卖空，所以剩余偏低。
  - 市值：在小、中、大三分位之内选股各 +4.5、+5.1、+2.8，三分位的权重 +2.0，成本与其余 −1.4；名单平均 41% 在小的三分之一，29% 居中，30% 在大的三分之一。
  - 期货：用中证 500 期货对冲后每年 8.2%，最大回撤 28.0%；中证 1000 期货上市以后用它，7.5%、20.6%。改为始终留四分之一现金则为 23.8%、28.4%。§6 不许留现金或对冲，这些都不能改变裁决。
  - 两个来源相差 0.5% 以上的 439 次除权台阶：更正为每年 −0.0001 pp，主账在场的 3 次；裁决不因此落到别的一档。
- **对照全部通过**：第一轮的 ridge 与主模型七年逐格相同；四个截断日的输入重建相同；2019 年再拟合一次逐位相同；第一轮的名单重新定价逐日相同；每步守住 §10 的上限（显卡 2.45 小时，内存 39.76 GiB，显存 14.11 GiB）。登记之前全部拟合做过两遍，8,707 万格得分没有一格不同。
- **不能据此声称的**（照统计审计员的句子，2027-01-02 由保存的净值与名单另写程序重算之后写成）：
  (a) 达到目标：最差一年的年内回撤为 34.24%，超过 30% 的上限；R4 未过，不得冻结；
  (b) 独立证实：2019-01 至 2025-08 已被前几轮用过，指标、学习器与预测期由知道这段行情的人与模型在 2026 年选定；与第一轮每日超额的相关为 0.78；
  (c) 比第一轮好：差 +2.93，区间 [−0.30, 6.47] 含零，其中约 1.3 来自成本降低；
  (d) 选股能力超出已知风格：扣除五个风格后每年剩 5.2 [−1.2, 12.2]，区间含零；
  (e) 任何一组指标或两个网络有用或有害：五个差的区间都含零；去掉网络的模型数字更高，也不得改用；
  (f) 超额延续到现在：2024 年以来每年 +5.6 [−9.4, 20.5]；
  (g) 公司公告有用或没有用：本轮没有公告的四项，对它们不作任何结论；
  (h) 每年能赚三成，或更大的资金也能做到：只按 3,000 万元、收盘成交、8 与 15 bps 滑点算过；
  (i) “市场也跌了，所以回撤不算”或“只差一道闸门，差不多算通过”：同期 R0 的跌幅只可写在旁边，不能代替这一道闸门。
- **裁决之后的核对（未登记，只作描述，不影响任何一轮）**：独立统计审计 APPROVE。另写程序重算得 +12.826，95% [6.32, 19.20]；主管另算一遍得 12.834 [6.60, 19.30]。407 个程序文件、42 个输入与登记文本相符，64 个产物没有变动。事先决定的得分核对（`scores37.py`）对七年都没有发现不对。
  - **没有发现未来数据**：抽 2,100 个标签重算，没有一个出场日越过截断；在 11 天（多在报告季）的整张截面上重建净资产收益率、账面市值比与盈利收益率，只用信号日以前公布的报告时名次相差不超过 0.02，把当天公布的也算进来则多达 73% 不同，所以运行比 22:00 的规则还严。公布报告的日子只贡献毛超额的 7%。
  - 没有发现不可能的成交：78,301 笔里没有一笔在禁止的涨跌停、停牌、ST 或限制名单上；最大一笔占当日成交量的 10%。先后持有 3,394 只，最好的 10 只贡献 0.7 pp，最好的 100 只 4.3；去掉最好的 16 天剩 9.4。
  - **比第一轮多出的 2.93 从哪里来**：约 1.3 是成本（每年 2.0 而不是 3.3；每份名单新换 28 只而不是 49 只，较可能因为目标里加了 60 日），其余约 1.6 归不到任何一组。250 只里有 159 只与第一轮不同，每日超额的相关为 0.78，大体还是同一份钱。用十个风格时剩余 0.1（标准误 3.0）。
  - **那道闸门**：其余四个相位跌 33.0–33.7%，五个消融模型 33.0–34.2%，前两轮 32.6%；设计之内没有一种能避开。界限不改。
  - 审计员的判断，不是检验：把登记之前写下的预期（0–6，中心 3）与这次的数字合在一起，以后真正能多赚的更可能是每年 5 到 7 pp，不是 13。
- **后果（照登记 §1、§7）**：R2–R4 没有全过，不得冻结为候选，两个候选的名额都空着；反向检验（2013–2018）不动用；不动用资金。接着登记一本只记录、不交易的前向纸面账（ALPHA_F37，设计在裁决之前公开；它由此启用，开始之前还差该文件最后一节的第 2 至 9 项与项目所有者的两项答复）。ALPHA_C38 无论如何都运行，设计不变，搭档是本轮主模型存下的得分；写它、审它的人不得看到本节。
- 产物：`runtime/archives/audits/cycle33/alpha_c37_run/`（含 `after.json` 与审计全文 `verdict_audit.md`）；公布的曲线与闸门在 `runtime/research/ALPHA_C37/`。

## ALPHA_C34 · 2026-12-26 · 第二轮的设计与程序在第一轮裁决之前定稿（草案，未登记，没有算过任何收益，N 不变）

预注册草案 `docs/research/preregistrations/ALPHA_C34_preregistration.md`，程序 `scripts/alpha_c34.py`。第一轮的每一种裁决导致什么，已经写死：“有效”跑设计 A，“无法判定”跑设计 B，“达到目标”或“关闭”则不跑。

- ALPHA_C34 定稿提交：`2e311c940d1656dd0376371a16622f59328a3432`
- 登记时程序核对：这个提交早于第一轮的裁决，草案 §1–§10 此后一字未改，此后改动过的程序文件都在 §11 写明理由；否则拒绝运行。

## ALPHA_C35 · 2026-12-27 · “第二天上午成交”的设计与程序在第一轮裁决之前定稿（草案，未登记，没有算过任何名单的收益，N 不变）

预注册草案 `docs/research/preregistrations/ALPHA_C35_preregistration.md`，程序 `scripts/alpha_c35.py`，上午的执行面板由 `scripts/u0_morning_panel.py` 建成，十一道数据门全部通过。两个问题：同一份名单改在次日 10:00–11:00 成交，比次日收盘成交好多少；
以上午的标签、账本与 R0 再跑一轮。第一轮、第二轮的每一种裁决之后跑哪一个，已经写死（§5）。统计与代码两方审计都已批准这份定稿；登记前只剩填 §11。只有一次例外接触过真实价格的净值：等权基准在 2024 年 1–2 月上午面板上的一次封存试运行，只核对它能跑完，没有打开结果（评估器的逐笔日志当时没有封存，未打开即删除）。

- ALPHA_C35 定稿提交：`e7a12b7377c37205b4f7a29cadcfa6aa3745a7bb`
- 登记时程序核对的内容与 ALPHA_C34 相同；只从这个提交所在的检出运行（草案 §11 “怎样运行”）。

## ALPHA_C36 · 2026-12-27 · 其后一轮的问题、特征与数据门在第一轮裁决之前写定（草案，未登记，没有程序，没有算过任何收益，N 不变）

草案 `docs/research/preregistrations/ALPHA_C36_preregistration.md` §1–§5：在最近一轮有裁决的模型上，加入“谁持有这家公司、它公告了什么、提前说了多少利润”十三项，每项写明定义、知悉日、预期方向与理由；底本的哪种裁决让它运行、每道数据门不过时怎么办，都已写死。
裁决之后 §1–§5 只可更正错字与事实。如实的预期：每年多 0–2 个百分点，多半看不出来。

## ALPHA_C37 · 2026-12-27 · 混合多因子模型的设计在第一轮裁决之前写定；ALPHA_C36 不单独运行（草案，未登记，没有程序，没有算过任何收益，N 不变）

草案 `docs/research/preregistrations/ALPHA_C37_preregistration.md` §1–§8：六组信息、四个学习器等权、一个主模型、五个消融。哪些指标进来由两份第一个测试年之前就公开的目录决定，算得出的全部进入，不按任何研究里的表现取舍；无论前几轮的裁决如何都运行，设计不变。
- **ALPHA_C36 不单独运行**。决定时第一轮还没有裁决，没有人看过任何收益。原因：项目所有者 2026-12-27 要求一个以公开文献与独立研究为依据的混合模型；C36 剩下的七项都包含在内，分两轮做只会对同样的年份多看一次。七项的定义与数据门照 C36 §2、§3，不改。
- **§1–§9 的定稿是提交 `c54f9a601932a5225c6a59903b8269e955458da1`**，在第一轮裁决之前推送；登记与运行时程序核对这几节与它逐字相同，不同即拒绝。它代替同日 07:10 推送的 `4c63bf54`：新闻联播一列从 2018 年起才有值，写成覆盖规则的唯一例外；说明“实质相同”按窗口判断；理由都不来自收益。`4c63bf54` 代替 07:01 推送的 `b8c2b182`：写程序的人指出九处没有说死，逐处写明，统计审计确认或改定，同样在裁决之前，没有计算过任何东西。
- ALPHA_C34 与 ALPHA_C35 不受影响，照各自的定稿运行。
- 第一轮“关闭”时，ALPHA_C34 §1 所写“以财报为主”的那条主线由本轮取代，不另跑。
- 统计审计 APPROVE（所列各句已写入）。如实的预期：真实超额较可能在每年 0–6 个百分点，中心约 3，最可能的裁决是“无法判定”；没有找到一项研究表明单靠模型能在 A 股只做多、扣除成本后稳定多赚 10 个百分点。

**2027-01-02 登记并运行**（登记提交 `8a2cca820e69d3893df715c3a815bc03d4a3321f`，分支 `cycle33/hybrid-run`，先于任何收益）。台账当时 60 条，`alpha_discovery` 的累计数 321，本轮 11 次，之后为 332。输入、程序、校准、预演与“两遍”见草案 §12；裁决另记一节。
- **规则写在第一轮裁决之前，登记时不再选择任何东西**：主模型、11 次试验、消融与冻结的规则都在 §1–§9。如实的预期不变：每年 0–6 个百分点，中心约 3。

**最后一轮（至多五轮中的第五轮）的题目，同日 07:15 定下，仍在第一轮裁决之前**：从日线与分钟线的序列里学出来的短周期因子，与 ALPHA_C37 主模型的得分各占一半。
理由与出处见 `docs/ROADMAP.md` P1-10：文献调查里只有它报告了只做多、每周调仓、扣除成本之后的超额（券商自报）。只有题目，没有设计、程序或计算；N 不变。

**它的设计（ALPHA_C38）同日上午写成，仍在第一轮裁决之前**：统计审计（不知道任何裁决）的原句写入之后的定稿是提交 `f213fd0bbbd41b4928dd8b2d5a4b9f98514b8bfd`。
此后 §1–§7 只可更正错字与事实；裁决之后改动它的任何限值、候选或对照，该轮即作废。登记时程序核对文本与这次提交相同。没有程序，没有计算任何收益；N 不变。

## FRESH 盲测协议偏离登记 · 2026-12-23（Cycle 33；登记前未读取任何候选业绩，后续修复在此追加）

依据：`docs/governance/evidence/FRESH_HOLDOUT_FREEZE_MANIFEST.md`（2026-07-04 / 07-10 冻结）。

- **D-F1 空洞回补与整窗重打分**（`scripts/repair_panel_holes.py`；**2026-12-23 17:10 JST 已应用**）：补入 631 根缺失日线
  （29 只，2026-05-19 → 11-24；其中 630 根与审计过的试运行逐格相同，审计用腾讯独立核对 OHLCV 630/630 一致），重算 2 个涨跌停标志，其余单元格不变；
  随后用冻结 checkpoint 对整窗重打分，日内截面分数秩相关最低 0.99758（long sleeve）。目标持仓因此改变：
  S1 31/148 个交易日（33/1,480 个持仓位）、S2 110 日（191 位）、S3 139 日（235 位）。试运行为 34（36）、110（191）、129（225）；
  差别全部来自试运行没有的一根 002898.SZ 2026-06-26（换回试运行的分数即得原数）。这一天是它的整理期首日，没有涨跌幅限制，
  面板却按 10% 记为跌停；三个候选不选整理期证券（D-F3），不受影响。
  面板 sha256 `de5a1f37…` → `ec3904cc…`（15,644,003 行）。旧分数留档
  `runtime/archives/audits/cycle33/data_continuity/scores_before_rescore/`
  （composite `942a03b6…`、sleeve `a051fa78…`）。另 6 只仍不补入：bar 可得，但 ST 状态没有带日期证据。
- **D-F2 Cycle 32 的 ST 重标改变了退市整理期证券的资格（当时未登记）**：冻结时的 ST 来自快照，退市整理期证券被标为 ST，
  不可选；带日期重标后其 `is_st=False`（简称“XX退”不含 ST）而变为可选。已核对：300029.SZ、000004.SZ、002808.SZ
  在窗内各 15 个交易日由 ST 翻为非 ST；002898.SZ 补入的 14 根整理期日线也为非 ST。后果：S1 持有 300029.SZ 至
  2026-07-10 退市，随后因无法定价被严格模拟器拒绝。
  S1 的处理会改变盲测账户，由项目所有者决定（见 D-F3）；决定生效之前 S1 每日记 FAILED，不补造结果。
  **补登（2026-12-23 审计发现）**：影响不限于退市整理期证券。冻结时的 ST 名单（`runtime/data/v7/silver/st_flags/st_flags.parquet`，
  2026-05-31 快照 231 只，全窗广播）中有 60 只在窗内有非 ST 的行，另有 19 只在名单之外而窗内为 ST。冻结时的
  `forward_daily_inference.py` 在截面排名之前剔除 ST 证券；按此从现有分数中剔除名单 231 只重算目标持仓（面板 `de5a1f37…`，未读取业绩），
  不同的信号日：S1 39、S2 54、S3 76 / 148；执行 D-F3 后为 37、54、76（审计与主管各自独立重算，一致）。模型分数未重算、
  名单外 19 只未补打分，故为近似值。账本以带日期 ST 为准（信号日真实可知的状态），方向未知，最终裁决必须列出这一偏离。
- **D-F3 S1 至 S4 恢复冻结时的整理期排除（项目所有者 2026-12-23 先决定 S1，同日扩展到 S2/S3，2026-12-25 扩展到 S4；决定与登记前未读取任何候选业绩）**：
  信号日处于退市整理期的证券不可选（起点为公司在巨潮的整理期公告，终点为带日期退市名单）；整理期结束而退市时仍持有的，在其后第一个交易日按 r29 口径归零。
  没有整理期公告而退市的证券（吸收合并、1 元退市）不假设归零：持有人得到什么没有证据，持有它的候选停下记 FAILED 并点名。
  账本每日从 2026-05-19 重算，所以规则也作用于过去的交易日。缺少整理期证据时三个候选都不运行，不当作“没有整理期证券”。
  登记时的面板上（空洞回补前），148 个信号日中 S1 有 5 日目标持仓不同（2026-06-23 → 07-09，涉及 002808.SZ、300029.SZ），
  S2/S3 为 0 日；没有持仓需要归零；三个候选都能运行。整窗重打分后（面板 `ec3904cc…`）的同一比较：结果相同，S1 5 日 / 6 个持仓位，S2/S3 0 日。
  2026-12-25 重算（补全后的分数，行情至 12-24，151 个信号日）：S1 6 日，S2 15 日（002898.SZ、603081.SH、603535.SH），S3 0 日。
  **方向**：S1 不再持有 300029.SZ 至退市，避免了一次归零，对 S1 有利；对 S2 方向未知，对 S3 目前没有影响。
  **最终裁决的口径（先于任何业绩读取登记）**：主要结果是执行该规则的账本，即冻结时的规则；同时报告不排除、按归零计的结果
  （把 `EXCLUDE_DELISTING_PERIOD` 置空后从窗口起点重算，2026-12-23 已验证三个候选都能跑完）。同一候选的两个结果裁决不一致时，按较差的一个记，不得宣称通过。
  生效于本改动并入 main 后的第一次运行；此前每日的 FAILED 记录保留。
  **S4（2026-12-24 补登，先于任何业绩读取）**：冻结时 S4 同样选不到整理期证券（当时标为 ST），所以按同一规则处理，第二结果也相同。
  项目所有者 2026-12-25 确认（“Yes, same rule”）。它在首读时批量生成；重放脚本已加上这条规则，与 S1–S3 用同一函数、同一证据。
  面板到 2026-12-24 为止，窗内有 5 只 / 75 个信号日行处于整理期。在不倾斜与各分量按上限倾斜的四种权重下，有这条规则时选中 0 行，没有时选中 27 行
  （10、0、10、7；质量还没有数据，按它倾斜等于不倾斜）。只看分数与可交易状态，未读取收益；证书两个数都记。
- **D-F4 冻结后的模拟器变化（补登；原记于 HISTORY Cycle 32，审计 F6）**：冻结（2026-07-13）之后加入的公司行动、退市归零、红利税、敞口选项
  和停牌显式行，使 FRESH NAV 与冻结时的 runner 不逐位相同；目标权重与 `weights_hash` 不受影响。最终裁决必须列出这一偏离。
- **D-F5 涨跌停标志更正（项目所有者 2026-12-23 决定；决定与登记前未读取任何候选业绩）**：窗内 734 个标志与规则不符。
  舍入 159 个：旧代码把涨跌停价按 half-to-even 而非四舍五入到分（漏记跌停 154、虚增涨停 5）；涨跌幅 575 个：多为主板 ST 在
  2026-07-06 改为 10% 后仍按 5%，或 ST 状态事后更正而标志未重算（虚增跌停 358、虚增涨停 203、漏记跌停 9、漏记涨停 5）。
  `scripts/recompute_limit_flags.py --apply rounding,band` 只改这 734 格，此后新写入的行统一四舍五入；收盘价在涨跌幅之外的 160 行
  与未解释空洞后的 5 行保持原值。模型分数不读这些标志。对目标持仓：S1 148 个信号日中 1 日（2026-07-01，000972.SZ 换下 600715.SH），
  S2/S3 为 0；成交日的可交易性改变的订单：S1 2,608 笔中 2 笔（2026-06-25 卖出 002496.SZ、2026-07-31 买入 600892.SH，原先都误记为不可成交），
  S2/S3 为 0。2026-12-23 19:08 JST 已应用：面板 sha256 `ec3904cc…` → `ad08e1e2…`，与原面板逐格比较只差这 734 格。旧标志逐行存于
  `runtime/archives/audits/cycle33/limit_flags/changes.csv`。
  **最终裁决的口径（先于任何业绩读取登记）**：主要结果用更正后的标志，同时报告用旧标志重算的结果；同一候选的两个结果裁决不一致时，按较差的一个记。
- **D-F6 深市 ST 登记的限时后备（项目所有者 2026-12-24 决定启用，上限 10 个交易日；决定与登记前未读取任何候选业绩）**
  - **做什么**：`www.szse.cn` 读不到时，用公告加每日名称快照推算每只股票是否 ST，最多代替 10 个交易日，三市一起。
    当天任何一项检查不满足，就不发布，和现在一样没有新行情。规则：预注册 `ENG_ST33` 与修正案 A3、A4；只影响 2026-12-22 起的新行。
    第 10 个交易日是 2027-01-05。1 月初可能拒绝发布：一个月内还没有任何公告时按规则拒绝。
  - **影响什么**：ST 状态决定盲测账户能选、能买哪些股票；2026-07-06 起不再改变涨跌停幅度。
  - **出错的可能**：用满 10 个交易日，至少出现一行错误的机会约为 1/20。这是统计审计员对修正后规则的粗略估计：只算深市约 4%，
    三市合计约 6%。不作独立性假设的上限要高得多：按全部 100 个回放交易日为 26%，只按有名称快照的 20 日为 78%（两者只含深市）。
    回放本身：深市 100 个交易日、289,400 行，0 错行，25/25 次变更当日正确。沪/北没有独立的登记可以核对。
  - **错了会怎样**：登记恢复之前没有人看得出来。恢复后逐行核对，有一行不同后备即停用，面板更正并整窗重算。
  - **不启用的后果**：登记恢复之前三市都没有新行情，也没有盲测下单。
    本次中断：A4（收盘快照的简称作为当日证据）之后，12-22、12-23 两日盲测面板的每只股票都有状态，启用后补齐程序可以取回行情。
  - **裁决的口径（先于启用与任何业绩读取登记）**：
    1. 后备用过的每个交易日和每一行（三市）逐一列出；这样的交易日称为后备日。
    2. 盲测的最终裁决算两次：一次用全部交易日；一次把后备日的日收益从候选和基准的序列中同时去掉，持仓路径不重算，其余不变。
       同一候选的两个裁决不一致时，按较差的一个记。
    3. 核对发现有错行时，除更正后整窗重算的结果外，同时报告按当时未更正的行得到的结果；裁决不一致时，按较差的一个记。
    4. 只要还有一行后备数据（不论哪个交易所）没有核对，就不作裁决。
  - 决定：启用，上限 10 个交易日；项目所有者；2026-12-24。最早从 2026-12-25 06:00（JST）的行情更新起生效；深市登记当天能读到时不使用。
- **D-F7 盲测分数一直缺输入（2026-12-24 发现；登记前未读取任何候选业绩；整窗重打分：项目所有者 2026-12-25 同意）**
  - **缺了什么**：
    (a) 11 个公式因子，short 用其中 1 个（共 22 个输入），long 用 10 个（共 90 个）。定义文件
    `runtime/reports/v8/discovery/eval_v87/accepted_definitions.json` 于 2026-08-17 00:40 JST 随整个目录移入
    `runtime/_VOID_pre_round20_backtests/`；2026-12-22 19:02 JST 主管把它作为作废回测删除，没有先查每日打分是否还读它。
    打分程序把缺失的因子当作空值，不报错；日志照写“synthesized: 18 columns”，那是需要的个数，不是算出的个数。
    (b) 沪深 300 的 5 日收益（只有 long 使用）：来源文件止于 2026-05-18，程序沿用最后一个值，窗口内每个交易日都是 −0.024183
    （实际在 −0.054 与 +0.057 之间）。其余 25 个指数、商品、国债输入在同一天内对所有股票相同，排名后不起作用。
    （训练集中有 1,013 / 6,224,577 行的指数值取自别的日期，其中 1,005 行取自之后、最多 67 天；占 0.016%，与实时打分无关。）
  - **哪些分数**：(b) 从窗口第一天起。(a) 移走文件之后的第一次打分是 2026-11-25；从那时起每次补完行情都整窗重打分（最后一次是 D-F1），
    所以现存的 148 个信号日全部受影响。7–8 月的分数当时用到了全部公式，没有留档，只留下当时的下单记录。
  - **为何没有发现**：一致性证书（2026-07-14）没有绑定输入与代码，每次运行都凭旧证书通过。用这些缺失的输入在黄金窗口
    （2025-06-02 → 08-29，64 个交易日，日内秩相关中位数，下限 0.99）重算：合成 0.99477、short 0.99731、mid 0.99801、
    **long 0.97152，不合格**。按冻结规则，这样的分数本不应使用。只看分数的 0.99 看不见其中一半：只冻结指数时 long 仍有 0.99318，
    short 缺它的公式时仍有 0.99731。
  - **怎样找回**：6 月的搜索是带种子的。用当时的代码和数据重跑种子 1729、2027、4096，25 代记录与当时日志逐行相同。18 个公式的来历：
    7 个没有丢；9 个在重跑的最后名单里；1 个在种子 1729 最后一代的候选里；1 个（`llm_liquidity_discount_reversal_062`）不在重跑结果里，
    是对照存下的数值重建的。认定依据都是数值，每个公式 397,161 个（2024 年上半年，117 个交易日）：丢失的 11 个用行情面板的行计算，没有丢的 7 个 `llm_*`
    用训练集自己的行计算，与存下的数值秩相关均为 1.0（`synth_002_001` 须从 2018 年起算，历史较短时为 0.99936）。
    打分只用行情面板；它比训练集多出 ST 行，这 7 个含截面排名，因此略有不同：
    日内秩相关中位数 0.9907 至 0.9999（单日最低 0.922），黄金窗口最低的两个为 0.974、0.978；7 月的证书也含这一差别。
    没有评估新候选，不增加试验数。定义现在在 `configs/v89_factor_definitions.json`。
    补全后黄金窗口：合成 0.99883、short 0.99786、mid 0.99801、long 0.99696；按 7 月证书自己的合成公式为 0.99903 / 0.99871（中位 / 最低），与证书相同。
    重写后的打分程序在相同输入下与旧程序的 218,828 个分数逐位相同。通过不等于持仓相同：黄金窗口内每日前 10 名与存下的分数相同的，
    合成 79%、mid 77%、long 80%。
  - **影响（在草稿目录试算，只看分数与目标持仓）**：与现用分数相比，日内秩相关中位数 short 0.99941、mid 1.0、long 0.97774（最低 0.9673）。
    目标持仓不同的信号日：S1 66 / 148（73 / 1,480 个持仓位）、S2 148（692）、S3 148（562）；其中只因 (b)：S1 0、S2 124（242）、S3 138（237）。
    S4 在首读时用三个 sleeve 的分数重放，同样受影响。
    旁证：7–8 月的下单记录（16 个信号日，每候选 160 个名字）与补全后的目标持仓相同的有 S1 112、S2 103、S3 117 个，
    与现用分数的相同的有 112、63、99 个。S1 其余 48 个差别中，19 个来自 D-F8 回补的行，7 个在冻结时的 ST 名单上（1 个两者都是），
    其余多为第 10 名前后的名次变化。
  - **今后**：
    1. 模型、公式和存下的分数的哈希登记在 `configs/fresh_scoring_inputs.json`，有一个改变就不打分；该文件没有写明项目所有者同意
       （`enabled` 为 true 并附决定原文），也不打分。
    2. 任何输入缺失、超过九成的股票没有某个输入、指数缺某个交易日，打分即停止。（训练数据中，正常情况下最多有 80% 的股票没有某个输入：
       alpha094 最初的几天；2021 年以来最多 64%：2024-10-10 大涨之后的 alpha026、gtja005，数值本来就没有定义。）
    3. 证书逐项核对 102 个输入（日内秩相关中位数 ≥ 0.95，今天最低 0.959；沪深 300 收益逐行相等；任何一天至少算得出 95% 的训练数值，
       今天最低 98.6%，因为秩相关看不见缺失的股票），再核对分数（≥ 0.99，不变）；
       绑定代码、包版本和上述登记，代码改变后先重新检验。账本逐日记下所用的证书和输入。
    4. 每行分数带所用输入的编号，不同输入的分数不能放进同一个文件。
  - **重打分（2026-12-25 获准）**：决定写进该登记文件并提交，随即运行 `fresh_blind_daily.py --rescore`：整窗一次重算，成功后才替换，
    旧分数自动留档 `runtime/paper/fresh_blind/daily/scores_with_other_inputs/<时间>/`，留档的每个文件的 sha256 写入当日的账本记录。
    中断后重来而留下几份时，只用最早的、两个文件都完整可读且都没有输入编号的一份。没有成功的整窗重算一直有效：之后每次运行都重算整窗，直到成功。（2026-12-24 的文件：合成 `ecc0d666…`、sleeve `b643b289…`；此后每日追加新的交易日。）
    **最终裁决的口径（先于任何业绩读取登记）**：主要结果用补全后的分数，即冻结时的定义。第二结果：切换之前的信号日用当时生效的旧分数
    （留档文件所含的每一日），切换之后用补全后的分数。方向未知。合并规则见下面“怎样合并”。
  - **已执行（2026-12-25 01:27–01:35 JST，合并提交 58012ef）**：
    新证书：合成 0.99883、short 0.99786、mid 0.99801、long 0.99696（下限 0.99；单日最低 0.99377），
    102 个输入的最低相关 0.95891，每日至少算得出 98.6% 的训练数值。输入编号 `166c674550b3209f`。
    155 个交易日（2026-05-08 → 12-21）534,302 行一次算完，没有缺值；与 12-24 的试算逐位相同，所以上面“影响”一条的持仓变化就是实际的变化。
    旧文件留档 `daily/scores_with_other_inputs/20261225_013540_486229/`，哈希与上面登记的相同，并写入账本记录 `d04a4cd2432b2d81`；另存一份，连同 7 月的证书，于
    `runtime/archives/audits/cycle33/lost_inputs/in_use_until_20261225/`。行情停在 12-21，所以这次没有生成下单记录。没有读取任何业绩。
- **D-F8 断供股票的回补（补登；2026-11-26 已应用，2026-12-24 统计审计发现没有登记；登记前未读取任何候选业绩）**：
  旧的补数程序只续供面板最后一日还有行情的股票，其余从此没有新行情：05-19 已缺 5 只，7 月分几批增加（07-03 47 只，07-21 150 只），
  08-04 起约 360 只，直到 11-24。
  `scripts/backfill_fresh_trailing_symbols.py` 补入 30,968 行（129 个交易日，2026-05-19 → 11-24；每日最多 362 只，中位 361 只，约占当日股票的 9.9%，
  其中 ST 行 4.0%），来源标为 `tickflow_backfill_trailing`。性质与 D-F1 相同：补的是当时真实存在而没有取到的行情，规则不变。
  影响（去掉这些行重新打分，只比较目标持仓）：S1 112 / 148 个信号日（208 / 1,480 个持仓位）、S2 130（388）、S3 147（506）；
  其中直接换入回补股票的有 87、48、78 个持仓位，其余是名次随之移动。没有第二结果：首读以面板完整为前提，缺这些行的面板不允许读取
  （D-F1 同理）；裁决时必须列出。
- **D-F9 S4 目前不能读：持仓代码已失效，质量分量没有窗口内的数据（2026-12-25 发现；登记前未读取任何候选业绩，S4 在窗口内没有任何结果）**：
  - **持仓代码**：冻结的 `scripts/analysis/regime_weight_meta.py` 只为四个历史折建持仓，并调用 2026-08-11（#119）已删除的 `_apply_delay`，现在运行就报错。
    2026-07-23 的证书只核对学到的权重，所以仍写 READY。改正：冻结文件不动，`scripts/s4_batch_replay.py::positions` 对任意窗口重复那几行；
    证书要求它在四个折上与冻结 `main()` 当场建出的持仓逐值相同（2026-12-25 试算：四折全部相同；四折的平均持有天数 9.54、9.59、9.47、9.70 也与 2026-07 证书里的数字相同）。首读时由 `--first-read` 生成窗口内的持仓；隔离未解除或
    `fresh_blind_status.py` 还有异议时拒绝，此前学习器不读窗口内的任何收益。
  - **质量分量**（ROE、净利率、毛利率的名次平均）读 `tickflow_fin_features.parquet`：止于 2026-05-15，没有程序续更，窗口内 148 个交易日没有一个值。
    冻结规则把缺值当作 carrier 自己的名次，所以不会报错，只会悄悄变成另一个组合：折内在“上行、低波动”状态下 τ 约 0.45，其中质量占 12%–19%；
    其余状态不用它。缺了它，折内的持仓位会变：F1 434 / 1,240，F2 128 / 1,170，F3 38 / 1,250，F4 621 / 1,610。
    证书现在要求：每个分量在窗口最薄的一天至少达到折内最薄一天覆盖率的 95%（行业强弱按“行业已知”计）；
    三个数字各自的覆盖率（计分股票中有值的占比，取窗口最薄一天）也须至少达到折内最薄一天的 95%；每个财报截止日（4-30、8-31、10-31）之后，
    三个数字各自算“有值的股票中，数值在该季度结束后更新过的占比”，最低的一个至少达到折内最低值（99.21%）的 95%，否则沿用旧财报看不出来；冻结文件的旧行逐格不变；
    主要结果和每个第二结果都能建出来。任一条不满足即写 NOT_READY，首读被拒。
  - **恢复办法**：按原定义续到首读日。原始季度表（2026-06 取得，2,842 只）已含 2026 年一季报；半年报与三季报须取自公司公告，该供应商的财务数据已无权限。
    用重叠的季度核对数值，登记后才算恢复；只续旧值而缺半年报、三季报的不算。
  - **已续到 2026-12-24（2026-12-26，ENG_S4Q35；规则与全部数字见 `docs/research/preregistrations/ENG_S4Q35_preregistration.md`）**：
    第一次验收不通过，结论不改：东方财富的重印日被当作更正日，社区源的 roe 分母不含其他权益工具，退市公司的半年报不在巨潮。唯一一次修订写于失败之后，
    也写于看过三个来源在两个新季度的比较之后；界限未改，修订登记提交后才读新的公告，没有看任何收益、IC 或策略结果。修订后全部通过，两份新样本的原文抽查 420 个数错 0
    （最先抽的样本多排除了 4 份自愿读的公告；按登记重抽、补读 67 份之后，甲组 360 个数错 0，乙组 60 个数错 0，若计 601992 的程序读数错误为 1，
    上限各 1；文件逐字节不变，见登记第 9 节）。
    文件 `runtime/data/u0/quality/v1/fin_features.parquet`（sha256 `9c692bba2d7945b5…`，6,023,383 行，2,842 只），2026-05-15 及以前逐格相同；
    截止日之后更新过的占比最低 99.46%（要求 94.25%）。S4 在证书给出 READY 之前仍不读取；首读之前还须续到最后一个交易日，其间的更正公告按同一规则读入。
    2026-12-26 第一次查更正：数据逐字节不变，程序改读 `quality/looked_2026-12-26`；只对最后打分日不晚于 12-25 有效，首读之前须再续写一次（见登记第 9 节）。
  - **做不到时（建议；须由项目所有者在读取任何业绩之前确认）**：以第一次打开业绩的时刻为准。那时质量仍未恢复，S4 就记“不可评估、未通过”，照样计入试验次数，
    不得在质量缺失的情况下读取，以后也不得在本窗口补读（即使数据后来恢复）；S1–S3 照常首读，它们之间的 PBO 用三个候选（S0 是基准，不进 PBO 矩阵）。
    这偏离预注册“全部候选都有决定”一条。所以目前 `fresh_blind_status.py` 只要 S4 未就绪就拒绝所有人；确认之后才登记这一偏离，并让它读取该决定。
  - **没有预热，就此固定**：窗口内的分数从 2026-05-19 起算，S2–S4 的 EMA 当天冷启动（S2/S3 自 2026-07-18 起一直如此）；冻结的折提前 5 个（F1–F3）或 96 个（F4）交易日开始。
    用 05-08 起的分数预热会改变 S4（质量缺失、不看收益的试算）148 个信号日中的 121 日、1,480 个持仓位中的 163 个。首读按冷启动计算，不再改变，也不另报。
  - **学习器读到哪些收益**：冻结的定义用每次 refit 前 11 个交易日为止的全部历史 IC，因此首读时也包括已用过的留出窗 2025-09-01 → 2026-05-18 和盲测窗口本身。
    它们只决定权重，不用于选择或评估。`--first-read` 在读第一个收益之前写一条访问记录（`runtime/state/holdout_access_log.jsonl`，2025-09-01 起），
    记录之前先用固定权重把各份持仓试建一遍，能出错的先出错。
  - **首读的顺序，全部在同一份面板上**：① 最后一次每日任务跑完后，停掉 crontab 里的定时任务，直到第 ⑥ 步结束才恢复（只是“不去运行”不够：06:00 的任务会加进新的一天，
    中断的首读就再也不能重来）；② `s4_batch_replay.py` 出证书，`fresh_blind_status.py` 没有异议；③ 在本账本登记首读并提交；④ 再出一次证书：它记下提交号和全部输入的 sha256，
    首读只接受同一提交、同样的输入；⑤ `s4_batch_replay.py --first-read` 建 S4 的持仓；⑥ 全部候选的全部结果跑到底，然后打开业绩。
    ①–⑤ 须在最后一次每日任务之后四天内做完（`fresh_blind_status.py` 只接受四天以内的最近一次运行）。②–④ 任何一步不通过，可恢复定时任务并从①重来；此时没有读取任何收益。
    ③已提交而④不通过时，恢复定时任务之前先恢复隔离并提交。
    停掉期间，每天仍手工运行 `scripts/u0_st_forward.py snapshot`（当日的全市场简称，事后取不到；不是首读的输入）和收盘快照的采集。
    第 ⑤ 步运行时占住每日任务与 06:00 链的锁，写出持仓之前再核对一次输入。S4 自己的访问记录是首读的一部分，不算此前的访问（只认本脚本、从 2025-09-01 起的记录，
    别的程序写同样的理由仍算访问）。它只能运行一次；唯一的例外：上一次在 `positions` 目录出现之前中断，可以在原目录、
    用逐字节相同的输入与同一提交重来，每次的记录都保留并在裁决时列出；中断留下的半成品（`positions.partial`）不得读取。
    持仓旁边存有最后一个交易日、提交号、软件版本、全部输入的 sha256（`made_from.json`）和学到的权重（`weights.json`）；全部候选都评估到这同一个最后交易日。
  - **第 ③ 步之前还须有的**：首读的评估程序（S0–S4、全部结果、8/15/25 bps、全部闸门，含 DSR 的 N 与 PBO 的分块）须在③之前写好、经独立审计并提交，且用窗口之前的数据试跑通过。
    它只接受 `made_from.json` 所列的提交、输入与最后交易日。③同时写明最后交易日，并在同一提交中解除隔离（`configs/quarantined_windows.json`，须所有者明确同意）。
    ⑤开始后不得撤回、推迟或更换任何候选；业绩打开之前，不得查看或报告 `weights.json` 与持仓。
  - **⑤或⑥因程序错误中断时**：只可修正使它中断的错误，须先登记原因与差异、经独立审计并由所有者同意，再以新提交重来；全部记录保留并在裁决时列出。修正不得改变任何规则、参数或输入。
    ⑥中断而只修正评估程序时，S4 的持仓不重建；登记写明建持仓的提交与评估的提交，评估程序核对两者。
  - **首读一次建好全部持仓**：主要结果与第二结果 D-F3（不排除整理期证券）、D-F5（旧涨跌停标志，恢复登记的 734 格）、D-F7（切换前用旧分数）、D-F10（应用之后：旧 ST 状态、旧标志与随之重算的分数）各一份，
    在打开任何业绩之前全部写出。不倾斜时与主要结果不同的信号日为 15、0、151（共 151 个）。
    D-F6 去掉后备日的结果不需要另建持仓；若后备曾有错行，“按未更正的行”一份需要另建（ST 状态决定能选谁），程序会停下，补上之后才能首读。目前后备没有用过。
- **D-F10 第二来源：沪市 6 只的缺失日线与沪市的带日期 ST 状态（2026-12-26 登记；尚未应用，须项目所有者同意；登记前未读取任何候选业绩）**：
  - **错在哪里**：自窗口第一天起，(a) 沪市 6 只缺 255 根日线（600037、601958、603156、603366、605116 各 48 根，05-19 → 07-24；600636.SH 整理期 15 根，06-01 → 06-22），
    因为没有带日期的 ST 证据就不补；(b) 沪市 2026-05-19 → 07-24 的 70,224 行 ST 状态取自当期快照，254 行（13 只，39 个交易日，06-01 起）因此误标为 ST。
    方向都是 ST → 非 ST，没有反过来的。随之改变 35 个标志：涨停 16 个（8 只）、跌停 19 个（9 只），都由“是”变“否”。其中 5 只（600193、600421、600599、600608、600696）的 75 行处于退市整理期。
  - **证据**：日线出自认证面板 r29，与另两处文件一致（ENG_DATA34）；ST 出自 `st35/st_evidence_sse.parquet`（`7fa0f9be…`，两个来源一致，另抽 120 个日期核对公告，全部相符，ENG_ST35）。
    其中一个来源写明“仅供所有者个人研究使用，不得公开或再分发”：能否用于此处由所有者决定，证据文件与由它得出的面板不得提交或外传。
  - **试算（2026-12-26，在草稿目录的副本上，只看分数、目标持仓与可交易状态）**：代码 `b36f1278`，面板 `660c8525…` → `16d7ea99…`（至 12-24）。先用未改的面板整窗重打分，
    544,680 行与现用分数逐位相同，然后才比较。
    1. 目标持仓不同的信号日与持仓位（共 151 日、1,510 个；S4 的学习器没有在窗口上运行，用四种固定权重代替）：

       | | 合计 | 先只加 255 根日线 | 再改 ST 与标志 |
       |---|---|---|---|
       | S1 | 19 日 / 19 | 15 / 15 | 8 / 8 |
       | S2 | 150 / 305 | 149 / 294 | 31 / 31 |
       | S3 | 123 / 149 | 123 / 149 | 0 / 0 |
       | S4 不倾斜 | 150 / 305 | 149 / 294 | 31 / 31 |
       | S4 全倾斜于 d1 | 145 / 195 | 39 / 39 | 125 / 167 |
       | S4 全倾斜于质量 | 132 / 262 | 132 / 251 | 11 / 11 |
       | S4 全倾斜于行业强弱 | 141 / 277 | 141 / 277 | 0 / 0 |

       6 只股票自己从未入选；254 行中入选的只有 S1 的 2 个（600892.SH、603721.SH）。其余都是别的股票的名次随之移动，再由最短持有 10 日延续：S2 新开的仓 161 次中 46 次不同。
       日内秩相关最低 short 0.99936、mid 0.99843、long 0.99942；多出 509 行分数。
    2. 可交易性改变的订单：S1 2,638 笔中 2 笔，原先误记为不能买，现在可以（2026-06-11 买入 603721.SH、2026-07-13 买入 600892.SH）；S2、S3 和 S4 的四种权重为 0；没有一笔由可变为不可。
    3. 完整性由 INCOMPLETE 变为 COMPLETE：INTERIOR_HOLES 240（5 只）→ 0，STOPPED 1 只 → 0，ST_PROVENANCE 未证实 70,224 行 → 0，最薄一日覆盖 0.998357 → 1.0（补入行中 600636.SH 06-01 收盘价在涨跌幅之外，没有计算标志）。健康检查只有 `panel_integrity` 一项改变（FAIL → OK），
       其余 12 项相同。`fresh_blind_status.py` 的“面板不完整”一条读的是最近一次运行的记录，要到应用后的下一次运行才消失；它的其余各条不变。
    4. 处于整理期而有分数的行由 75 行 / 5 只增至 165 行 / 11 只，任何一个候选都没有选中其中一行（D-F3 的规则）；没有这条规则时，S4 的四种权重共选中 37 行（原 17 行）。
  - **为什么日线也改变 05-19 之前的分数**：打分程序只计算在所打分的日子里至少有一根日线的股票，连同它们此前 420 天的历史。600636.SH 原来止于 2026-04-29，补上 6 月的行情后，它 4 月的历史也进入了各日的截面排名。
    **分数的股票范围（先于任何业绩读取登记）**：主要结果中，交易日 t 的分数只用 2026-05-08 至 t 之间已有日线的股票及其历史。做法：以每个“此前有历史、窗内首根日线晚于 05-08”的股票的首日为界分段，每段用 `--start 2026-05-08 --end <该段最后一日>` 打分，只取该段的日子；最后一个界限之后与整窗重打分相同。D-F10 的第二结果用同样的分段；D-F7 的旧分数不变。整窗一次打分会让早先的日子用到“某股日后复牌”，不作主要结果；两者目标持仓不同的日数与仓位数登记，不看业绩。
  - **按段打分的实现与登记（2026-12-26；只看分数与目标持仓，没有读取收益）**：程序 `scripts/score_segments.py`（9d330d33 起），冻结的打分程序未改。现用面板有 14 只这样的股票、10 个界限（05-11、05-12、05-13、
    05-20、06-01、06-08、06-18、06-23、06-26、07-07），共 11 段；更正后的面板多一只 600636.SH（06-01），界限相同。在草稿目录里把两个面板从 05-08 到 12-24 各按段重打一次。
    1. 目标持仓不同的信号日 / 持仓位（共 151 日、1,510 个；S4 用四种固定权重）：

       | | 现用面板：按段 对 现用分数 | 更正后的面板：按段 对 整窗一次 | 更正后按段 对 现用分数 |
       |---|---|---|---|
       | S1 | 0 / 0 | 0 / 0 | 19 / 19 |
       | S2 | 0 / 0 | 10 / 10（最后一日 06-01） | 150 / 305 |
       | S3 | 0 / 0 | 10 / 10（最后一日 06-01） | 123 / 149 |
       | S4 不倾斜 | 0 / 0 | 10 / 10（最后一日 06-01） | 150 / 305 |
       | S4 全倾斜于 d1 | 0 / 0 | 0 / 0 | 145 / 195 |
       | S4 全倾斜于质量 | 0 / 0 | 0 / 0 | 132 / 262 |
       | S4 全倾斜于行业强弱 | 141 / 166 | 0 / 0 | 141 / 277 |

       行业强弱一格：名次很小的移动由最短持有 10 日一直延续到末日。D-F10 的试算（最右一列）与整窗打分时相同。
    2. 分数：行数相同（544,680 / 545,189）；07-06 及以前的 41 日有差别，07-07 起逐位相同。日内秩相关最低 0.99813（现用）/ 0.99788（更正后），都在 05-08 的 mid。
       核对：从现用面板的副本里真的删去 t 之后的全部日线，再用冻结的打分程序打分，t = 05-15、06-24、10-15 的分数与按段的相同（最大差 1.5e-7，是网络的分批误差；后两日为 0）；与整窗一次打的分数，05-15 最大差 0.128。
    3. 每日追加的运行也有同样的问题，规模较小（没有测量）：一次补打几个新交易日时，其中较早的一日会用到较晚一日才复牌的股票；只打一日时，用的是当日有日线的股票，也不是上面的规则。
       这里不另行修补：追加的行在 `scored_to` 列为空，06:00 链每天按段重算整窗时换掉，首读之前最后一次整窗重打分一并消除；只要还有一日是追加的，或 `daily/rescore_due` 还在，首读就被拒绝。
  - **裁决的口径（先于任何业绩读取登记）**：主要结果用更正后的面板和在它上面算出的分数。第二结果：254 个 `is_st` 与 35 个涨跌停标志照旧，分数随之重算，其余与主要结果相同；
    这 39 个交易日用重算的分数，其余交易日用主要结果的分数（两者只差网络的分批误差，已见最大 1.5e-7）。255 根日线没有第二结果（同 D-F1），裁决时列出。按下面“怎样合并”，取较差的裁决。
  - **怎样保存**：应用并整窗重打分之后运行 `scripts/state_before_second_source.py`（以后每次整窗重打分之后再运行一次）：旧单元格逐格、补入的日线、照旧状态的分数，连同 sha256 写入
    `runtime/archives/audits/cycle33/second_source_before/`。`scripts/s4_batch_replay.py` 据此建出 S4 的第二结果；面板已应用而没有这个文件夹，或者相反，证书一律 NOT_READY。
    已在副本上试建：四种固定权重下，S4 的主要结果和四个第二结果都建得出来，本条的一份与“只加日线”的持仓完全相同。S1–S3 的由首读的评估程序用同一份文件建。
  - **面板完整不等于可以首读**：其余条件（D-F9 的顺序、评估程序、分红送转、所有者对隔离的决定）不因此满足。命令的顺序与撤回见 OPERATIONS.md。
- **怎样合并以上各条（2026-12-24 登记，先于任何业绩读取；各条中“按较差的一个记”按此计算）**：
  1. 主要结果：现行规则、更正后的数据、补全后的分数，算一次。
  2. 第二结果：逐条各算一次，每次只改这一条，其余与主要结果相同，不算各条的组合。有第二结果的是 D-F3（不排除整理期证券，按归零计）、
     D-F5（旧涨跌停标志）、D-F6（用过后备时：去掉后备日；有错行时：另用未更正的行）、D-F7（切换前用旧分数）、
     D-F10（应用之后：旧 ST 状态、旧标志与随之重算的分数）。
     （2026-12-25 补充，先于任何业绩读取）每个第二结果把这一条改动同时用于全部候选和 S0，超额、DSR 与 PBO 都在该结果内部重算；试验次数不因此增加。
  3. 候选是否通过，以主要结果和全部第二结果中最差的一个为准：有一个不通过，就不通过。有一个算不出来，就不作裁决，先查明原因。
     （2026-12-25 补充）“算不出来”逐个候选适用，但 PBO 与 DSR 要全部候选，所以任何一个候选的任何一个结果没有跑完，谁的业绩都不打开。
     唯一的例外是 D-F9 所说的 S4：公司财务数据没有恢复时，它记未通过，不拖住 S1–S3。
     为免看过主要结果才去查原因：打开任何业绩之前，先把主要结果和全部第二结果各跑到底，只报告跑完或没有跑完，不报告任何数字。
  4. S3 与 S4 的比较、通过者之间的排序，只用主要结果；第二结果照样列出，不改变比较和排序。
  5. 第二结果在读取之前就已固定，只能把“通过”变成“不通过”，不能反过来；所以不违反 `configs/preregistered_evals.json` 的“每个候选只评估一次”。
  6. D-F1、D-F2、D-F4、D-F8 与 D-F10 的 255 根日线没有第二结果，裁决时逐条列出。
- **冻结日期（2026-12-26 补登）**：S2–S4 于 07-06 → 07-10 形成，由 19e05f43 冻结（2026-07-10 18:41 JST，收盘后）；S1 是 07-03 起的生产配置，07-13 与十三道闸门一同预注册（d444872c，19:49 JST）。窗口首日 05-19 早于冻结 38 个交易日；05-19 → 07-02 的行情 07-04 已在盘上（2ae9b51a），隔离自 07-03 生效（d4c88183）。选择所用收益止于 2025-08-29，没有发现读取记录；但 git 不能证明没有人看过行情。所以前 38 日是“隔离中的样本外”，不是冻结之后的前向；07-13 起才是（到 12-24 为 113 日，不足 120）。窗口、闸门与 120 日的计数照登记不变。首读对 S0–S4 的每个结果分列两段（05-20 → 07-10、07-13 → 末日）的净收益、15 bps 净超额与最大回撤，不作裁决，N 不变。只向严的例外：通过全部闸门而 07-13 起的 15 bps 净超额 ≤ 0 的，记“通过，冻结之后未证实”，不得上线。
- **首读十三道闸门的算法（2026-12-26 登记，先于任何业绩读取，也先于评估程序；界限一个未改，只写明怎样算）**：
  1. **共同口径**
     - **交易日**：第一个信号日 2026-05-19，第一个成交日 05-20。收益序列从 05-20 到 `made_from.json` 的最后交易日，共 T 个（到 12-24 为 150 个）。
     - **净值**：起点是 05-19 收盘时的 1,000,000 元，第一天的成本计入收益和回撤。8、15、25 bps 各跑一次，目标持仓相同；没有写明滑点的闸门一律用 8 bps（同 H-008、H-015）。
     - **年化**：净值倍数^(244/T) − 1。超额 = 候选年化 − S0 年化（算术差，按交易日，不按日历日）。逐日超额 = 候选日收益 − S0 日收益。
     - **S0**：信号日 s 可选的全部计分证券等权，从 s+1 收盘持有到 s+2 收盘，无成本，每日重新等权。可选的条件与候选用同一函数（非 ST、未停牌、未涨停、不在整理期）。05-20 的收益为 0。
       有停牌证据的证券当天收益记 0；没有证据而缺价的不计入当天均值并逐一列出，任何一天超过 1% 即算不出来。冻结清单另写了“按 `baseline_protocol` 惯例”（面板全部股票），
       两处不一致，以 `configs/preregistered_evals.json` 的“可选”为准；全部股票等权只列出，不作裁决。
     - **分红送转**：候选（含红利税）与 S0 都按含分红送转计（GOVERNANCE R3）。盲测面板目前没有这些列，`runtime/data/u0/pit/corporate_actions.parquet` 止于 2026-08-03。
       须在第 ③ 步之前续到最后交易日、接入评估并单独登记偏离；没有做到，不得首读。
     - D-F3 的第二结果里，S0 也不排除整理期证券：信号日 s 可选、s+1 有收盘价、整理期在 s+1 结束随即退市的，s+2 的收益记 −100%，计入均值；它有带日期的证据，不算缺价，不计入 1%。s+1 已无收盘价的视为没有买入。没有整理期公告而退市的，仍按缺价处理并计入 1%。
  2. **折**：H-008 的一折是一段连续的 115–159 个交易日，三个界限都是对这样的折定的，所以不切成月或 20 日小段。
     折数 K = max(1, ⌊T/115⌋)，把 T 个交易日从头起依次切成 K 段，长度最多差 1，多出的天归前面的段，没有不完整的末段。T < 230 时整个窗口就是一折。
     - **亏损折占比 ≤ 40%**：折内净收益（绝对，不是超额）< 0 为亏损折。K = 1 时即整窗不得亏损。
     - **回撤**：每折以该折第一天之前的收盘净值为起点并计入峰值。各折最大回撤的中位数 ≤ 20%，最差一折 ≤ 30%；另外整窗最大回撤也须 ≤ 30%（防止跨折的回撤漏算）。K = 1 时三者是同一个数，即须 ≤ 20%。
  3. **PBO ≤ 0.25**（全体一个数，不通过则谁都不通过；通过不单独作为依据）
     - CSCV，S = 8，70 种划分。先去掉最前面的 T mod 8 个交易日，再切成 8 个等长块。
     - 列为 S1–S4 的逐日超额（8 bps），S0 不进矩阵；指标为日均值（所以减不减 S0 结果相同）。
     - 每种划分取样本内最好的一列，w =（列数 − 样本外名次）/（列数 − 1），并列取平均名次；w ≤ 0.5 即计为过拟合（正好在中位也计）。
     - 逐日超额相关系数 > 0.99 的候选视为同一个，只留编号最小的，再算一次；两次取较大的。合并后不足两列记为不通过。
  4. **DSR ≥ 0.95**（绝对净收益与逐日超额两条序列都须达到，8 bps，同 E1_ECON_C32）
     - Sharpe 用每个交易日的单位（均值 / ddof = 1 的标准差），只在展示时乘 √244。用全部 T 个交易日，按样本偏度与峰度修正。
     - 零假设方差 = 1/(T − 1)，不用四个候选之间的方差。
     - N = 首读登记当天下列两数中较大的一个，且不小于 147：`HYPOTHESIS_REGISTRY.md` 的全库累计（今天 117）；`trial_ledger` 的 `nonlinear_fusion` 族累计（今天 147，已含前者）。N 写进第 ③ 步的提交，此后不变。
  5. **成本**
     - 15 bps 净超额 > 0：按第 1 点，用候选的 15 bps 结果减 S0。等于 0 不通过。
     - 25 bps 衰减：（A8 − A25）/ A8 ≤ 40%，A 为候选自己的年化净收益（不是超额）。A8 ≤ 0 即不通过，不算比值。
  6. **行业与单票**（全部信号日，用目标权重）
     - 单行业：每个信号日取最大一级行业的权重，对全部信号日取平均，≤ 30%（H-008 与 H-015 的量法）。
       行业用 `sector_map.parquet` 的 `sector_level_1`（2026-05-31 快照，固定不换）；没有行业的证券全部加到当天最大的行业上。同时列出超过 30% 的天数、最高的一天，以及按收盘实际持仓的同一数字，不作裁决。
     - 单票：每个信号日每只目标权重 ≤ 10%。收盘实际权重会因涨跌略超 10%，只列出最高值。
  7. **容量**（100 万与 1,000 万元各判一次，两条都须满足）
     - 每个信号日的容量 = 10 × 当日目标持仓中最小的（0.1 × ADV20）；ADV20 为到该信号日为止 20 个交易日的平均成交额，不足 20 日或缺值的，当天容量记 0。全部信号日的中位数 ≥ 该资金；同时列出 10 分位。
     - 以该资金为初始资金、15 bps、单日成交不超过当日成交量 10% 重跑，净超额仍 > 0。
  8. **执行完整**（每个候选的每次运行，全部成交日，用 `execution_trace`、`order_audit`、`failed_order_audit`、`skipped_order_audit`、`position_history`）。以下全部成立才通过：
     - 没有 `execution_error`，每个交易日都有净值。
     - 每个失败或跳过的订单都有原因，且只能是 `suspended`、`limit_up_no_buy`、`limit_down_no_sell`、`t_plus_one_or_insufficient_available_shares`、`no_liquidity`、`insufficient_cash`、
       `skipped_below_min_lot`、`skipped_small_order`、`skipped_t_plus_one_locked`、`skipped_not_full_odd_lot_liquidation`。
     - 没有在停牌、涨停买入、跌停卖出时的成交；没有超过当日成交量 10% 的成交；成交日晚于信号日。
     - 每日净值 − 持仓市值（即现金）≥ −0.01 元。订单因上述原因失败本身不算不通过，次数照列。
  9. **PIT 与 beta**
     - PIT：`fresh_blind_status.py` 与 S4 证书没有异议，且全部输入的 sha256 与 `made_from.json` 相同。
     - beta 与 Jensen alpha：候选日收益对 S0 日收益作 OLS（无风险利率取 0，alpha × 244）；两者必须报告，alpha ≤ 0 即视为只放大 beta，不通过。
  10. **未知不算通过**：打开业绩之前，程序先对每个候选、每个结果的每道闸门只报告“算得出 / 算不出”，不报告任何数字。有算不出的，按“怎样合并”第 3 点不打开，先查原因。
      打开之后才发现某个数缺失或不是有限值的，该候选记不通过，不补算。
      “怎样合并”第 3 点只管第一次打开业绩之前；本条后半句只管打开之后，即使缺数的原因是程序错误也不补算。D-F9 的“⑤或⑥因程序错误中断时”只适用于打开之前。
  11. **第二结果**：D-F3、D-F5、D-F6、D-F7（及以后登记的 D-F10）照上面“怎样合并”，每个结果内部按本条重算全部闸门，取最差的一个；N 不增加。D-F6 去掉后备日时，折和块的边界按主要结果定，再从其中去掉这些天，T 相应减少。
  12. **怎样读“不通过”（GOVERNANCE R9）**：每个候选另报 15 bps 年化净超额的 95% 区间（与 S0 配对的平稳自助法，平均块长 10，10,000 次，种子 20261226）。
      不通过而区间上限 < 3 个百分点，结论为“关闭该配置”；其余的不通过一律为“无法判定”，不是“没有 edge”的证据。两种情况都没有可上线的策略（NO_PRODUCTION_STRATEGY）。
- **这些闸门有多大把握认出好的组合（检验力，2026-12-26 登记，先于任何业绩读取）**：用 2023-07 → 2025-08 的 519 个交易日作自助抽样（3,000 次）模拟，没有用窗口内的任何收益。
  - S2–S4 的真实净超额同为每年 30 个百分点时，其中给定的一个通过全部模拟闸门的机会约为 0.03% / 0.1% / 0.5%（151 / 240 / 480 日；0.03% 只是 3,000 次中的 1 次）；只有它一个好时为 0.1% / 0.2% / 1.4%。不看 DSR 也只有 17% / 16% / 16%，而毫无超额的也有 7% / 6% / 6%。
  - 起决定作用的是 DSR（N ≥ 147）：观察到的超额须达到每年约 73 / 58 / 41 个百分点（151 / 240 / 480 日）才能通过。
  - 超额的 95% 区间半宽为 33 / 26 / 19 个百分点。
  - 所以“不通过”几乎不能说明真实超额是否在 10 到 30 个百分点之间（GOVERNANCE R9），不得写成“没有 edge”。
  - 模拟没有包括行业、单票、容量、执行完整这几道闸门，也没有包括第二结果；它们只会使通过更难。S4 没有存下的收益，用 `B4_reb5d` 代替；S0 假定每年赚 10%。
- 候选隔离（S1/S2/S3 各自运行、各记状态）不改变任何候选的订单、资格或持仓（独立审计，合成数据验证）。

## ENG_RISK33 · 2026-12-22 · A 股风格因子风险模型 C1 — **REJECTED**（风险预测，非收益；分支 cycle33/risk-model）

- **预注册**：`docs/research/preregistrations/ENG_RISK33_preregistration.md`，先于任何估计单独提交（4abc328）；修订 A1（LW 基线同享新股规则，评分前）、
  A2（跌停日随机组合取 min(300, 可选数)，只影响 2015 扩展段）。
- **配置**：1 个（C1：市场 + SIZE/NLSIZE/BETA/MOMENTUM/RESVOL/LIQUIDITY/STREV）。C2（+ 带日期行业）见下方追加。没有调参，没有看收益。
  2026-12-23：独立审计确认 C1 拒绝；修订 A6 撤回 C3/E0（未运行），C2 评分一次（见下）。认证窗内配置总数 **N = 2**。
- **窗口 / 分级**：2018-01-02 → 2025-08-29（h=1/5/20 各 1,859 / 371 / 92 个不重叠窗口）；`walk_forward_oos`，`research_certified_panel_st_incomplete`。
  认证面板始于 2016-01，**不含 2015**；2015 用同一构建器的未认证扩展面板单独诊断，不计入闸门。
- **产物**：`runtime/data/gold/risk_model_v1/C1_r29`（manifest 标 REJECTED）；`runtime/reports/risk_model/ENG_RISK33/{C1_r29_run1,C1_ext_run1}/validation.json`。

| 闸门 | 裁决 | 关键数字（95% 平稳自助法区间） |
|---|---|---|
| G1 校准 | PASS | h=1 偏差：RND 1.011 [0.926, 1.095]、STYLE_LO 1.010、STYLE_LS 0.985、EW 1.013、CW 1.005、ACT 0.925；h=5 为 0.926–1.029；h=20 为 0.970–1.066 |
| G2 精度 | **FAIL** | QLIKE 差 vs SI：−4.36 [−5.19, −3.68] / −5.16 [−6.35, −4.10] / −5.89；vs LW：−0.144 [−0.285, −0.052] / **−0.133 [−0.326, +0.0003]** / −0.019。唯一失败项是 h=5 对 LW |
| G3 结构 | PASS | 按股票交叉验证的截面 R² 0.0914 vs 市场+beta 0.0312；差 0.060 [0.054, 0.067] |
| G4 最小方差 | **FAIL** | 模型自身偏差 0.948 / 1.019 / 1.054（通过）；日实现波动之比 vs SI 1.071 [0.990, 1.151]、vs LW **1.135 [1.079, 1.189]**，上限要求 1.05 |
| G5 压力期 | **FAIL** | 2018：1.10–1.16（通过，ACT 0.94）；2020-01-20→04-30：RND 1.42、EW 1.43、CW 1.44（上限 1.40）；2024-01/02：RND 1.95、EW 1.97、CW 1.58、ACT 1.83（上限 1.50） |

- **如何读**：对 SI 的巨大 QLIKE 优势几乎全部来自美元中性组合（SI 认为其共同风险接近零）；只看多头组合，差距小得多（h=1 RND −0.072，CW 0.000 [−0.044, 0.046]，即市值加权组合不优于 SI）。
  压力期模型仍优于或不差于两条基线，但**绝对水平低估**：2024 年初约低估一半。2020 的失败主要来自一天（1-23 收盘后到 2-03 复市，z = −7.3；剔除后 EW 为 1.11，事后描述，不改变裁决）。
  2015（未认证，诊断）：RND 1.029 [0.831, 1.210]、EW 1.032；STYLE_LS 0.78（高估）。
- **G4 失败的可能原因（描述性，非闸门）**：流通市值前 500 名中，特质收益的平均相关系数同行业 0.20、跨行业 −0.01（行业用 2026-05-31 快照，仅作归因）。模型把行业共同风险当成可分散风险，最小方差组合因此集中持有。C2 正是针对这一点预注册的。
- **停牌 / 涨跌停**：停牌日为缺失而非零收益，复牌收益按 1/√k 计入特质风险；封板收益保留在回归中；封板股不进入测试组合。把封板股放回，h=1 偏差几乎不变（EW 1.001 vs 1.013）。
  封板比例最高三分之一的日子之后，h=1 偏差 1.18，h=5 为 1.03。
- **参考（未设闸门）**：直接用组合自身历史收益的 EWMA（HS）与模型差距很小（h=1 −0.036 [−0.084, −0.001]；h=20 +0.052 [−0.017, 0.112]），它不能给出协方差矩阵。
- **C2（+ 申万一级行业，2026-12-23）— REJECTED**：G1/G2/G3 通过（G2 用更严口径：h=5 对 LW −0.136 [−0.292, −0.013]，100 个种子的中位上界 -0.0148）；
  **G4 未过**（最小方差实现波动 vs SI 0.998 [0.927, 1.072]、vs LW 1.058 [1.014, 1.098]，上限 1.05）；**G5 未过**（EW 偏差 2020 初 1.43、2024-01/02 2.30）；
  **不优于 C1**（同一组合配对 QLIKE 差 h=1 +0.022 [−0.007, +0.063]、h=5 −0.003 [−0.037, +0.039]）。
  对 HS（非闸门）：固定组合 h=1 −0.014 [−0.038, +0.008]、h=20 +0.057 [0.007, +0.106]（显著更差），自身最小方差组合 −0.086 [−0.205, +0.018]：两项都不成立。
  发布滞后 1 / 183 天的敏感性裁决相同。产物 `C2_r29`（manifest 标 REJECTED）、`C2_r29_run1/`；C1 重跑 `C1_r29_run4/` 与 run 1 逐位一致。
- **没有通过验证的模型时**：偏差最小的简单估计是组合自身历史的 EWMA（HS，半衰期 84）：|偏差−1| 均值 h=1/5/20 为 0.05/0.11/0.07，LW 0.16/0.21/0.16，SI > 1（美元中性组合）。
  这是事后排序，且只在简单估计之间成立：被拒绝的 C1 自己是 0.02/0.04/0.02。
  它仍在压力期低估（EW：2020 初 1.52，2024 初 2.32），只能作"未验证"展示。
- **代码与产物**：模型代码在拒绝后从树中删除，最后一版在提交 `6bf2555`（全历史重建约 1 分钟，故模型产物不保留）；报告与逐日评分保留。带日期行业与股本数据及其读取函数保留。
- **资源**：全历史重建 55 秒、峰值 2.4 GiB；验证 285 秒、4.2 GiB；加载 1 秒、单次分解 1.4 毫秒；磁盘 0.56 GB。
