# 研究记录 / Research Record

研究结论的**唯一摘要页**。完整台账（每个实验与假设，含失败）保存在
[`docs/research/ledgers/`](research/ledgers/)：`EXPERIMENT_LEDGER.md`、
`HYPOTHESIS_REGISTRY.md`、因子候选与 PBO/DSR 结果 CSV。引用规则见
[GOVERNANCE.md](GOVERNANCE.md) §2。

## 1. 现在能确定的事 / What the evidence supports（Round 31，数据 ≤ 2025-08-29）

| 结论 | 证据 | 信任 |
|---|---|---|
| 日频量价有**毛**截面信号：认证 r29 面板上组合 rank-IC 0.06–0.11 | R29 E1（158 去重量价因子，389 OOS 日，5 日标签）；Alpha101 隔离窗干净筛选（82 个可算、|IC|>0.02 共 28 个，最佳 alpha040 0.067） | 预注册 / 隔离窗干净，**毛收益口径** |
| **没有可以投入资金的** long-only 策略 | 唯一通过登记检验的是下一行，它还过不了多重检验。透明低波+反转 top-50 周频：−11.73%/年，Sharpe −0.59，最大回撤 74.3%，PSR 0.04；等权 +6.89%。R7 价值/质量 +4.33%、低波 +2.52%，均跑输等权 | `research_certified_panel_st_incomplete` |
| **只凭公开财报选股，成本后跑赢同一批可选股票的等权组合（不含市值最小的三成）**（FUND_C33 预注册 PASS，2026-12-26；只看这一次检验，它说明“大于零”；算上以前的试验，还不能这样说。也不是“至少 3 pp”） | +4.52 pp/年，90% 区间 [2.21, 6.85]，95% [1.73, 7.31]，115 个月。**未过多重检验**（DSR 0.73，N=78；0.54，N=381）⇒ 不得越过 R2。2021 年起 +2.21 pp [−1.49, 6.14]，可能为零；只做市值较大的一半 +2.47 pp [0.24, 4.74]，约少一半。对照不含市值最小的 30%：策略 8.91%/年，对照 4.09%/年，不计成本、含最小股票的全 A 等权 9.74%/年，策略没有超过它。最大回撤 38.8% | `research_certified_panel_st_incomplete`，2016-01→2025-08，样本已被看过，`runtime/archives/audits/cycle33/fund_c33_run/` |
| **E1 类组合成本后超额未能证明**（ROADMAP P1-1 预注册 FAIL；含义是**无法判定**，不是“没有 edge”的证据） | E1_ECON_C32：ridge top-50 周频 variant C 净 16.80%/年 vs R0（全部合格名字等权，同评估器）14.54%；超额 +2.26 pp，95% CI [−6.90, +10.63]；DSR(N=147) 0.32/主动 0.01；正超额 3/6 年；成本拖累 16.4 pp/年（毛 33.2%）。**检验力（80%，独立审计 2026-12-22）**：单看 CI 一项需真实净超额约 12–15 pp，三项同时通过约需 36 pp；真实 +10 pp 的 edge 几乎不可能通过。结论只限这一模型、top-50、周频、单一调仓相位 | `research_certified_panel_st_incomplete`，2019-01→2025-08，N=147，`runtime/research/cycle32_e1/run1/` |
| 非线性的增益很小且不稳 | E1：LightGBM 0.1088 vs ridge 0.0962（t 3.51，全期）；Round 31 复核：治理路径"线性胜出"是**原始收益 L2 目标**造成的伪影，换成截面 rank 目标后 ridge 0.073、E1 设定 GBM 0.080（+0.007，t 0.88）；该窗口仅约 34% 功效 | 描述性复现（5 次试验，已入账） |
| RL 不增加价值 | 44 次预注册运行，PPO 相对确定性账簿超额 IQM −2.35%（95% CI [−2.78, −1.94]），20/20 输 | 预注册 ⇒ **DO NOT ENABLE** |
| LLM/多 agent 推理没有可测价值 | 无任何实验显示增益；"+7 LLM 因子"在 H-029 前于前向推理中静默为 NaN；Council v2 是确定性规则 | — |
| 做T（1 分钟 OHLCV）、打板 | 做T 无可实现 edge；打板逆向选择约 −2%/板 | 历史结论，方向可信 |
| 基本面 / regime 元模型 | H-020~H-024 按预注册闸门全部拒绝；瓶颈在容量/组合/执行 | 历史结论（旧面板），方向参考 |
| 因子**风险**模型 **未通过**预注册验证，两个配置都 REJECTED（ENG_RISK33，2026-12-23，独立审计确认 C1） | 2018-01→2025-08，1,859 日，N=2。C1（市场+7 风格）：G2/G4/G5 未过。C2（+申万一级行业）：校准、精度、截面 R²（0.163）通过；最小方差组合实现波动 vs LW 1.058 [1.014, 1.098]（上限 1.05）未过；2024-01/02 偏差 2.30（低估一半以上）未过；与 C1 配对 QLIKE 差 h=1 +0.022 [−0.007, +0.063]，不优于 C1；也不显著优于组合自身历史的 EWMA。未接线；**没有可用的风险模型**（代码已删，最后一版在提交 `6bf2555`），展示时用自身历史 EWMA 并标明未验证 | `walk_forward_oos` / `research_certified_panel_st_incomplete`；`runtime/reports/risk_model/ENG_RISK33/{C1_r29_run4,C2_r29_run1}/validation.json` |

r29 标签缺结束日期造成的小偏差（2026-12 修复，见 DATA.md「标签结束日」）：此前在 r29 上做因子筛选、融合、模型对比与 E1 的
路径，会丢掉股票转 ST 或退市前最后 h+1 行的标签，即尾部的大额亏损（2025-08 之前 h=1/5/20 各 531/1,238/4,538 个；
宇宙均值因此偏高约 0.05–0.23 pp/年）。方向有利于策略，所以不能挽救 E1；E1 的训练标签读自 `full_universe`，只少 243 行（共 970 万）。

**"生产模型 = FT-Transformer sleeves"不成立**：`configs/production_blend.json` 自身记录
`likely_overfit`（PBO 0.886，27 次试验）与 `contaminated_holdout`；其训练集建在被证伪的
v7 银层面板上，且该数据集把 2026-05-31 的 231 个 ST 名字从全部历史中剔除（前视宇宙，
Round 31 D-01）。它只能被视为**历史、未验证**的产物，在认证数据上重训前不得使用。

## 2. 统计工具的校准 / Calibration of the machinery（Round 31 合成实验）

| 工具 | 结果 | 处置 |
|---|---|---|
| DSR / PSR | 零假设下 P(DSR>0.95) ≤ 2%；单位处理正确 | 保留 |
| SPA | 名义 5% 下实际 2%，功效 95% | 保留 |
| PBO | 零假设均值 0.48；阈值 0.50 让一半噪声族通过，0.25 通过 12.5% | 默认收紧到 0.25，且不得单独作通过依据 |
| HAC t（重叠标签 IC） | 持续性因子在名义 5% 下拒绝 9–11% | 用非重叠子样本 t；筛选 |t| ≥ 3 |
| RD-Agent 接受门 | 默认参数接受 **48% 纯噪声因子** | 已收紧默认值（见 HISTORY Round 31）；ROADMAP P1-1 |
| 标签口径 | delay-0（`close(t+h)/close(t)`）使短周期 IC 虚增最多 53% | 认证数据与 `_exec_` 数据集用 delay-1；标签产物带口径戳，消费者拒绝无戳/混用（ROADMAP P1-2） |

## 3. 多重检验台账 / Trial count

同族累计试验数是 DSR 的输入。Cycle 32 逐项按产物复核（界值一律取上界）：H-001~H-027 全库累计 **117**
（`HYPOTHESIS_REGISTRY.md:313`，H-027 按含条件 arm 的上限 15 计）+ R29 E1 **18**（6 arm a/s/b/c/d/e × run1 与确定性
run2，外加涨停封板敏感性重评分 6，见 `git show 2c4e296:docs/audits/round29/roles/R3_factor_findings.md`）+ R29 治理化
`audit-nonlinear-factors` run1 **6**（`runtime/reports/nonlinearity/round29_r29_panel/run1_20261003`）+ Round 31 描述性复现
X1 **5**（`runtime/archives/audits/round31/audit/quant/notes.md`）⇒ **非线性/融合族 = 146**（旧估算 134 把 E1 只算了一次）。
**台账（Cycle 32 起）**：唯一来源是 `quantagent.research.trial_ledger`
（`$QUANTAGENT_HOME/state/trial_ledger.jsonl`；旁边的 `trial_ledger.head.json` 记条目数与末条哈希，截去末尾几行即无法通过校验）。`family_count(family)` = 声明的历史基线（附出处）+ 已入账试验；
基线：`slow_fundamentals` = 77（FUND_C33 预注册 §7 逐行上界之和），`nonlinear_fusion` = 146（即上述逐项计数），`rdagent_factor_synthesis` = 153（runtime/ 下 7 份
`rd_agent_task_feedback.json` 的候选数之和，下界）。`audit-nonlinear-factors`、`search-factor-fusion`、
`synthesize-factors-v7`（RD-Agent）在计算前锁内预留本次试验（失败的运行也计数），再把每个试验（含对照/失败/拒绝）写入台账，DSR 的 N =
累计数（只能比单次运行的 N 大）；产物 `promotion_gate.json` / `trial_ledger.json` 记录所用 N 与台账头哈希。
RD-Agent 接受门本身是非重叠 IC t 值（不算 DSR），累计 N 供下游 DSR/选择使用。引用数字时 N 取台账值。

## 4. 预注册 / Pre-registrations

- [FUND_C33](research/preregistrations/FUND_C33_preregistration.md)（公开财报 composite，只检验一次）：2026-12-26 登记（`4885f565`）并运行，**PASS，未过多重检验**（§1 与 EXPERIMENT_LEDGER）⇒ 冻结配置，只进入前向纸面账本。
  Runner：`scripts/fund_c33.py {lists | gate 1…6 | run | secondary | opened} --out DIR`；第 4、6 门、`run`、`secondary` 在文本为 REGISTERED
  且含全部输入 sha256 之前拒绝真实分数。演练：加 `--placebo SEED --ledger FILE`（随机分数，不读任何特征，不进真实台账）。
  第 5 门的原文核对在登记之前做，由 AI 代理进行，清单与答案放在 `--answers DIR`（表重建后仍用同一目录）；核对者只拿 `to_check.csv`、预注册 §8 第 5 项的核对规则和 PDF。
  样本只计数一次；抽样之后读数只能由 `configs/fundamentals_corrections.csv` 改变，读数程序若再改，须用 `gate 5 --second-sample` 抽第二份，没有第三份。
  `run` 中途停止不显示任何数字；修复按 §5 走，再用 `run --continue-after-fix COMMIT` 续跑，最多两次。查原因看 `places/`，不打开封存目录；打开了就用 `opened` 记录，试验以 BLOCKED 结束。合并任何代码后须重建清单并重过各门。
- [E1_ECON_C32](research/preregistrations/E1_ECON_C32_preregistration.md)（P1-1 成本后经济检验）：2026-11-27 **FAIL**，
  (a)(b)(c) 均未通过（见 §1 与 EXPERIMENT_LEDGER）⇒ 当时按预注册的**资源分配规则**停止日频量价 long-only 方向，转向基本面/一致预期数据；
  检验力不足以把它读作“没有 edge”。裁决仍为 FAIL；项目所有者 2026-12-24 只撤销“停止方向”这一后果（GOVERNANCE R9）：
  量价因子作为融合的一个来源，用低换手、低跟踪误差的构造再检验，不重跑 E1。
- [ALPHA_C33](research/preregistrations/ALPHA_C33_preregistration.md)（多来源新因子的发现与融合，第一轮）：2026-12-26 登记（`d247eaa0`），2026-12-27 裁决**有效**：净超额 +9.89 pp/年，95% [3.51, 16.11]；
  DSR 与年内回撤两道闸门未过，不得冻结为候选；资金流、事件与分钟线没有证明有用。全部数字与不能据此声称的在 EXPERIMENT_LEDGER。
  Runner：`scripts/alpha_c33.py {check | run} --out DIR`；§1–§10 与 §11 的输入改变后拒绝运行，程序更正后须 `--because 原因`，至多两次；有了裁决就没有第二次。
  演练：加 `--rehearsal SEED --ledger FILE`（人造标签、随机名单，不进真实台账）。
- [ALPHA_C34](research/preregistrations/ALPHA_C34_preregistration.md)（第二轮：加入三个首次公告的财报项）：设计写于第一轮的裁决之前，2026-12-27 登记（`794c2647`），同日裁决**有效**：净超额 +10.27 pp/年，95% [4.10, 16.42]；
  未过的还是 DSR 与年内回撤两道闸门，不得冻结为候选；三个财报项没有证明有用；与第一轮的每日超额相关 0.94，不是独立的证实。
  Runner：`scripts/alpha_c34.py {pin | check | run} --out DIR`。
- [ALPHA_C35](research/preregistrations/ALPHA_C35_preregistration.md)（同一份名单在次日上午成交，还是等到收盘）：设计写于第一轮的裁决之前，2026-12-27 裁决**上午更差**：每年 −0.82 pp，登记区间 [−1.53, −0.28]（逐日的较宽区间含零，证据不强）；
  成交仍放在收盘，问题二（按上午的标签重新学）按写死的表不运行。N = 321。全部数字与不能据此声称的在 EXPERIMENT_LEDGER。Runner：`scripts/alpha_c35.py`。
- [ALPHA_C37](research/preregistrations/ALPHA_C37_preregistration.md)（混合多因子模型：公开文献的指标、公司财报、资金与持有人、自己的因子）：设计写于第一轮的裁决之前，2027-01-02 裁决**有效**，一道闸门未过，不得冻结：净超额 +12.83 pp/年，95% [6.45, 19.47]；未过的是最差一年的年内回撤 34.2%（上限 30%）。
  哪一组输入有用看不出来；扣除五个风格后剩 +5.2 [−1.2, 12.2]；年份与前几轮相同，不是独立的证实。N = 332。全部数字与不能据此声称的在 EXPERIMENT_LEDGER。它取代 ALPHA_C36。Runner：`scripts/alpha_c37.py {pin | check | run | after}`。
- [ALPHA_F37](research/preregistrations/ALPHA_F37_preregistration.md)（混合模型固定下来以后的前向纸面账，只记录、不交易）：**草案，未登记**，写于 ALPHA_C37 的裁决之前，因裁决“有效”而启用；还没有名单。
- [ALPHA_C38](research/preregistrations/ALPHA_C38_preregistration.md)（从日线与小时线的序列里直接学出来的短周期因子，与 ALPHA_C37 各占一半；这一族的最后一轮）：**草案，未登记**，写于第一轮裁决之前；前几轮的裁决如何都运行。
- [ENG_RISK33](research/preregistrations/ENG_RISK33_preregistration.md)（因子风险模型）：**结束**。C1、C2 均 **REJECTED**
  （结果在预注册 §12、§1 与台账）；C3 已撤回、从未运行。再次尝试须新预注册，并用未见过的证据。
- [ENG_RISK30](research/preregistrations/ENG_RISK30_preregistration.md)：回撤阶梯 +
  波动率目标（`--exposure-policy`，默认关闭），真实数据检验尚未运行。
- R3_E2（治理化非线性设定消融）：分支 `agent/round30-fusion-e2`，**运行前必须修订**——
  其 CONFIRMED 规则以原始目标 ridge 为对照，会因目标而非模型类别"确认"非线性；
  需加入 rank 目标线性对照、把选择折延长到 2019、接入持久试验台账。
- ENG_ST30（公告重建沪/北 ST 登记）：2026-11-24 执行；DEV 全过、HOLDOUT M5b 0.924 未过 ⇒ 沪/北十年历史保持 BLOCKED_BY_DATA（见 DATA.md 与预注册文件）。
- [ENG_ST31](research/preregistrations/ENG_ST31_preregistration.md)（前向锚定沪/北 ST 登记）：2026-11-25 一次验证通过
  （深市 V1–V5 全过，19/19 变更同日）⇒ 沪/北 2026-07-27 起发布；每日深市监控失守即撤下。

## 5. 文献调查 / What published research supports（2026-12-27）

项目所有者要求以学术文献与独立研究为基础。七个领域各由一名读者打开原文，得到 95 个候选、229 处引文；两名核对者全部重新打开：200 处属实，29 处改正或无法核对。
结论只用来写设计（ALPHA_C37：公开目录里算得出的全部进入），**不按文献里的业绩挑指标**。

- **多数公开指标在 A 股站不住。** 469 个里 83% 不成立（[Li、Liu、Liu、Wei 2024](https://ideas.repec.org/a/inm/ormnsc/v70y2024i8p5066-5090.html)）；最大的 70% 股票里，454 个策略有 38 个 t > 2.85，按 CH-4 因子调整并计多重检验后一个不剩（[Hou、Qiao、Zhang 2024](https://eng.pbcsf.tsinghua.edu.cn/dfiles/wp6.pdf)）。
- **几份研究都支持的**：低而稳定的换手、低异常换手（[Liu、Stambaugh、Yuan](https://faculty.wharton.upenn.edu/wp-content/uploads/2018/03/Size-and-Value-in-China.pdf)，[Hanauer 等 2024](https://pure.eur.nl/ws/files/193410731/1-s2.0-S105752192300491X-main.pdf)）；季度盈利的消息（ROE 之变、标准化意外、公告前后的收益）；短期反转；低波动，证据较混杂。
  **多半不成立的**：价格动量、账面市值比、资产增长、应计、小市值。
- **几乎全是多空、成本前的数字。** 454 个策略里只有 2 个的多头一侧有显著的原始收益；没有一份研究说明哪一个指标只做多、扣成本后每年能多 10 个百分点。例如反转：多空每月 1.72%，只买输家的一半扣 10 个基点成本后每年只多 2.8 个百分点，30 个基点时 1.3，计入试过的 72 种写法后不显著（[Fang、Wang 2026](https://zenodo.org/records/20520536/files/Fang_Wang_Short_Term_Reversal_Chinese_A_Shares_2026.pdf)，未经评审）。
- **模型**：最大的 70% 股票、只做多、市值加权、成本前，2012 年至 2020 年中，小型前馈网络每月 2.60%，LASSO 2.03%，梯度树 1.62%，等权 1.10%（[Leippold、Wang、Zhou 2022](https://ideas.repec.org/a/eee/jfinec/v145y2022i2p64-82.html)）；同口径没有扣过成本。
  次序不稳：[Qlib 基准](https://raw.githubusercontent.com/microsoft/qlib/main/examples/benchmarks/README.md)里前馈网络在沪深 300 上好于线性模型，在中证 500 上不如线性模型与 LightGBM。把几种不同的模型等权平均，比挑一个稳（[Kalsbach 等](https://mediatum.ub.tum.de/doc/1702048/document.pdf)，非中国）。没有研究说明换一个模型就能每年多 10 个百分点。
- **日内数据**多半告诉人什么不该拿。扣成本、只做多、每周调仓的证据只找到[一份](https://www.htsec.com/jfimg/colimg/upload/20230522/1741684713966765.pdf)（券商自报，2017 年至 2023 年 3 月每年约 18–20 个百分点，最后一季约为零），所以它是最后一轮的题目（ROADMAP P1-10）。
- **资金、情绪、政策**：融资买入没有预测力；深市公司接待投资者异常增多，多头一侧每月约 0.23–0.29%，成本前（[So、Wang、Zhang 2024](https://jfqa.org/wp-content/uploads/2024/08/24456_SWZ_Investor_Corporate_Visits.pdf)）；没有找到研究说明国务院或新闻联播的文字能预测行业收益；新闻里的信号约两天就衰减。
- **成本与真实业绩**：每日单边换手 0.10 一年约 24 倍，成本约 6 个百分点，计入冲击 8–10。公募指数增强 2024 年多 0.8–5 个百分点，2026 年至 7 月约 1.6（[海通](https://finance.sina.com.cn/stock/stockzmt/2025-01-10/doc-ineemsei6522422.shtml)，[界面新闻](https://www.jiemian.com/article/14852974.html)）；
  私募中证 500 增强从 2020 年的约 25 降到 2024 年的约 7，只含幸存者。读者据此估计每年 3–8 个百分点，统计审计后本项目按 0–6、中心约 3 来计划；10 个百分点是上尾结果。
