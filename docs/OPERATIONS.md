# 运维手册 / Operations

本文件合并原 `docs/quant_ui_runbook.md`、`quant_ops_control_loop_qa.md`、
`scripts/systemd/INSTALL.md` 与 v8 训练监控说明。架构见 [ARCHITECTURE.md](ARCHITECTURE.md)。

## 0. 环境 / Environment

- Python：`AI_quant_venv/bin/python3`（cron 与 CLAUDE.md 使用同一个）；`pip install -e ".[all]"`。
- 依赖策略（2026-11-25 起）：
  - `pyproject.toml` 的范围 = 代码支持的版本。numpy / pandas / polars / pydantic 带下一大版本上限，
    所以全新安装不会解析到没测过的大版本。
  - CI 用 `-c requirements/ci-constraints.txt` 安装精确版本，可复现。该文件只由
    `scripts/refresh_ci_constraints.sh` 生成：在干净 venv 中解析出范围内最新版本，全量测试通过后才写入。
    例外：2026-12-26 补登记的 lxml、pypdf、xlrd 是手工加的三行：合并前用整份文件重跑全量测试，结果记在 HISTORY 第七批。
  - CI 的主任务没有 PyTorch，会跳过需要它的测试文件；`torch-contract` 任务装 CPU 版 PyTorch 与 `requirements/ci-torch.txt`，专跑这些文件。
    需要 PyTorch 的新测试文件写 `pytest.importorskip("torch")`，就会自动进入该任务。只能在 GPU 上跑的测试在 CI 里仍然跳过。
  - 每周的 `Dependency Drift` workflow 不带 constraints，安装范围内最新版本并跑全量测试；
    上游发布破坏代码时在这里变红，而不是在无关的 push 上。
  - `tests/test_declared_dependencies.py` 在任何环境（CI 或本机 venv）里，已安装版本一旦超出声明范围就失败。
  - 本机 venv 与 constraints 的已知偏差（2026-11-25 实测）：70 个 pin 中 57 个版本不同。
    跨大版本的有 polars 1.40.1→2.1.0、starlette 0.52→1.10、python-dateutil 2.9→4.0、
    pyarrow 23→26；两套环境全量测试均通过，且本机全部已装包都在声明范围内。
    目标是本机也按同一个 constraints 安装，使 CI 与生产同版本。升级只在没有 cron 数据任务
    运行时进行（时间表见 §1；06:00 的 catch-up 可能跑数小时），
    用 `pip install -c requirements/ci-constraints.txt -e ".[all]"`，之后跑全量测试。
- 全量测试：`AI_quant_venv/bin/python3 -m pytest tests/ -q`（约 8 分钟）。测试会把
  `QUANTAGENT_HOME` 指向临时目录；需要读真实 runtime 的手工检查设
  `QUANTAGENT_TEST_USE_REAL_RUNTIME=1`。
- 前端：`cd apps/quant-ui && npx tsc --noEmit && npx vitest run && npx vite build`。
  **修改前端后必须重新构建 `dist/`**，API 只托管已构建的产物。
- 凭据只经由白名单环境变量（如 `HITHINK_FINANCE_API_KEY`、`TICKFLOW_API_KEY`）进入进程；
  不读、不打印、不提交 `.env`。

## 1. 定时任务 / Scheduled jobs（用户 crontab，2026-12-23 实测状态）

| 时间（JST，工作日） | 脚本 | 作用 | 状态 |
|---|---|---|---|
| 06:00 | `scripts/catchup_supervisor.sh` | 先刷新交易日历，再刷新 ST 证据（`u0_st_register_refresh.sh`：公告、深市登记、TickFlow 名称快照、活跃公司简称、ENG_ST31 publish；数据源不应答则每半小时重试，2.5 小时内须完成），再刷新退市名单、交易所停复牌登记（不占 TickFlow 配额；日志 `runtime/paper/fresh_blind/evidence_refresh.log`），补齐前向面板（目标日取自本地日历，日历不覆盖当天则退出码 6 停止，不猜工作日；带日期 ST 证据不足 93% 的名字时退出码 3 停止，先看 `st_manifest_v2.json` 的 `eng_st31.status`），重取窗口内的空洞（`repair_panel_holes.py --apply`），最后重打分、跑盲测、健康检查 | 2026-11-25 起每日补齐；2026-12-23 中止（`www.szse.cn` 拒绝连接 ⇒ 深市 ST 登记未刷新 ⇒ 不合并新行情）。以 `runtime/logs` 中当日日志为准 |
| 08:00 | `scripts/coverage_guard.sh` | 等 06:00 链结束；重取 6 只核对末日成交量，若是收盘前取的则删去该日并整窗重打分；健康检查 | 正常运行 |
| 16:30 | `scripts/fresh_blind_daily.py` | FRESH 窗盲测纸面日志；S1/S2/S3 各自独立运行、各记状态 | 2026-08-10 起连续 97 个运行日没有盲测下单（至 11-24 `BLOCKED_UPSTREAM`，11-25 → 12-22 `orders=FAILED`；原因与修复见 HISTORY Cycle 32–33）；现状看 `health.json` |
| 16:40 | `scripts/run_dot_fundflow_daily.sh` | 做T 资金流监控 | **从未运行**（文件无执行位）；做T 已定论无 edge，建议删除该 cron 行 |
| 17:30 | `scripts/stage10_daily.sh` | 概念链日扫 | **数据停在旧日期**：东财接口本机不可达，概念板块一直复用 2026-06-30 的文件，概念强度停在 2026-11-30，记录却仍写 `concept_board_ok: true`（ROADMAP P2） |
| 18:30 | `scripts/fresh_blind_healthcheck.py` | 健康检查 | FAIL 写 `ALERT.txt`，全部检查写 `health.json`（见下） |
| 18:45 | `scripts/shadow_day_registry.py` | 影子日登记 | 正常；有效日最后为 2026-08-07 |
| 22:00 | `scripts/u0_full_universe_backfill.py fetch` | U0 缺失符号补抓（已被 `u0_acquire_bars.py` 取代，不是日更） | **空转**：未带 `--allow-network` 而按设计拒绝联网；建议删除该 cron 行 |

收盘快照 `scripts/u0_eod_snapshot.py capture --allow-network` 尚无 cron 行：须在交易日 17:20 JST 之后、当天之内手工运行；网页账户持有股票时，接着运行 `dividends --held`（§3）。

一分钟行情 `scripts/u0_minute_bars.py capture --allow-network` 也没有 cron 行（项目所有者尚未决定）：腾讯只留最近五个交易日，隔一周不取就永久缺，所以每个周末须手工运行一次（约 90 分钟，每秒约一次请求）。
建议的 cron 行：`0 10 * * 6 cd /home/shanhefu/QuantAgent && timeout -k 30 10800 AI_quant_venv/bin/python3 scripts/u0_minute_bars.py capture --allow-network >> runtime/data/u0/minute_1m/capture.log 2>&1`。

调度只用 cron；systemd 单元已在 Round 31 删除（从未安装）。

### 健康记录 / Health record（`runtime/paper/fresh_blind/health.json`，`fresh_health/1`）

由 `scripts/fresh_blind_healthcheck.py` 每次运行原子重写；只含运行状态，不含任何候选业绩。
字段改名或改义必须升 `schema_version`；新增检查不必。

| 字段 | 含义 |
|---|---|
| `generated_at` / `stale_after` | 生成时间 / 过了这个时间仍未更新 = 健康检查本身没跑，读者应显示为故障（周末顺延，不识别节假日） |
| `overall` | `FAIL` / `WARN` / `OK`，取各检查最差者 |
| `last_without_failures` | 最近一次 `overall` 不是 FAIL 的日期；从未有过为 `null` |
| `checks[]` | `id`、`title`、`status`、`since`（当前状态起始日）、`consecutive_failures`、`detail[]`（原因字符串）、`evidence{}`（该检查的测量值） |
| `deadlines[]` | `id`、`date`、`days_remaining`、`action`（要运行的命令）；`trading_calendar_expiry`，以及深市 ST 登记读不到且后备已启用时的 `st_backup_ends`（后备最后可用的交易日） |
| `first_read_refusals` | 盲测首次揭盲还差的条件（`fresh_blind_status.py::first_read_refusals`）；`null` = 没能算出来，不是没有 |
| `blinding` | 固定声明 |

工作台的“等你决定”和“研究问题”读 `configs/register.json`：提出问题、得到答复、登记预注册或得出裁决时，在同一次提交里更新它。
偏离若让某个揭盲条件无法满足，写 `"blocks": "<条件 id>"`（id 见 `services/quant_api/services/governance.py::CONDITIONS`）：
解决并删掉这个字段之前，上线条件页一直把它列为没有满足。
测试要求每个预注册文件都有一行，EXPERIMENT_LEDGER 里每条盲测偏离（D-F…）在 `deviations` 里都有一句大白话。

检查 `id`：`ledger_chain`、`daily_run_recent`、`daily_run`、`candidate_S1` / `candidate_S2` /
`candidate_S3`（最近一次运行没有逐候选记录时改为一条 `orders`）、`panel_freshness`、
`panel_integrity`、`fidelity_certificate`、`trading_calendar`、`exchange_evidence`、`st_register`、`eod_snapshot`；补救运行过时另有
`auto_remediation`；检查自身崩溃时只有一条 `healthcheck`。

- `daily_run`、`orders`、`candidate_*` 的 `since` 与 `consecutive_failures` 来自账本：每个运行日取最后一条
  记录，连续多少个运行日不是 OK。其余检查按健康检查运行过的天数计（一天跑多次算一次），首次记录之前的
  失败不可知，从首次记录起算。WARN 也计入。
- `fidelity_certificate`：打分程序在 2025-06-02 → 08-29 重算的分数须与训练时存下的一致（合成与三个 sleeve 的日内秩相关中位数各 ≥ 0.99），
  102 个输入也逐项与训练时的核对。通过不等于持仓相同：这段时间每日前 10 名与存下的合成分数相同的占 79%。
  证书列出它所适用的代码、包版本与冻结的输入；代码改变后，下一次 `fresh_blind_daily.py` 先重新检验（约 4 分钟），不通过就不打分。
  手工检验：`scripts/forward_daily_inference.py --validate --device cuda --allow-network`；旧证书按哈希改名保留，账本逐日记下所用的证书。
- 打分的输入：冻结的模型、公式、存下的分数登记在 `configs/fresh_scoring_inputs.json`（哈希与项目所有者的决定）；文件改变或没有决定就不打分。
  检验还需要训练数据 `training_dataset_alpha181_exec_v89_plus7clean.parquet`（8.5 GB）；清理数据时保留，否则代码一改变就不能再打分。
  每行分数带输入的编号，编号不同的分数不能相加，只能用 `fresh_blind_daily.py --rescore` 整窗重算；新分数算成后才替换旧的，
  编号不同的旧分数留档在 `daily/scores_with_other_inputs/`。
  整窗重算按段进行（`scripts/score_segments.py`，规则见 EXPERIMENT_LEDGER“分数的股票范围”）：窗口里每有一只停牌股复牌，就在那天分段，每段运行一次打分程序，界限每次从面板算出。
  全部各段成功才替换；任一段失败、少一个交易日、或期间面板变了，什么都不替换。各段合计限时两小时，2026-12-26 实测 11 段共 40 分钟（每段 3–5 分钟，内存 6–8 GB，显存 2.4 GB）。
  还能新增分段的只剩 4 只（窗口开始以来从未复牌），一年后四只都复牌时估计约 75 分钟。用时写入日志（每段一行）与每日记录的 `rescore_s`；接近 100 分钟时先查原因，不要直接放宽限时。
  分数文件的 `scored_to` 列是产生该行的那次运行的最后一日，每日追加的行为空。只有打分方法变了（旧文件没有一行是按段打的），旧文件同样留档。
  06:00 链每天都用 `--rescore`，所以每个早晨都会按段重算整窗，每日追加的行随之换掉；有一日不是按段打的，或界限与现在的面板不符，首读就被拒绝。
  整窗重算没有成功时留下 `daily/rescore_due`，此后每次运行都重算整窗，成功后自动删除。沪深 300 收盘价（`runtime/data/v7/raw/index/csi300_daily.parquet`）
  由打分程序从新浪取，文件丢失会自动重建；取来的与已存的不同，或缺一个交易日，就停止打分，文件不变。
  新浪改了旧收盘价时，先用另一个来源查明哪个对：已存的对，不要删行（删了会把新浪的错值存进去），用另一个来源补上缺的交易日并写明来源；新浪的对，先登记为协议偏离，再改文件并整窗重算。
- `candidate_*` 的 `evidence.blocking[]`：`symbol`、`reason`、`sessions`、`first`、`last`，即模拟器拒绝的证券与日期。
  被拒绝的候选当天不写目标权重、成交或加密业绩文件。
- `panel_freshness`：缺 ≥ 2 个已公布收盘（16:00 CST 起算）的交易日 FAIL；日历不覆盖当天 FAIL。
- `trading_calendar`：剩余 < 30 天 WARN，< 10 天 FAIL；与新浪冲突 FAIL；10 天内的交易日仍只有国办通知支持 WARN。
- `exchange_evidence`：登记 > 4 天未完整读取 WARN，> 10 天 FAIL，从未读取 WARN；最近一次读取失败或被拒绝至少 WARN，
  天数从生效表的那次读取算起，不从被拒绝的读取算起。
- `trading_calendar`：另外，日历 manifest 缺失或为空至少 WARN（否则来源冲突会看不见）。

- `st_register`：深市 ST 登记落后于已公布交易日 WARN；后备在用 WARN（写明第几日 / 上限 10）；后备被拒绝、
  已有登记读取而未核对、已发布的行不再生效、台账与生效行数不符（含台账丢失）、面板里仍有核对出的错行 FAIL；
  已停用而开关仍开 WARN。

**深市 ST 登记的限时后备（ENG_ST33，2026-12-24 起启用）。** 规则见 DATA.md “ST / 风险警示证据”一节。
- 开关：`configs/st_sz_backup.json`，`enabled` 为 true 且 `decision` 写明决定（谁、何时）才生效；经提交并入 main。
  `decision` 写入 `status.json` 与 `st_manifest_v2.json`。撤回：`enabled` 改回 false 并提交，再运行
  `u0_st_sz_backup.py begin`（不要在 06:00 任务运行时；或等下一次刷新）撤下后备行。已写入面板的行情保留；
  发布过后备行时，健康检查保持 FAIL，直到登记恢复并核对完。
- 运行：06:00 链照常每半小时问一次登记；全部失败后再做最后一次刷新，此时才允许用后备。开启后留出 25 分钟给它，
  仍在 `ST_DEADLINE` 前结束。
- 每次刷新先运行 `u0_st_sz_backup.py begin`：撤下前一天的后备行，恢复最后一次完整读取的表；并记下已存的公告编号，
  供当天核对有无减少（关闭时也记，不影响其他步骤）。所以拒绝、中断或关闭之后，生效的总是最后一次完整读取的表。
- 结果写 `runtime/data/u0/pit/_st_sz_backup/status.json`，拒绝时逐条列出原因。
  同目录的 `journal.parquet`、`last_read/`、`notices_seen.json` 不得手工删除：缺台账或公告记录即拒绝。
- 登记恢复后自动逐行核对（`status.json` 为 `NOT_COMPARED` 时表示有行没有可比状态，先查明再继续）。有不同：证据表已按登记更正；面板用
  `scripts/u0_st_sz_backup.py correct-panel --output <新文件>` 写出更正后的副本，审阅后在 06:00 链之外人工替换并重打分。

**面板过期的口径。** 只数交易日（`calendar_notices.sessions_behind`）：缺 1 个已发布交易日正常，缺 2 个起
runner 记 STALE、健康检查 FAIL。影子日登记按当天 runner 所用的口径判定：Cycle 33 起按交易日，此前的记录仍按 4 个
自然日，不追溯改写七日证书。

**重算涨跌停标志（人工决定后才运行；会改变盲测账户可成交的范围）。** 2026-12-23 已应用一次（D-F5）。ST 状态若再次事后更正，
按旧涨跌幅写入的标志会重新出现：先不带 `--apply` 看报告，登记决定后再应用。它与 06:00 链互斥，链在运行时以 73 退出。

```bash
AI_quant_venv/bin/python3 scripts/recompute_limit_flags.py --report-dir <新目录> --apply rounding,band
```

**第二来源写入盲测面板（`u0_second_source.py panel --apply`）与撤回。** 写入内容：ENG_DATA34 (b) 的 255 根日线、ENG_ST35 的沪市 ST 证据及随之改变的涨跌停标志。2026-12-26：尚未写入。

- `--apply` 只接受 `second_source.ACCEPTED` 按路径与 sha256 登记的两个文件，另要求 `configs/second_source_apply.json` 记有项目所有者的决定
  （做法同 D-F6 / D-F7）。该文件在所有者同意之前不得建立；缺少任一项时命令拒绝，只能演练（`panel --output <新文件>`）。格式（尖括号处须填实际内容，
  `decision` 须含日期）：

```json
{"registration": "ENG_ST35", "enabled": true,
 "decision": "project owner, <YYYY-MM-DD>, asked <问题>: <回答>",
 "sha256": {"missing_bars.parquet": "<64 位>", "st35/st_evidence_sse.parquet": "<64 位>"}}
```

- 审阅另列、命令**不**检查的前提：先在副本上整窗重打分演练，登记第二结果，保留旧面板、改动的旧单元格与旧分数；写入后整窗重打分并重跑 S4 replay。
- 写入前另存 `runtime/paper/fresh_blind/daily/{composite_forward,sleeve_scores}.parquet` 并记 sha256：打分输入不变时 `--rescore` **不会**替你留档旧分数。
- 写入后运行 `AI_quant_venv/bin/python3 scripts/fresh_blind_daily.py --rescore`。
- 旧面板留在同目录的 `market_panel.before_second_source_<旧 sha256 前 12 位>.parquet`（路径见输出的 `backup` 与
  `second_source/panel_apply.json`）。名字故意不匹配 `coverage_guard.sh` 只留三份的 `market_panel.pre_*`，须人工删除。

**撤回**：把这份备份放回 `market_panel.parquet`。同时取 06:00 链、补齐任务与每日运行的三把锁（取不到即什么都不做），先复制再改名；不要用硬链接，备份保持原样。

```bash
cd /home/shanhefu/QuantAgent
d=runtime/data/v7/silver/market_panel
flock -n runtime/paper/fresh_blind/.catchup_supervisor.lock flock -n $d/_staging_catchup/.catchup.lock flock -n runtime/paper/fresh_blind/.daily_run.lock \
  sh -c "cp $d/market_panel.before_second_source_<12 位>.parquet $d/.undo.tmp && mv $d/.undo.tmp $d/market_panel.parquet" \
  && echo restored || echo "nothing changed: a lock is held or the copy failed"
```

- **备份之后的每一次补齐与更正一并丢失**（06:00 链、16:30、空洞修复、部分交易日删除、涨跌停重算）：缺的交易日须重新抓取，人工更正须重做。
- **分数须整窗重算**（`fresh_blind_daily.py --rescore`）：已有分数是在被撤回的面板上算的。重算前同样另存现有分数。

**S4 的公司财务数字：续写与查更正（人工运行，联网）。** 登记与规则：`docs/research/preregistrations/ENG_S4Q35_preregistration.md` 第 9 节。

```bash
AI_quant_venv/bin/python3 scripts/u0_quality_features.py renew --base <旧文件夹> --out <新文件夹> --allow-network
```

- **没有查过更正的文件不能用于首读。** `s4_batch_replay.py` 的证书要求数据文件旁有 `manifest.json`：两个数据文件的 sha256 相符、`quality_status` 为 OK、
  `looked_on`（查更正的日子）晚于最后一个打分的交易日；缺任何一项即 NOT_READY 并写明原因。`build` 生成的文件（如 `quality/v1`）没有 `looked_on`，
  所以在做过一次没有未处理命中的 `renew` 之前一律是 NOT_READY，这是对的。没有新交易日时也可以运行，得到同样的数据和新的 `looked_on`。
- `build` 只写到 2026-12-24；之后的交易日只能由 `renew` 续写；开头会打印面板里有几个交易日因此没有写入。
- 约 80 分钟（巨潮每秒最多一次；平日 05:45–08:00 日本时间程序自行拒绝，退出码 3）。中断后同一天再运行，从断处继续；换了一天全部重查。
- 退出码 3：查询失败、连续 5 次失败，或有未处理的命中；全部列出，什么都不写。命中的读原文后记入 `configs/s4_quality_notices.csv`：
  `finding` 必填；有更正的另写季度、生效日与金额（元，本年累计；银行券商的营业成本留空），三者要么齐全要么全空。季度须是已结束的季末，
  生效日不早于公告日、不晚于查询日。已写入文件的条目不得再改：改了就拒绝。
- **东方财富的金额变了的季度，必须有数值相符的条目**：同一次运行重取的利润表、资产负债表里，该季度（或它的上年末权益）金额有变化时，
  最新的一条条目算出的三个比率须与东方财富的新数字相差不超过 0.05 个百分点，否则列出两边数字并以 3 停止。确有理由不同时，把该季度每一张变化的表的 `finding`
  写成以“与东方财富不同：”开头并说明原因。2026 年一季报的表不重取，不在此列；东方财富尚未改动时也无从核对，条目须由人与原文复核。
- 只是修订制度、章程的公告不算命中，但每次列出件数与标题（输出、清单的 `bylaws_not_counted`；全部公告在 `quality/_raw/renewal/<日期>/found_*.csv`）；
  同一只股票的金额有变化时照样算命中。
- **更正日落在旧文件已有的日子里时**：不续写，从登记的 `build` 重新生成并计入该更正，只允许该股票自更正日起的行改变，逐行列出，旧文件保留。
  即先记入条目，再 `build --out A`，然后 `renew --base A --out B --instead-of <旧文件夹> --allow-network`。
- 写到 `<新文件夹>.partial`，清单最后写，全部写好才改名；中断留下的 `.partial` 查明后自行移开。旧文件夹不改。
- 新文件用于 S4：改 `scripts/s4_batch_replay.py` 的 `QUALITY` 并提交，再出证书。

**FUND_F33 的月末名单（人工运行）。** 规则：`docs/research/preregistrations/FUND_F33_preregistration.md`。时间均为日本时间，用时为 2026-12-26 实测。一律在 `/home/shanhefu/QuantAgent` 运行。

```bash
PY=AI_quant_venv/bin/python3
$PY scripts/u0_eod_snapshot.py capture --allow-network            # 每个交易日 17:20 → 次日 01:00，约 15 秒，联网
$PY scripts/fund_forward.py month-end --allow-network             # 月末当晚，在快照之后：依次 inputs、list、status，约 17 分钟；其他日子只说明无事并以 0 退出
$PY scripts/fund_forward.py status                                # 随时，约 15 秒，不联网：列出会挡住下一份名单的每一件事，以及输入的覆盖率
$PY scripts/fund_forward.py pushed --signal <日> --run-id <CI 编号> --created-at <CI 的 created_at>   # 推送之后，记下远端的时间
$PY scripts/fund_forward_value.py value --month <YYYY-MM>         # 某月末的价值，约 10 分钟、约 15 GB 内存，不联网：先补齐当月离市股票的结果表、当月 `pit_<日期>` 与续接执行面板（须含月末后一个交易日）；所有者没有同意时拒绝（登记文件 §11）。全程占着本账的锁：月末当晚不得运行，否则 `list` 与 `month-end` 以 73 退出
```

月末当晚的次序：快照 → `month-end` → 把输出的 `record_hash` 写入 EXPERIMENT_LEDGER，提交并推送（下一交易日 10:15 之前）→ `pushed`。

| 时候 | 要做的事 |
|---|---|
| 首个月末之前（12-30 为止） | 把登记好的分支并入 main，在主文件夹运行 `status`，“would stop it now” 须为空。之后直到名单推送：不改 main 的六个程序文件（`fund_forward.py` 两个、`fund_c33.py`、`slow_characteristics.py`、`share_capital.py`、`industry_sw.py`），不动 venv，`docs/research`、`src`、`scripts`、`configs` 下不留未提交的文件（一个多余的文件就够拒绝） |
| 每个月末前几个交易日 | `fund_forward.py inputs --signal <当天> --only listing statements --allow-network`：把新报告提前读掉，也提前看到障碍。4、8、10 月必做：2026 年 4 月有 8,318 份报告、8 月有 5,016 份 |
| 信号日当晚 | 快照须在次日 01:00 之前取到。**不能补**：错过即没有这个月的名单。之前 19 个交易日缺快照时，可用续接面板 `panel/extended/` 的日线代替；两者都没有就拒绝 |

2026-12-31 需要 12-28、12-29、12-30、12-31 四晚的快照（12-22 → 12-25 已有）；名单截止 2027-01-04 10:15。

出错时：

- **`inputs` 停在某一项**：重跑同一命令，做完的项目保留。股本表中断后从头开始（约 12 分钟）。只缺行业或股本表时，可直接运行 `list --signal <日>`，它会用 35 天内的旧表。
- **“stored announcements” 不再列出**：先重跑一次；仍如此就到巨潮网站查这几条，确已撤下的用 `--withdrawn <编号> …` 指名重跑，原读数不变。程序不记住这个答复：只要那条公告的日期还在重问的 70 天之内，以后每次 `inputs` 和 `month-end` 都要再写一次，否则拒绝。
- **`HOST_REFUSED.json`**（退出码 5）：巨潮拒绝了本机。看过原因、停止其他下载、隔一段时间之后，人工删去 `status` 指出的那个文件再重跑。
- **退出码 73**：另一个 `fund_forward` 正在运行。等它结束，不要删锁文件；锁随进程结束而消失。
- **“was changed after it was written”**：那个输入文件夹与清单不符。改名移开（不删），重跑 `inputs`。
- **“the network belongs to the morning job”**：平日 05:45 起到 06:00 链用完巨潮为止不联网。17:00 以后只看它是否还占着锁，早上中途停下的链不再挡住当晚。
- **账本坏了（torn tail：末行没写完）**：先复制 `runtime/paper/fund_forward/ledger.jsonl` 留档，再删去最后那半行（其他行一字不动），运行 `status`。`ledger.head.json` 指的是半行之前的条目，不用改。其他种类的损坏不要自行修改，先查明。磁盘不足 5 GB 时程序事先拒绝。
- **改了代码、库版本**：先提交，`prove`（24 个月约 4 分钟，不联网），再更新登记文件 §10 的 sha256。
- **更正读数**：重建为新版本，改 `scripts/fund_forward.py` 的 `BASE_TABLES` 与 `BASE_COVERED`（不改 `fund_c33.py`），提交、`prove`；下一份名单自动从新版本重新续接。

400 行读数的核对：`scripts/fund_forward_check.py`（`draw` → `fetch` → `folders` → 两名核对者 → `merge` → 第三名 → `finish` → `count`），在第一份计数的名单之前通过一次。

没有定时任务。若项目所有者同意，应为：交易日 17:30 取快照、20:30 重试；每个交易日 21:00 运行 `month-end --allow-network`（只在月末做事），23:00 再运行一次。

**第二来源写入盲测面板那一天的命令（D-F10；准备好，未运行）。** 前提：代码已并入 main；项目所有者已同意，决定写入 `configs/second_source_apply.json` 并提交（格式见上面“第二来源写入盲测面板与撤回”一段）。
在每日任务之外的时段做（06:00 链与 08:00 守护都已结束，离 16:30 至少三小时；周末最好），显存至少空 3 GB。在 `/home/shanhefu/QuantAgent` 依次运行，退出码与下表不同就停下：

```bash
PY=AI_quant_venv/bin/python3; D=runtime/data/v7/silver/market_panel; K=runtime/archives/audits/cycle33/second_source_scores_before
mkdir $K && cp -p runtime/paper/fresh_blind/daily/{composite_forward,sleeve_scores}.parquet $K/ && sha256sum $K/*.parquet > $K/sha256.txt   # 1 旧分数；--rescore 此时不替你留档
$PY scripts/u0_second_source.py panel --apply                                      # 2 自己取锁并备份；记下输出的 backup 与 sha256
$PY scripts/fresh_blind_daily.py --rescore                                         # 3 按段整窗重打分（约 40 分钟），当日的账本记录写明面板状态
$PY scripts/state_before_second_source.py --old $D/market_panel.before_second_source_<12 位>.parquet   # 4 旧单元格与照旧状态的分数，同样按段（约 40 分钟）
$PY scripts/s4_batch_replay.py                                                     # 5 S4 证书；没有第 4 步即 NOT_READY
$PY scripts/fresh_blind_status.py --i-am-the-preregistered-first-read              # 6 只列出未满足的条件；“面板不完整”应已消失
```

| 步 | 应得的退出码 | 其他 |
|---|---|---|
| 1 | 0 | `mkdir` 报文件夹已存在：以前应用过，见下面“再次应用” |
| 2 | 0 | 73：别的任务在写面板，什么都没有改，过后重来；1：被拒绝，或中途停下（此时已留下 `rescore_due`） |
| 3 | 0 | 1：输出里 `failed_job_count` 不为 0。只有 `prediction_status` 为 `OK` 且 `daily/rescore_due` 已消失才可继续；其余失败项记下原因，不影响第 4 步 |
| 4 | 0 | 其他都是没有做成 |
| 5 | 2（S4_NOT_READY）或 0 | 其他是出错。为 2 时看输出的原因：不得有 “a registered result cannot be built” |
| 6 | 2（REFUSED） | 首读的条件目前没有全部满足，所以 2 是正常的，不是失败；0 表示能测量的条件都已满足，**并不是**可以首读 |

- 第 2 步的输出应为：255 行、`is_st` 254 格、涨停 16、跌停 19，COMPLETE。面板若已比 12-24 新，这几个数仍应相同；不同就撤回。备份的名字不匹配 08:00 守护只留三份的 `market_panel.pre_*`，不会被它删除。
- 第 2 步在改面板之前就留下 `daily/rescore_due`，中途停下也留着：从那时起每次每日运行都重算整窗，不会把新分数接在旧分数后面。
- 第 3 步或第 4 步因显存不足中断：什么都没有被覆盖。第 3 步直接重来；第 4 步先把 `second_source_before.partial` 移开。第 3 步没有成功之前不要离开：之后每次每日运行都会重算整窗，直到成功。
- 完成后把第 1、2、4 步的 sha256 与账本记录的哈希补入 EXPERIMENT_LEDGER 的 D-F10，状态改为“已应用”，并提交。
- **撤回**，依次：
  1. 另存现在的分数（`--rescore` 不会替你留档）：`U=runtime/archives/audits/cycle33/second_source_scores_undone_<日期>; mkdir $U && cp -p runtime/paper/fresh_blind/daily/{composite_forward,sleeve_scores}.parquet $U/ && sha256sum $U/*.parquet > $U/sha256.txt`。
  2. 把 `configs/second_source_apply.json` 的 `enabled` 改为 `false`（或删去该文件）并提交：否则 `--apply` 不经新的决定就能再写一次。
  3. 留下重算的标记：`$PY -c "import sys; sys.path.insert(0, 'scripts'); import fresh_blind_daily as d; d.ask_for_rescore()"`，再按同一段的命令把备份放回 `market_panel.parquet`。
     若它因别的任务占着锁而拒绝，过后重来时先再留一次标记：正在跑的重打分成功后会删掉它。
  4. 把 `runtime/archives/audits/cycle33/second_source_before` 改名为 `second_source_undone_<日期>`（不删；留在原名证书就不出）。
  5. 再运行上面第 3、5、6 步。面板与当时相同、`$K` 又是按段的分数时，应相同（网络的分批误差已见最大 1.5e-7）。
  备份之后若已补进新的交易日，它们随备份一起消失：第 3 步会用较短的窗口替换现用分数，这些日子要等 06:00 链重新抓取、再整窗重打分之后才回来。到那时为止不得出 S4 证书，也不得首读。
- **再次应用**（撤回之后，且项目所有者有新的决定）：第 1 步会停在 `mkdir $K`。先把旧的 `$K` 改名为 `second_source_scores_before_<当时的日期>`（不删，也不覆盖），再从第 1 步开始。
  旧面板的备份按 sha256 命名，内容相同就沿用，不同就另有一份。
- 首读第 ① 步之前最后一次打分，用按段截止的整窗重打分（见 EXPERIMENT_LEDGER“分数的股票范围”；`--rescore` 就是这样做的，删去 t 之后的全部日线，t 的分数不变）。`state_before_second_source.py` 随后用同样的分段重做。
  （2026-12-26 起程序已支持，两个命令都按段打分，测试也在；做法见上面“打分的输入”。）
- **应用之后每次再整窗重打分**，旧日子的分数可能随之移动，证书便以 “other scores” 拒绝：把 `second_source_before` 改名移开，运行
  `$PY scripts/state_before_second_source.py --again <移开的文件夹>`，再出证书。

**首读第 ③ 步之前必须满足：分红送转。** 盲测面板没有分红、送转或复权的列（2026-12-26 核对列名），模拟器只在面板有 `ca_cash_per_share` / `ca_share_ratio` 时才记入现金与红股，
所以持有的股票除权除息那天，候选与 S0 都记成亏损。须把分红送转与复权因子续到最后交易日、接入评估，并单独登记为一条偏离；没有做到，不得首读（D-F9 的顺序；“首读十三道闸门的算法”第 1 点）。

- 认证面板用的表 `runtime/data/u0/pit/corporate_actions.parquet` 除权日止于 2026-08-03，不得覆盖。续到 2026-12-25 的因子与分红送转在 `runtime/data/u0/pit_2026-12-26/`（DATA.md §1），评估程序还没有读它。
- **续接执行面板**（每月重做一次；不联网，约 35 秒、4.6 GB 内存；内容与缺口见 DATA.md“续接执行面板”）：

  ```bash
  $PY scripts/u0_extend_panel.py execution            # 用最新的 panel/extended/<截止日>/ 与最新的 pit_<日期>/
  ```

  **每月（下一次 2027-01）依次输入**（`<日>` = 最后一个已收盘的交易日；`<今>` = 当天日期）：

  ```bash
  $PY scripts/u0_extend_panel.py fetch --allow-network --through <日>      # 要 TICKFLOW_API_KEY（环境变量，或 --env-file）；约 5,600 只、每分钟 8 个，约 12 小时
  $PY scripts/u0_extend_panel.py assemble --through <日>                   # 不联网，写 panel/extended/<日>/
  $PY scripts/u0_pit_intervals.py factors   --allow-network --max-minutes 300 --out-dir runtime/data/u0/pit_<今>
  $PY scripts/u0_pit_intervals.py dividends --allow-network --max-minutes 300 --out-dir runtime/data/u0/pit_<今>
  $PY scripts/u0_extend_panel.py execution
  ```

  - 时间：`fetch` 在工作日 05:45–13:10 JST 自行停下，把配额让给 06:00 链，其间也拒绝启动；周五晚上开始最省事。`<日>` 必须已收盘。
  - `fetch` 退出码：0 全部有回答；2 没写 `--allow-network`；1 拒绝（让出时段内、`<日>` 未收盘，屏幕写明）；73 另一个取数程序占着配额；75 还有剩余（中断、到时）⇒ 原样再运行，已取的不重取。0 之前不要 `assemble`。
  - `assemble`、`execution` 退出码：0 `COMPLETE`；4 已写出但 `INCOMPLETE`，缺口按类列在 manifest（`gaps`）；其他为拒绝，屏幕写明原因。
  - 因子与分红送转须在 `<日>` 的次日或更晚读：读到的页面只算知道前一天为止的除权（新浪几点补上当天的台阶没有量过）；沪市、北交所的 ST 证据由平日 06:00 链续到前一交易日，所以 `execution` 放在下一个 06:00 链之后。
  - **新退市**：看 manifest 的 `written_off`；某只的 `kind` 是 `unknown`（不当作零）时，查巨潮公告，在 `configs/delisting_outcomes.json` 加一行（换股与现金类须附公告、sha256 与原文；同时改 `counts`、`register` 与登记表副本），再运行。表中退市日与登记表不同则拒绝。
  - **689009.SH**：在巨潮查它有没有新的权益分派公告，写入 `configs/notice_distributions.json`，并把 `searched_at` 改成查询的时间；不改，它在旧时间之后重新变为不可买。

  每次写入新文件夹 `execution_v<n>/`，从不覆盖；所用输入的 sha256 在 `execution_panel_manifest.json`，生成期间输入有变动则拒绝写出。
  退出码 4 = `INCOMPLETE`：看 manifest 的 `gaps` 与 `missing`，缺什么补什么后再运行，得到下一版。读取只经 `load_forward_panel`（DATA.md“续接执行面板”）。
  `--through <日>` 或 `--start <日>` 只供核对，必须同时用 `--out` 写到别处。
  两次之间上市的股票没有复权页面，面板不允许买入它们。只补缺页、不重取全市场：`$PY scripts/u0_pit_intervals.py factors --allow-network --continues <最新的 pit_<日期>> --out-dir runtime/data/u0/pit_<日期>b`，
  `dividends` 同样（约 2 分钟）；沿用的页面保留各自的读取时间。`failed` 不为 0 就原样再运行，只重问失败的页面；不为 0 的文件夹面板拒绝使用。
- 再续时重取全市场，写入新的文件夹：`$PY scripts/u0_pit_intervals.py factors --allow-network --max-minutes 300 --out-dir runtime/data/u0/pit_<日期>`，`dividends` 同样；
  中断后用同一条命令续取。不写 `--out-dir` 时命令拒绝运行。manifest 中 `failed` 为 0、`symbols_with_data + empty` 等于全部股票才算完整。股票范围 = 证券主表 + 最新的 TickFlow 名单中其后上市的 A 股。

**某候选当日的文件**（委托、成交、加密绩效）要么齐全，要么没有；同日重跑失败时，先前那一套移到
`fresh_blind/superseded/<日期>_<候选>_<时间>/`，所以目录里的文件总与账本最新一条记录一致。
账本末行残缺时，运行在发布任何文件之前就停止，健康检查报 `LEDGER_CHAIN_BROKEN`。

**接受一次被拒绝的登记变更（人工判断，不自动）。** `halts` / `delistings` 拒绝丢失、改期已知行，以及重开或延长
已结束的停牌。确属更正（取消停牌、更正起始日、退市改期）时，先核对交易所公告，再逐行确认：

```bash
AI_quant_venv/bin/python3 scripts/u0_pit_intervals.py halts --start 2026-04-01 --allow-network \
  --accept-change 002808.SZ@2026-05-06 --reason "公告编号与依据"
```

日期取被拒绝行的**旧**起始日（错误信息里已给出）。只放行写明的行，其他矛盾照旧拒绝；旧行、新行、理由、时间写入
manifest 的 `acknowledged`。没有对应变更的确认会报错并以非零退出。
- `WARN` 不写 `ALERT.txt`，不改变退出码。

## 2. 任务控制 / Job control（JobRunner）

- 状态机：`queued → starting → running ⇄ paused → succeeded|failed|cancelled|rejected|blocked`。
  `rejected`（退出码 3）是研究闸门否决的**结论**，不是故障；`blocked`（退出码 4）是按当时的
  设置没法执行、什么都没有检验，既不是结论也不是故障。
- 每个任务经 `scripts/job_supervisor.py`：真实退出码写 `<job>.status.json`，stdout 直写日志
  文件（不走管道），`start_new_session=True`；API 重启后据状态文件或存活进程重新接管。
  没有人看到退出码时，只采用任务自己打印的结论；连这个也没有，就如实记录 `exitStatusObserved=false`。
- `pause`/`resume` = 整棵进程树 SIGSTOP/SIGCONT，不释放显存。失败原因由
  `services/quant_api/services/job_diagnostics.py` 从日志归类，归不了类记 `unclassified`。
- `retry` 只对 `failed`/`cancelled`，以原参数重放；退出码 0 仍要求声明产物相对基线有新证据。

## 3. 纸面账户 / Paper account

- 连续纸面循环：`quantagent paper-*` 命令（`src/quantagent/cli/paper.py`）；HTTP：
  `/api/paper/*`。实盘路径终态 `LIVE_DISABLED`。
- 风控：日亏 ≥ 开盘净值 5% ⇒ 当日停止买入、次日恢复；回撤 ≥ 20%（相对历史峰值）⇒
  只减仓锁，人工解除：
  `quantagent paper-clear-kill-switch --confirm --author <名字> --reason "<≥8 字理由>"`
  （解除时把回撤峰值重新锚定到当前净值，见 HISTORY Round 31）。
  `--ledger` 指账户自己的账本：网页账户是 `runtime/paper_orders/` 下的 `operational.jsonl`，先停网页服务再运行。
- 连续循环未提供行业图（`--sector-map`）时一切 BUY 被拒绝 `industry_unmeasured`；网页账户默认读带日期的
  `u0/pit/industry_sw/`，`QUANTAGENT_PAPER_SECTOR_MAP` 指定的表优先，`run_quant_ui.sh` 不再代为指定。
- 分红送转：连续循环在每个执行日按认证面板的 `ca_*` 列入账（Round 31 起）；网页账户按同一规则（`credit_of_step`）自己判断。
- **网页账户持有股票时，每个交易日收盘后、当天之内要运行** `scripts/u0_eod_snapshot.py capture --allow-network`（见 §1，尚无 cron 行，是否排程待所有者决定），
  接着运行 `scripts/u0_pit_intervals.py dividends --held --allow-network`。合成一行（只是建议，未排程）：
  `cd /home/shanhefu/QuantAgent && P=AI_quant_venv/bin/python3; $P scripts/u0_eod_snapshot.py capture --allow-network; $P scripts/u0_pit_intervals.py dividends --held --allow-network`
- **`dividends --held`** 只读账户持有、当天除权除息而分红页面还没有读过的股票（新浪，每只一页，多数日子没有，退出码 0；有页面没读到为 4，另一次运行还没结束为 73），写入 `runtime/data/u0/dividends_held/`，不碰 `pit*/`。
  快照只说明价格变了多少，不说明是现金还是新股：没有对得上的记录，前一交易日收盘之后也没有读过它的页面，账户就停在前一天，不猜。读过而仍没有对得上的记录（重整转增、配股），按价值记为现金，页面标明“按价值记账”，卖出时不扣红利税；
  评估器对这种情形照扣（`_apply_corporate_actions`，`src/quantagent/backtest/ashare_execution_simulator_impl.py`）。送转按全部持股取整，不足一股的部分按收盘价付现金，不扣税，与评估器相同。
  新浪的北交所分红行多数没有数值，这些按价值记账。
  每次只管账户接下来的那个交易日：隔了几天才运行，就每过一个除权日再运行一次，直到账户不再停住。
  页面一直读不到，多半是网页改版，所有股票会同时读不到：修 `SinaSource.dividends`（`src/quantagent/data/ashare/sources.py`）。修好之前账户停在那天之前，委托等待，收盘集合竞价开始前可以撤回；已经过了的那天的委托撤不回，账户恢复后按那天的收盘价处理。
- **收盘快照的作用**：它的 `prev_close` 说明那天有没有除权除息；缺了它，又没有在那天之后取得的复权因子，账户就停在前一天，等待中的委托也不成交。
  错过的快照不能补采，只能在之后的日子重取全市场，写入新的文件夹（两张表连同 manifest，`failed` 为 0 才算数；不写 `pit/`）：
  `$PY scripts/u0_pit_intervals.py factors --allow-network --max-minutes 300 --out-dir runtime/data/u0/pit_<日期>`，`dividends` 同样。账户下一分钟自动接着处理。
- **持有的股票离开市场**：退市日期取 `pit/delisting_intervals.parquet` 与每日刷新的 `pit/delisting_fresh/`。有退市整理期公告的，在退市日之后的第一个交易日按 0 核销，
  与前向评估相同（`fresh_blind_daily.with_delisting_rows`）；没有公告的（换股吸收合并、低于一元等）和当天快照里已经查不到的，保持最后收盘价，页面写明，不妨碍其他委托。
  公司一公告退市整理期，网页账户就不再接受买入，卖出不受限；公告文件读不到时，一律不接受买入，也暂不核销，页面写明；卖出照常。
  2026-12-26 用真实行情核对 8 只：000004、002731、002808、002898、300029 核销；000016、002717、601198 保持最后收盘价。
- **一笔委托出错只结束这一笔**，原因写在委托表；账本、日历或磁盘出错时整个账户停下，页面写明，每分钟再试。
- 两个服务指向同一个账户时，后启动的只读：读账户、委托和撤单都答 409，要到持有写锁的那个服务上操作。
- `/api/paper/orders/drain?limit=` 对网页账户不起作用，它总是处理完整的交易日。

## 4. Web 工作站 / Workstation runbook

### Recommended startup

项目根目录执行一个命令；它会使用指定的 TickFlow/QuantAgent runtime、安装缺失的
frontend dependencies、重新构建 VNext production SPA，并由同一个 FastAPI process
同时提供 Web 与 API：

```bash
./scripts/run_quant_ui.sh \
  --runtime /home/shanhefu/QuantAgent/runtime \
  --host 127.0.0.1 \
  --port 8000
```

生产式后台运行建议使用 tmux 启动器：

```bash
./scripts/run_quant_ui_tmux.sh \
  --runtime /home/shanhefu/QuantAgent/runtime \
  --host 127.0.0.1 \
  --port 8000
```

启动器会立即返回 session、日志路径和 attach 命令，并创建三个 pane：服务进程、实时日志、`watch -n 0.1 nvidia-smi`。已存在同名 session 时不会重复启动。Web 资源卡使用约 1 秒的服务端采样，避免 0.1 秒轮询压垮浏览器；0.1 秒刷新只保留在 tmux 本机监控 pane。

日常代码未变化、只想复用已经构建的 `dist` 时可以追加 `--skip-build`。修改 frontend
后不要使用该选项，否则浏览器看到的仍会是旧 bundle。

```text
Web:     http://127.0.0.1:8000
API:     http://127.0.0.1:8000/api
OpenAPI: http://127.0.0.1:8000/docs
```

不再要求同时维护 `8000 + 5173` 两个进程。产品入口已完成 VNext-only cutover；`?ui=legacy`
不会再恢复旧 shell。

网页只能启动七个任务，每个都由一个页面上的按钮发起：

| 页面 | 任务 |
|---|---|
| 策略实验室 | `run-full-real-training-v7` |
| 因子实验室 | `synthesize-factors-v7` |
| 因子融合 | `search-factor-fusion` |
| 数据与产物 → 取数 | `fetch-tickflow-daily`、`build-akshare-market-panel-v7`、`record-tickflow-quotes`、`data-manager-transfer` |

变短的只是网页的清单。命令行没有减少，其余命令照旧用 `quantagent <命令>` 或 `python3 scripts/<脚本>.py` 运行。

启动后，完整策略工作流使用左侧「策略实验室」：

1. 写下名称、研究假设和放弃条件；行情面板和标签留空就用认证数据；
2. 选择因子、模型、预测周期、持仓数量、集中度、换手和验收标准；
3. 每次改动后服务器自动检查，问题列在右侧；评估会落进隔离窗时不能启动；
4. 勾选批准后启动。改动任何一项都要重新批准；「保存」会新增一个版本；
5. 「研究运行」通过 SSE 实时显示进度和日志，完成后显示结论、指标、阶段和产物目录；
6. 「决策议事会」给出复核意见，文件在「数据与产物」。

「数据源密钥」页可配置 TickFlow、同花顺 Fuyao、OpenAI
会话。密钥只保存在 API 进程内存，不进 URL、argv、日志、Runtime 或浏览器存储。
它不是任意 Bash 终端：只有声明了对应 provider 的 allowlisted 任务可以读取。

### Backend API

#### Install

在项目根目录执行：

```bash
python3 -m pip install -e ".[web]"
```

如当前环境已安装 FastAPI、Uvicorn 与 HTTPX，可直接启动。

#### Start

仅启动 API/复用已有 frontend build：

```bash
python3 -m services.quant_api \
  --runtime /home/shanhefu/QuantAgent/runtime \
  --host 127.0.0.1 \
  --port 8000 \
  --no-reload
```

默认监听：

```text
http://127.0.0.1:8000
```

命令行参数优先；同时保留以下环境变量以兼容 service/tmux/systemd：

```bash
QUANT_UI_HOST=127.0.0.1
QUANT_UI_PORT=8000
QUANT_UI_RELOAD=false
QUANT_UI_LOG_LEVEL=info
```

OpenAPI：

```text
http://127.0.0.1:8000/docs
```

#### Smoke check

无需启动 HTTP port：

```bash
python3 scripts/quant_ui_api_smoke.py
```

#### Runtime index examples

```bash
curl "http://127.0.0.1:8000/api/system/runtime-index?kind=backtest&pageSize=20"
curl "http://127.0.0.1:8000/api/system/runtime-index?runId=v89_rankfix_20260613_1044&horizon=short_5d"
curl "http://127.0.0.1:8000/api/system/runtime-index?modifiedAfter=2026-06-01T00:00:00%2B00:00"
```

`query` 只匹配文件路径，不会为搜索而扫描大型 Parquet 内容。

#### Research job example

Job API 不接受 shell command，只接受 allowlisted command ID。输入只能是 `runtime/` 里的文件，
`paper/fresh_blind/`、`archives/` 和以点开头的名字除外。输出只能是该命令自己目录里的新位置
（`COMMANDS` 的 `output_homes`，例如融合搜索只进 `runtime/reports/fusion/`）。例：从认证面板导出一只股票：

```bash
curl -X POST "http://127.0.0.1:8000/api/jobs/data" \
  -H "Content-Type: application/json" \
  -d '{
    "commandId": "data-manager-transfer",
    "parameters": {
      "operation": "export",
      "source": "runtime/data/gold/full_universe_r29/adjusted_market_panel.parquet",
      "output": "runtime/exports/example/600519.csv",
      "symbols": "600519.SH",
      "start_date": "2025-01-01",
      "end_date": "2025-08-29"
    }
  }'
```

任务状态、日志与 SSE：

```text
GET /api/jobs
GET /api/jobs/{job_id}/logs
GET /api/jobs/{job_id}/stream
```

策略实验室使用下列受治理 API：

```text
POST /api/strategies/validate
POST /api/strategies
POST /api/strategies/launch
GET  /api/jobs/{job_id}/stream
GET  /api/connections
POST /api/connections/{provider_id}
DELETE /api/connections/{provider_id}
```

#### Safety

- API 默认 read-only。
- 没有登录，也不核对请求里的 Host，所以挡不住 DNS rebinding。只监听 `127.0.0.1`，别的设备经隧道打开。
  要加 Host 白名单，先确认使用者用什么名字打开网页，否则会把他自己挡在外面。
- Job API 只接受 allowlisted QuantAgent research commands。
- 策略闭环只能由 `/api/strategies/launch` 原子校验、保存版本并提交；不暴露可绕过 Human Gate 的直接策略 Job 路由。
- 任务只覆盖或删除自己留下的文件：输出位置已有内容时拒绝启动；重试和「连文件一起删」要求文件与任务结束时
  记录的指纹一致。没有这份记录的旧任务（以及 API 停机期间结束的任务）只能删记录，文件要到服务器上删。
- 股票清单文件（`symbols_file`）只放 `600519.SH` 这样的代码；有一项不是代码就拒绝启动，也不回显文件内容。
- 任务进程不继承名字里带 KEY、TOKEN、SECRET、PASSWORD 等的环境变量，只收到命令声明的那几个。
- 不提供 live-trading/QMT enable command。
- Model checkpoint 只返回 metadata，不返回 binary content。
- API path 输出统一转换为项目相对路径。

### Frontend

#### Install

首次启动时在项目根目录执行：

```bash
cd apps/quant-ui
npm install
```

#### Start

仅启动 frontend：

```bash
./scripts/run_quant_ui_frontend.sh
```

推荐的 production-style integrated startup：

```bash
./scripts/run_quant_ui.sh --runtime /home/shanhefu/QuantAgent/runtime
```

默认访问：

```text
http://127.0.0.1:8000
```

仅在 frontend development mode 下使用 Vite：

```bash
./scripts/run_quant_ui_frontend.sh
```

Development mode 默认使用 `http://127.0.0.1:5173`，并代理 `/api` 到
`http://127.0.0.1:8000`。如 backend 不在默认地址，可设置：

```bash
VITE_API_BASE=http://127.0.0.1:8000/api npm run dev
```

生产构建与本地预览：

```bash
cd apps/quant-ui
npm run build
npm run preview
```

#### Frontend verification

```bash
cd apps/quant-ui
npm run typecheck
npm run test
npm run build
```

### Runtime connection

- Backend 只索引项目 `runtime/` 和项目内已知 factor/source metadata。
- Runtime index 使用缓存，未变化的 artifact 不会重复解析。
- Parquet/CSV/JSON/log 只读取一页预览；checkpoint 仅暴露 metadata。
- 标准交易必须通过 order blotter schema gate；研究事件不会伪装成真实成交。
- 缺失的字段由 API 返回 `null` 或 `issues`，页面写明缺什么、为什么、下一步做什么。

#### Runtime cleanup

「数据与产物」的「清理」视图通过 backend 重新计算候选，不接受任意路径：

```text
GET  /api/system/runtime-cleanup
POST /api/system/runtime-cleanup
```

执行前必须选择候选并输入 `DELETE`。候选只来自逐条写明的规则，不按新旧或名字猜测；
列出之后文件有变化，就要重新读取再选。

本次已删除 test-generated V7 registry、明确命名为 test/demo/smoke 的临时产物、
历史 smoke reports 和被新版 capture 取代的旧 Quant UI 截图。累计释放
`62,291,591 bytes`，审计记录：

```text
runtime/reports/quant_ui/cleanup/cleanup_20260619T184836Z.json
```

约 39.79 GB 的 superseded large training datasets 没有删除，页面也不再把它们列为候选，
等负责人决定（ROADMAP P2-7）。

### Existing QuantAgent integration

- 回测读取由 `services/quant_api/adapters/backtests.py` 适配带 `metrics.json` 或 `summary.json` 的回测目录。
- 因子目录由 `services/quant_api/adapters/factors.py` 读取现有 factor registry、source definitions 和 runtime evaluation。
- 模型训练/推理由 `services/quant_api/adapters/models.py` 统一发现留有训练记录的 Deep FT、registry、RL policy 和 T+1 joblib bundle；没有训练记录的二进制文件只算产物，不算模型。
- 结果能不能引用由 `services/quant_api/adapters/standing.py` 一处判定；当前生效的风控规则由 `risk.py` 给出。
- 新研究任务通过 `services/quant_api/services/jobs.py` 的 allowlist 调用已有 QuantAgent CLI；不复制训练、回测或风控实现。
- 如新增 artifact 格式，只需在对应 adapter 增加映射，前端 schema 无需跟随核心代码变化。

### Current implementation

- 15 个页面，每页的接口与产物来源见 [UI.md](UI.md) §3。
- Global command palette：`Ctrl/Cmd + K` 页面导航与股票代码直达个股图表。
- Responsive terminal：desktop high-density view；mobile 使用 icon rail 和单列面板，不产生 document-level horizontal overflow。

### Known limitations

- 当前 runtime 没有持久化的字段不会由 UI 猜测；逐笔 factor contribution、SHAP、单因子买卖点和 T+1 逐腿成交没有页面。
- 首次 runtime index 会受 artifact 数量和 Parquet metadata 读取速度影响，后续使用缓存。
- Web 系统不启用 live trading；所有研究任务仍受 QuantAgent safety gate 约束。
