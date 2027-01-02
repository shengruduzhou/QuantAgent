# 运维手册 / Operations

架构见 [ARCHITECTURE.md](ARCHITECTURE.md)，数据见 [DATA.md](DATA.md)。时间未注明的都是日本时间（JST = 北京时间 + 1 小时）；命令一律在 `/home/shanhefu/QuantAgent` 运行。

## 0. 环境 / Environment

- Python：`AI_quant_venv/bin/python3`（cron 用同一个）；`pip install -e ".[all]"`。
- 依赖策略：
  - `pyproject.toml` 的范围 = 代码支持的版本；numpy / pandas / polars / pydantic 带下一大版本上限。
  - CI 用 `-c requirements/ci-constraints.txt` 安装精确版本。该文件只由 `scripts/refresh_ci_constraints.sh` 生成：在干净 venv 中解析出范围内最新版本，全量测试通过后才写入
    （例外：lxml、pypdf、xlrd 三行是 2026-12-26 手工加的，全量测试已过）。
  - CI 主任务没有 PyTorch；`torch-contract` 任务装 CPU 版与 `requirements/ci-torch.txt`，专跑需要它的测试。新测试文件写 `pytest.importorskip("torch")` 就自动进入该任务；只能在 GPU 上跑的在 CI 里仍跳过。
  - 每周的 `Dependency Drift` workflow 不带 constraints，装范围内最新版本跑全量测试：上游破坏代码时在这里变红。
  - `tests/test_declared_dependencies.py`：任何环境里已安装版本超出声明范围就失败。
  - 本机 venv 与 constraints 有偏差（2026-11-25：70 个 pin 中 57 个不同，跨大版本的有 polars 1→2、starlette 0→1、python-dateutil 2→4、pyarrow 23→26），两套环境测试均通过。目标是收敛：
    只在没有 cron 数据任务运行时（06:00 的链可能跑数小时）用 `pip install -c requirements/ci-constraints.txt -e ".[all]"`，之后跑全量测试。
- 全量测试：`AI_quant_venv/bin/python3 -m pytest tests/ -q`。测试把 `QUANTAGENT_HOME` 指向临时目录；要读真实 runtime 的手工检查设 `QUANTAGENT_TEST_USE_REAL_RUNTIME=1`。
- 前端：`cd apps/quant-ui && npx tsc --noEmit && npx vitest run && npx vite build`。**修改前端后必须重新构建 `dist/`**，API 只托管已构建的产物。
- 凭据只经由白名单环境变量（如 `HITHINK_FINANCE_API_KEY`、`TICKFLOW_API_KEY`）进入进程；不读、不打印、不提交 `.env`。

## 1. 定时任务 / Scheduled jobs（用户 crontab）

| 时间（JST，工作日） | 脚本 | 作用 | 状态 |
|---|---|---|---|
| 06:00 | `scripts/catchup_supervisor.sh` | 每日数据链（见下） | 2026-11-25 起每日补齐；以 `runtime/paper/fresh_blind/catchup_supervisor.log` 与 `health.json` 为准 |
| 08:00 | `scripts/coverage_guard.sh` | 等 06:00 链结束；末日若是收盘前取的则删去并整窗重打分；健康检查；`market_panel.pre_*` 只留三份 | 正常 |
| 16:30 | `scripts/fresh_blind_daily.py` | FRESH 窗盲测纸面日志；S1/S2/S3 各自独立运行、各记状态 | 2026-08-10 → 12-24 的运行日没有盲测下单（HISTORY Cycle 32–33）；12-25 起恢复：S1–S3 有下单，但整次运行仍记失败（`panel_integrity`：240 个空洞、70,224 行 ST），所以 `daily_run` 仍是 FAIL |
| 16:40 | `scripts/run_dot_fundflow_daily.sh` | 做 T 资金流监控 | **从未运行**（文件无执行位）；建议删除该 cron 行，待所有者决定 |
| 17:30 | `scripts/stage10_daily.sh` | 概念链日扫 | **数据停在旧日期**：概念板块停在 2026-06-30，概念强度停在 2026-11-30，记录却仍写 `concept_board_ok: true`（ROADMAP P2） |
| 18:30 | `scripts/fresh_blind_healthcheck.py` | 健康检查 | FAIL 写 `ALERT.txt`，全部检查写 `health.json`（见下） |
| 18:45 | `scripts/shadow_day_registry.py` | 影子日登记 | 正常；有效日最后为 2026-08-07（2026-12-23 查） |
| 22:00 | `scripts/u0_full_universe_backfill.py fetch` | U0 缺失符号补抓（已被 `u0_acquire_bars.py` 取代，不是日更） | **空转**：未带 `--allow-network`；建议删除该 cron 行，待所有者决定 |

**06:00 链**依次：交易日历 → ST 证据（`u0_st_register_refresh.sh`；数据源不应答则每半小时重试，2.5 小时内须完成）→ 退市名单、交易所停复牌登记（日志 `runtime/paper/fresh_blind/evidence_refresh.log`）→ 补齐前向面板 →
重取窗口内的空洞（`repair_panel_holes.py --apply`）→ 重打分、盲测、健康检查。退出码：6 = 日历不覆盖当天，不猜工作日；3 = 补数停止（带日期 ST 证据不足 93% 的名字时先看 `st_manifest_v2.json` 的 `eng_st31.status`）；4 = 没有补齐。
`www.szse.cn` 拒绝连接时深市 ST 登记刷新不成，当天不合并新行情（限时后备见下）。

**巨潮拒绝（HTTP 403、429、555）**：2026-12-30 起它对自称 `research-crawler` 的请求都答 555，前几天的批量下载很可能是原因；截至 2027-01-02 仍是这样。这时：晨链的 ST 刷新问一次就停（退出码 77；停之前仍向深交所读一次它的 ST 登记，只存不用，见 DATA.md），当天本机任何程序都不再问（DATA.md“下载纪律”），限时后备也不用（它同样要读巨潮），下一个工作日再问；链的其余步骤照走，补数因缺 ST 证据而停。
三条命令（`PYTHONPATH=src AI_quant_venv/bin/python3 -m quantagent.data.ashare.cninfo_door …`，都不联网）：`status` 看标记、状态、当天次数和谁可以问；`close --reason "…"` 写下标记，此后只有晨链可问；`open` 在有人看过之后删去标记。
行情和打分停在最后一天，网站恢复后由下一次晨链补齐。手工至多一天问一次；不换地址、不换浏览器名称、不借别的工具去取；用别的名字得到应答不算恢复，`open` 只在网站放行之后用。放行时把各程序的名字统一成网站同意的那一个（现在 `http.py` 对所有网站自称浏览器，晨链等自称 `research-crawler`）。恢复之后的速度见 DATA.md“下载纪律”。
每次刷新在 `runtime/data/u0/pit/_st_announcements/refresh.log` 里以 `end <时间>` 或 `stopped <时间> rc=<码>` 结尾：77 = 被拒绝，75 = 某个网站没有应答，143 = 到了时限。
到最后取公司简称时才被拒绝的，照旧用旧名单发布。被拒绝或被转向（HTTP 302 等，以 75 结束，每半小时重试）的若只是一份公告（日志写明编号与地址，网站其余照常）：查过、确认一直如此之后，为它写 `pdf_text/<编号>.json`，内容 `{"announcementId": "<编号>", "url": "<地址>", "error": "<原因，查看人与日期>"}`，就不再问它。

**没有 cron 行、须手工运行的**（待所有者决定；下一次是哪天、上一次是哪天，看工作站 `/runtime?view=sources` 的「要你做的」）：

- 收盘快照 `scripts/u0_eod_snapshot.py capture --allow-network`：交易日 17:20 之后、次日 01:00 之前。**错过不能补。** 网页账户持有股票时接着运行 `dividends --held`（§3）。
- 对账前读深市停牌（ENG_EOD5）：`scripts/u0_cninfo_halts.py read --allow-network`，在 `reconcile` 之前运行即可，不必每晚运行（过去的日子一直读得到，该日北京时间 15:30 之后的读取才算数）；有整份为空的应答时，须在相隔至少 12 小时的两次运行中各读一次。通常 3 次请求，漏过的日子一起补。退出码 4 是还有交易日没读到或某项核对不过（看 `u0/pit/halts_cninfo/manifest.json`）；76 是网站拒绝（`HOST_REFUSED.json`，停下查原因）。
- 大盘指数点位（个股页的公式读）：`scripts/u0_index_levels.py --allow-network`，在收盘快照之后、日本时间 19:00（北京时间 18:00）以后运行
  （更早时最新的一天还不算结束，只会把前一个交易日再建一份）；漏了几天，下一次一起补上。3 次请求，写一个新的
  `u0/index_levels/<表里最后一个交易日>/`（有清单才算完整；写完的从不改写，同一天再建一份自动在后面加 b、c……）。没有定时任务；隔了几天不运行，页面在公式旁写“大盘指数只到 …”。
  退出码 4 是有行没过检查（000985 的 2011-08-02 一直如此），表照样写出。
- 一分钟行情 `scripts/u0_minute_bars.py capture --allow-network`：腾讯只留最近五个交易日，每个周末须运行一次（约 90 分钟）。建议的 cron 行：
  `0 10 * * 6 cd /home/shanhefu/QuantAgent && timeout -k 30 10800 AI_quant_venv/bin/python3 scripts/u0_minute_bars.py capture --allow-network >> runtime/data/u0/minute_1m/capture.log 2>&1`

### 健康记录 / Health record（`runtime/paper/fresh_blind/health.json`，`fresh_health/1`）

由 `scripts/fresh_blind_healthcheck.py` 每次运行原子重写；只含运行状态，不含任何候选业绩。字段改名或改义必须升 `schema_version`；新增检查不必。`WARN` 不写 `ALERT.txt`，不改变退出码。

| 字段 | 含义 |
|---|---|
| `generated_at` / `stale_after` | 生成时间 / 过了这个时间仍未更新 = 健康检查本身没跑，读者应显示为故障（周末顺延，不识别节假日） |
| `overall` | `FAIL` / `WARN` / `OK`，取各检查最差者 |
| `last_without_failures` | 最近一次 `overall` 不是 FAIL 的日期；从未有过为 `null` |
| `checks[]` | `id`、`title`、`status`、`since`（当前状态起始日）、`consecutive_failures`、`detail[]`（原因）、`evidence{}`（测量值） |
| `deadlines[]` | `id`、`date`、`days_remaining`、`action`（要运行的命令）：`trading_calendar_expiry`，以及后备启用且登记读不到时的 `st_backup_ends` |
| `first_read_refusals` | 盲测首次揭盲还差的条件（`fresh_blind_status.py::first_read_refusals`）；`null` = 没能算出来，不是没有 |
| `blinding` | 固定声明 |

检查 `id`：`ledger_chain`、`daily_run_recent`、`daily_run`、`candidate_S1` / `candidate_S2` / `candidate_S3`（最近一次运行没有逐候选记录时改为一条 `orders`）、`panel_freshness`、`panel_integrity`、
`fidelity_certificate`、`trading_calendar`、`exchange_evidence`、`st_register`、`eod_snapshot`；补救运行过时另有 `auto_remediation`；检查自身崩溃时只有一条 `healthcheck`。

- `daily_run`、`orders`、`candidate_*` 的 `since` 与 `consecutive_failures` 来自账本：每个运行日取最后一条记录，连续多少个运行日不是 OK。其余检查按健康检查运行过的天数计，从首次记录起算。WARN 也计入。
- `candidate_*` 的 `evidence.blocking[]`（`symbol`、`reason`、`sessions`、`first`、`last`）：模拟器拒绝的证券与日期。被拒绝的候选当天不写目标权重、成交或加密业绩文件。
- `panel_freshness`：缺 ≥ 2 个已公布收盘（16:00 CST 起算）的交易日 FAIL，runner 记 STALE；日历不覆盖当天 FAIL。只数交易日（`calendar_notices.sessions_behind`）；影子日登记自 Cycle 33 起同此口径，此前按 4 个自然日，不追溯。
- `trading_calendar`：剩余 < 30 天 WARN，< 10 天 FAIL；与新浪冲突 FAIL；10 天内的交易日仍只有国办通知支持 WARN；日历 manifest 缺失或为空至少 WARN。
- `exchange_evidence`：登记 > 4 天未完整读取 WARN，> 10 天 FAIL，从未读取 WARN；最近一次读取失败或被拒绝至少 WARN。天数从生效表的那次读取算起。
- `st_register`：深市 ST 登记落后于已公布交易日 WARN；后备在用 WARN；已停用而开关仍开 WARN；后备被拒绝、已有登记读取而未核对、已发布的行不再生效、台账与生效行数不符（含台账丢失）、面板里仍有核对出的错行 FAIL。
- `eod_snapshot`：最近五个交易日中缺失的快照与拒绝原因，WARN。
- `fidelity_certificate`：打分程序在 2025-06-02 → 08-29 重算的分数须与训练时存下的一致（日内秩相关中位数各 ≥ 0.99），102 个输入也逐项核对。通过不等于持仓相同：每日前 10 名与存下的合成分数相同的占 79%。
  代码、包版本或冻结的输入改变后，下一次 `fresh_blind_daily.py` 先重新检验（约 4 分钟），不通过就不打分；旧证书按哈希改名保留。手工检验：`scripts/forward_daily_inference.py --validate --device cuda --allow-network`。

**`configs/register.json`** 是工作台“等你决定”和“研究问题”的来源：提出问题、得到答复、登记预注册或得出裁决时，在同一次提交里更新它。偏离若让某个揭盲条件无法满足，写 `"blocks": "<条件 id>"`（id 见 `services/quant_api/services/governance.py::CONDITIONS`），
解决并删掉之前，上线条件页一直把它列为没有满足。测试要求每个预注册文件都有一行，EXPERIMENT_LEDGER 里每条盲测偏离（D-F…）在 `deviations` 里都有一句大白话。

### 盲测打分 / Blinded scoring

- **输入**：冻结的模型、公式、存下的分数登记在 `configs/fresh_scoring_inputs.json`（哈希与项目所有者的决定）；文件改变或没有决定就不打分。检验还需要训练数据 `training_dataset_alpha181_exec_v89_plus7clean.parquet`（8.5 GB）：
  清理数据时保留，否则代码一改变就不能再打分。
- 每行分数带输入的编号，编号不同的不能相加，只能用 `fresh_blind_daily.py --rescore` 整窗重算；新分数算成后才替换旧的，编号不同或不是按段打的旧分数留档在 `daily/scores_with_other_inputs/`。
- **按段重算**（`scripts/score_segments.py`，规则见 EXPERIMENT_LEDGER“分数的股票范围”）：窗口里每有一只停牌股复牌，就在那天分段。全部各段成功才替换；任一段失败、少一个交易日、或期间面板变了，什么都不替换。
  06:00 链每天都用 `--rescore`；分数文件的 `scored_to` 为空（每日追加的行）或界限与现在的面板不符时，首读被拒绝。
  各段合计限时两小时，2026-12-26 实测 11 段共 40 分钟（内存 6–8 GB，显存 2.4 GB）；用时在日志与每日记录的 `rescore_s`，接近 100 分钟时先查原因，不要直接放宽限时（窗口开始以来从未复牌的 4 只若都复牌，估计约 75 分钟）。
- 整窗重算没有成功时留下 `daily/rescore_due`，此后每次运行都重算整窗，成功后自动删除。
- **沪深 300 收盘价**（`runtime/data/v7/raw/index/csi300_daily.parquet`）从新浪取，文件丢失会自动重建；取来的与已存的不同，或缺一个交易日，就停止打分，文件不变。先用另一个来源查明哪个对：
  已存的对，不要删行（删了会把错值存进去），用另一个来源补上缺的交易日并写明来源；新浪的对，先登记为协议偏离，再改文件并整窗重算。
- **某候选当日的文件**（委托、成交、加密绩效）要么齐全，要么没有；同日重跑失败时，先前那一套移到 `fresh_blind/superseded/<日期>_<候选>_<时间>/`。账本末行残缺时，运行在发布任何文件之前就停止，健康检查报 `LEDGER_CHAIN_BROKEN`。

**重算涨跌停标志**（人工决定后才运行；会改变盲测账户可成交的范围）。2026-12-23 已应用一次（D-F5）。ST 状态若再次事后更正，先不带 `--apply` 看报告，登记决定后再应用。与 06:00 链互斥，链在运行时以 73 退出。

```bash
AI_quant_venv/bin/python3 scripts/recompute_limit_flags.py --report-dir <新目录> --apply rounding,band
```

### 深市 ST 登记的限时后备（ENG_ST33，2026-12-24 起启用）

规则见 DATA.md “ST / 风险警示证据”一节。

- **开关** `configs/st_sz_backup.json`：`enabled` 为 true 且 `decision` 写明谁、何时决定才生效；经提交并入 main。撤回：`enabled` 改回 false 并提交，再运行 `u0_st_sz_backup.py begin`（不要在 06:00 任务运行时；或等下一次刷新）撤下后备行。
  已写入面板的行情保留；发布过后备行时，健康检查保持 FAIL，直到登记恢复并核对完。
- **运行**：06:00 链的登记尝试全部失败后再做最后一次刷新，此时才允许用后备（留出 25 分钟，仍在 `ST_DEADLINE` 前结束）。每次刷新先 `begin`：撤下前一天的后备行，恢复最后一次完整读取的表。所以拒绝、中断或关闭之后，生效的总是那张表。
- 结果与拒绝原因写 `runtime/data/u0/pit/_st_sz_backup/status.json`。同目录的 `journal.parquet`、`last_read/`、`notices_seen.json` 不得手工删除：缺台账或公告记录即拒绝。
- 登记恢复后自动逐行核对（`NOT_COMPARED` 表示有行没有可比状态，先查明再继续）。有不同：证据表已按登记更正；面板用 `scripts/u0_st_sz_backup.py correct-panel --output <新文件>` 写出更正后的副本，审阅后在 06:00 链之外人工替换并重打分。

**两份当日名单（ENG_ST36，检验已通过，未启用）**：开关 `configs/st_two_lists.json`，格式与上面相同，只有项目所有者可以同意打开；`u0_st_two_lists.py publish` 另外要求 `replay` 的结果为 PASS，并要求 EXPERIMENT_LEDGER.md 里有填好日期的 D-F11，且两处列出第二结果的编号条目都写上了它（按代号找，改写措辞不影响）。深交所登记与两份名单的深市行有一行相反，它就写下 `_st_sz_backup/ended_ENG_ST36.json` 并停用，这个文件不得删除。打开后，06:00 链在刷新以 77 结束、或以 75 用完重试后调用它，
不再调用 ENG_ST33 的后备。它离不开每个交易日当晚的收盘快照和次日早上的名单（06:00 之前至多试三次）：漏一份，行情就停在前一天，直到登记恢复。
`status.json` 的 `needed_without_a_state` 列出补数程序还缺哪只股票、哪一天的状态；有日期的退市股票从退市日起不再需要。撤回、状态文件、核对与更正同上。

### 接受一次被拒绝的登记变更（人工判断）

`halts` / `delistings` 拒绝丢失、改期已知行，以及重开或延长已结束的停牌。确属更正（取消停牌、更正起始日、退市改期）时，先核对交易所公告，再逐行确认：

```bash
AI_quant_venv/bin/python3 scripts/u0_pit_intervals.py halts --start 2026-04-01 --allow-network \
  --accept-change 002808.SZ@2026-05-06 --reason "公告编号与依据"
```

日期取被拒绝行的**旧**起始日（错误信息里已给出）。只放行写明的行，其他矛盾照旧拒绝；旧行、新行、理由、时间写入 manifest 的 `acknowledged`。没有对应变更的确认会报错并以非零退出。

### 第二来源写入盲测面板与撤回（D-F10；准备好，**未运行**）

写入内容：ENG_DATA34 (b) 的 255 根日线、ENG_ST35 的沪市 ST 证据及随之改变的涨跌停标志。

- **前提**：代码已并入 main；项目所有者已同意，决定写入 `configs/second_source_apply.json` 并提交（同意之前不得建立该文件）。`--apply` 只接受 `second_source.ACCEPTED` 按路径与 sha256 登记的两个文件；缺任一项即拒绝，只能演练（`panel --output <新文件>`）。
  审阅另列、命令**不**检查的前提：先在副本上整窗重打分演练，登记第二结果，保留旧面板、改动的旧单元格与旧分数；写入后整窗重打分并重跑 S4 replay。
  格式（尖括号处填实际内容，`decision` 须含日期）：

```json
{"registration": "ENG_ST35", "enabled": true,
 "decision": "project owner, <YYYY-MM-DD>, asked <问题>: <回答>",
 "sha256": {"missing_bars.parquet": "<64 位>", "st35/st_evidence_sse.parquet": "<64 位>"}}
```

- **时段**：每日任务之外（06:00 链与 08:00 守护都已结束，离 16:30 至少三小时；周末最好），显存至少空 3 GB。依次运行，退出码与下表不同就停下：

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
| 1 | 0 | `mkdir` 报文件夹已存在：以前应用过，见“再次应用” |
| 2 | 0 | 73：别的任务在写面板，什么都没有改，过后重来；1：被拒绝，或中途停下（此时已留下 `rescore_due`） |
| 3 | 0 | 1：`failed_job_count` 不为 0。只有 `prediction_status` 为 `OK` 且 `daily/rescore_due` 已消失才可继续；其余失败项记下原因，不影响第 4 步 |
| 4 | 0 | 其他都是没有做成 |
| 5 | 2（S4_NOT_READY）或 0 | 为 2 时看输出的原因：不得有 “a registered result cannot be built”；其他是出错 |
| 6 | 2（REFUSED） | 首读条件目前没有全部满足，2 是正常的；0 表示能测量的条件都已满足，**并不是**可以首读 |

- 第 2 步的输出应为：255 行、`is_st` 254 格、涨停 16、跌停 19，COMPLETE；不同就撤回。它在改面板之前就留下 `daily/rescore_due`：从那时起每次每日运行都重算整窗，直到成功，所以第 3 步没有成功之前不要离开。
- 旧面板留在同目录的 `market_panel.before_second_source_<旧 sha256 前 12 位>.parquet`（路径见 `second_source/panel_apply.json`），08:00 守护不会删除它，须人工删除。
- 第 3、4 步因显存不足中断：什么都没有被覆盖。第 3 步直接重来；第 4 步先把 `second_source_before.partial` 移开。
- 完成后把第 1、2、4 步的 sha256 与账本记录的哈希补入 EXPERIMENT_LEDGER 的 D-F10，状态改为“已应用”，并提交。
- **应用之后每次再整窗重打分**，旧日子的分数可能随之移动，证书便以 “other scores” 拒绝：把 `second_source_before` 改名移开，运行 `$PY scripts/state_before_second_source.py --again <移开的文件夹>`，再出证书。

**撤回**，依次（新的 shell 先输入 `PY=AI_quant_venv/bin/python3; K=runtime/archives/audits/cycle33/second_source_scores_before`）：

1. 另存现在的分数：`U=runtime/archives/audits/cycle33/second_source_scores_undone_<日期>; mkdir $U && cp -p runtime/paper/fresh_blind/daily/{composite_forward,sleeve_scores}.parquet $U/ && sha256sum $U/*.parquet > $U/sha256.txt`。
2. 把 `configs/second_source_apply.json` 的 `enabled` 改为 `false`（或删去该文件）并提交：否则 `--apply` 不经新的决定就能再写一次。
3. 留下重算的标记：`$PY -c "import sys; sys.path.insert(0, 'scripts'); import fresh_blind_daily as d; d.ask_for_rescore()"`，再把备份放回。下面的命令同时取 06:00 链、补齐任务与每日运行的三把锁；先复制再改名，不要用硬链接，备份保持原样。
   它因锁被占而拒绝时，过后重来先再留一次标记：正在跑的重打分成功后会删掉它。

```bash
d=runtime/data/v7/silver/market_panel
flock -n runtime/paper/fresh_blind/.catchup_supervisor.lock flock -n $d/_staging_catchup/.catchup.lock flock -n runtime/paper/fresh_blind/.daily_run.lock \
  sh -c "cp $d/market_panel.before_second_source_<12 位>.parquet $d/.undo.tmp && mv $d/.undo.tmp $d/market_panel.parquet" \
  && echo restored || echo "nothing changed: a lock is held or the copy failed"
```

4. 把 `runtime/archives/audits/cycle33/second_source_before` 改名为 `second_source_undone_<日期>`（不删；留在原名证书就不出）。
5. 再运行上面第 3、5、6 步。备份之后已补进新交易日时，只做第 3 步（现用分数会变短），5、6 等 06:00 链补齐并再整窗重打分之后。面板与当时相同、`$K` 又是按段的分数时，应与 `$K` 相同（网络的分批误差已见最大 1.5e-7）。

- **备份之后的每一次补齐与更正一并丢失**（06:00 链、16:30、空洞修复、部分交易日删除、涨跌停重算）：缺的交易日等 06:00 链重新抓取、再整窗重打分，人工更正须重做。到那时为止不得出 S4 证书，也不得首读。
- **再次应用**（须有项目所有者新的决定）：先把旧的 `$K` 改名为 `second_source_scores_before_<当时的日期>`（不删，也不覆盖），再从第 1 步开始。

### 首读之前的分红送转

盲测面板没有分红、送转或复权的列，模拟器只在面板有 `ca_cash_per_share` / `ca_share_ratio` 时才记入现金与红股，所以持有的股票除权除息那天，候选与 S0 都记成亏损。
须把分红送转与复权因子续到最后交易日、接入评估，并单独登记为一条偏离；没有做到，不得首读（D-F9 的顺序；“首读十三道闸门的算法”第 1 点）。认证面板用的 `u0/pit/corporate_actions.parquet` 止于 2026-08-03，不得覆盖；续好的表在 `u0/pit_2026-12-26b/`（DATA.md §0），续接执行面板与网页纸面账户读（`paper_market.py`，每个完整的 `u0/pit*/`）；盲测评估未接入。
首读第 ① 步之前最后一次打分，用按段的整窗重打分（`--rescore`）；`state_before_second_source.py` 随后用同样的分段重做。

### 续接执行面板（每月一次；内容与缺口见 DATA.md“续接执行面板”）

下一次 2027-01，依次输入（`<日>` = 最后一个已收盘的交易日；`<今>` = 当天日期；`PY=AI_quant_venv/bin/python3`）：

```bash
$PY scripts/u0_extend_panel.py fetch --allow-network --through <日>      # 要 TICKFLOW_API_KEY（环境变量，或 --env-file）；约 5,600 只、每分钟 8 个，约 12 小时
$PY scripts/u0_extend_panel.py assemble --through <日>                   # 不联网，写 panel/extended/<日>/
$PY scripts/u0_pit_intervals.py factors   --allow-network --max-minutes 300 --out-dir runtime/data/u0/pit_<今>
$PY scripts/u0_pit_intervals.py dividends --allow-network --max-minutes 300 --out-dir runtime/data/u0/pit_<今>
$PY scripts/u0_extend_panel.py execution                                 # 不联网，约 35 秒、4.6 GB 内存；用最新的 panel/extended/ 与 pit_<日期>/
```

- `fetch`：工作日 05:45–13:10 自行停下，其间也拒绝启动；周五晚上开始最省事。退出码：0 全部有回答；2 没写 `--allow-network`；1 拒绝（让出时段内、`<日>` 未收盘）；73 另一个取数程序占着配额；75 还有剩余 ⇒ 原样再运行，已取的不重取。0 之前不要 `assemble`。
- `assemble`、`execution`：0 `COMPLETE`；4 已写出但 `INCOMPLETE`，缺口在 manifest 的 `gaps` 与 `missing`，缺什么补什么后再运行；其他为拒绝，屏幕写明原因。
- `factors`、`dividends`：重取全市场，写入新文件夹（不写 `--out-dir` 时拒绝；`pit/` 不得覆盖），中断后同一命令续取。manifest 中 `failed` 为 0、`symbols_with_data + empty` 等于全部股票才算完整；`failed` 不为 0 就原样再运行，只重问失败的页面，这样的文件夹面板拒绝使用。股票范围 = 证券主表 + 最新 TickFlow 名单中其后上市的 A 股。
  须在 `<日>` 的次日或更晚读：页面只算知道前一天为止的除权。沪市、北交所的 ST 证据由平日 06:00 链续到前一交易日，所以 `execution` 放在下一个 06:00 链之后。
- 只补其后上市的股票、不重取全市场（没有复权页面的，面板不允许买入）：`$PY scripts/u0_pit_intervals.py factors --allow-network --continues <最新的 pit_<日期>> --out-dir runtime/data/u0/pit_<日期>b`，`dividends` 同样（约 2 分钟）；沿用的页面保留各自的读取时间。
- **新退市**：看 manifest 的 `written_off`；某只的 `kind` 是 `unknown`（不当作零）时，查巨潮公告，在 `configs/delisting_outcomes.json` 加一行（换股与现金类须附公告、sha256 与原文；同时改 `counts`、`register` 与登记表副本），再运行。表中退市日与登记表不同则拒绝。
- **689009.SH**：在巨潮查它有没有新的权益分派公告，写入 `configs/notice_distributions.json`，并把 `searched_at` 改成查询的时间；不改，它在旧时间之后重新变为不可买。
- 每次写入新文件夹 `execution_v<n>/`，从不覆盖；生成期间输入有变动则拒绝写出。`--through <日>` 或 `--start <日>` 只供核对，必须同时用 `--out` 写到别处。

### S4 的公司财务数字：续写与查更正（人工运行，联网）

登记与规则：`docs/research/preregistrations/ENG_S4Q35_preregistration.md` 第 9 节。

```bash
AI_quant_venv/bin/python3 scripts/u0_quality_features.py renew --base <旧文件夹> --out <新文件夹> --allow-network
```

- **没有查过更正的文件不能用于首读。** `s4_batch_replay.py` 要求数据文件旁有 `manifest.json`：两个数据文件的 sha256 相符、`quality_status` 为 OK、`looked_on`（查更正的日子）晚于最后一个打分的交易日；缺任何一项即 NOT_READY。
  `build` 生成的文件（如 `quality/v1`）没有 `looked_on`，在做过一次没有未处理命中的 `renew` 之前一律 NOT_READY，这是对的。没有新交易日时也可以运行。
- `build` 只写到 2026-12-24；之后的交易日只能由 `renew` 续写。
- **一天的次数不够用**：2,842 家每家问 1–2 次（2026-12-26 一次约 4,370 次：1,525 家期间没有公告，各多问一次），超过晨链以外每天的 2,500 次，而换了一天要全部重查。程序开始时说明要几次，当天剩余不足就一次也不问，并给出要先运行的那条 `cninfo_door allow … --reason …`（DATA.md“下载纪律”）；运行它，再重跑。
- 约 80 分钟（巨潮每秒最多一次；平日 05:45–08:00 自行拒绝，退出码 3）。中断后同一天再运行，从断处继续；换了一天全部重查。写到 `<新文件夹>.partial`，全部写好才改名；中断留下的查明后自行移开。
- **退出码 3**：查询失败、连续 5 次失败，或有未处理的命中；全部列出，什么都不写。命中的读原文后记入 `configs/s4_quality_notices.csv`：`finding` 必填；
  有更正的另写季度、生效日与金额（元，本年累计；银行券商的营业成本留空），三者要么齐全要么全空。季度须是已结束的季末，生效日不早于公告日、不晚于查询日。已写入文件的条目不得再改：改了就拒绝。
- **东方财富的金额变了的季度，必须有数值相符的条目**：重取的利润表、资产负债表里该季度（或它的上年末权益）金额有变化时，最新一条条目算出的三个比率须与新数字相差不超过 0.05 个百分点，否则以 3 停止。
  确有理由不同时，把该季度每一张变化的表的 `finding` 写成以“与东方财富不同：”开头并说明原因。2026 年一季报的表不重取，不在此列；东方财富尚未改动时也无从核对，条目须由人与原文复核。
- 只是修订制度、章程的公告不算命中，但每次列出（清单的 `bylaws_not_counted`；全部公告在 `quality/_raw/renewal/<日期>/found_*.csv`）；同一只股票的金额有变化时照样算命中。
- **更正日落在旧文件已有的日子里时**，不续写：先记入条目，再 `build --out A`，然后 `renew --base A --out B --instead-of <旧文件夹> --allow-network`。只允许该股票自更正日起的行改变，逐行列出，旧文件夹保留。
- 新文件用于 S4：改 `scripts/s4_batch_replay.py` 的 `QUALITY` 并提交，再出证书。

### FUND_F33 的月末名单（人工运行）

规则：`docs/research/preregistrations/FUND_F33_preregistration.md`。用时为 2026-12-26 实测。

```bash
PY=AI_quant_venv/bin/python3
$PY scripts/u0_eod_snapshot.py capture --allow-network            # 每个交易日 17:20 → 次日 01:00，约 15 秒，联网
$PY scripts/fund_forward.py month-end --allow-network             # 月末当晚，在快照之后：依次 inputs、list、status，平常月份约 40 分钟（巨潮每秒 1 次，至多约 2,350 次）；其他日子只说明无事并以 0 退出
$PY scripts/fund_forward.py status                                # 随时，约 15 秒，不联网：列出会挡住下一份名单的每一件事，以及输入的覆盖率
$PY scripts/fund_forward.py pushed --signal <日> --run-id <CI 编号> --created-at <CI 的 created_at>   # 推送之后，记下远端的时间
$PY scripts/fund_forward_value.py value --month <YYYY-MM>         # 某月末的价值，约 10 分钟、约 15 GB 内存，不联网：先补齐当月离市股票的结果表、当月 `pit_<日期>` 与续接执行面板（须含月末后一个交易日）；所有者没有同意时拒绝（登记文件 §11）。全程占着本账的锁：月末当晚不得运行，否则 `list` 与 `month-end` 以 73 退出
```

月末当晚的次序：快照 → `month-end` → 把输出的 `record_hash` 写入 EXPERIMENT_LEDGER，提交并推送（下一交易日 10:15 之前）→ `pushed`。

- **首个月末之前（12-30 为止）**：把登记好的分支并入 main，在主文件夹运行 `status`，“would stop it now” 须为空。之后直到名单推送：不改 main 的六个程序文件（`fund_forward.py` 两个、`fund_c33.py`、`slow_characteristics.py`、`share_capital.py`、`industry_sw.py`），
  不动 venv，`docs/research`、`src`、`scripts`、`configs` 下不留未提交的文件（一个多余的文件就够拒绝）。
- **每个月末前几个交易日**：`fund_forward.py inputs --signal <当天> --only listing statements --allow-network`，把新报告提前读掉，也提前看到障碍。4、8、10 月必做（2026 年 4 月有 8,318 份报告、8 月有 5,016 份），而且要分几天：晨链以外每天合计至多 2,500 个请求，到数即停。
  **没读完就第二天用同一个 `--signal` 重跑，读完（`inputs` 正常结束）才换新的日子**：每个信号日有自己的下载库，没完成的文件夹不会被下一个日子读到，每天换日期等于每天从头来。
  四月末：2026-04-28、29 两天各来 1,545、1,841 份，每换一个日子另需约 510 页目录。28 日之前把更早的全部读完，29、30 日才能各在一天的次数之内做完；来不及才用 `cninfo_door allow`（DATA.md“下载纪律”）。
- **信号日当晚**：快照须在次日 01:00 之前取到，**不能补**：错过即没有这个月的名单。之前 19 个交易日缺快照时，可用续接面板 `panel/extended/` 的日线代替；两者都没有就拒绝。
- **下一份**：2027-01-29，需要 1-26 至 1-29 四晚的快照；名单截止 2027-02-01 10:15（第一份 2026-12-31 已按时做成）。400 行读数的核对（`scripts/fund_forward_check.py`）已通过：错 1 行，允许 2。

出错时：

- **`inputs` 停在某一项**：重跑同一命令，做完的项目保留。股本表中断后从头开始（约 12 分钟）。只缺行业或股本表时，可直接运行 `list --signal <日>`，它会用 35 天内的旧表。
- **“stored announcements” 不再列出**：先重跑一次；仍如此就到巨潮网站查这几条，确已撤下的用 `--withdrawn <编号> …` 指名重跑，原读数不变。只有同一天、同一种文件换了编号才自动算作找到；当天的摘要或更正后的版本不算。程序不记住这个答复：只要那条公告的日期还在重问的 70 天之内，以后每次 `inputs` 和 `month-end` 都要再写一次，否则拒绝。
- **`HOST_REFUSED.json`**（退出码 5）：巨潮拒绝了本机。当天不再问，也没有别的办法。次日早晨的次序：① 晨链的 ST 刷新问到了巨潮（日志以 `ST register refresh end` 结束）；② `cninfo_door status`：`refused` 为空；③ 看过原因，`cninfo_door open`，并删去 `fund_forward.py status` 指出的本月文件夹里的那个 `HOST_REFUSED.json`；④ 用**同一个** `--signal` 重跑 `inputs`；⑤ `list`；⑥ 10:15 之前推送。
  “requests to cninfo are used up”不是拒绝：次日用同一个 `--signal` 重跑即可。
- **退出码 73**：另一个 `fund_forward` 正在运行。等它结束，不要删锁文件；锁随进程结束而消失。
- **“was changed after it was written”**：那个输入文件夹与清单不符。改名移开（不删），重跑 `inputs`。
- **“the network belongs to the morning job”**：平日 05:45 起到 06:00 链用完巨潮为止不联网。17:00 以后只看它是否还占着锁，早上中途停下的链不再挡住当晚。
- **账本坏了（torn tail：末行没写完）**：先复制 `runtime/paper/fund_forward/ledger.jsonl` 留档，再删去最后那半行（其他行一字不动），运行 `status`。`ledger.head.json` 指的是半行之前的条目，不用改。其他种类的损坏不要自行修改，先查明。磁盘不足 5 GB 时程序事先拒绝。
- **改了代码、库版本**：先提交，`prove`（24 个月约 4 分钟，不联网），再更新登记文件 §10 的 sha256。
- **更正读数**：重建为新版本，改 `scripts/fund_forward.py` 的 `BASE_TABLES` 与 `BASE_COVERED`（不改 `fund_c33.py`），提交、`prove`；下一份名单自动从新版本重新续接。

没有定时任务。若项目所有者同意，应为：交易日 17:30 取快照、20:30 重试；每个交易日 21:00 运行 `month-end --allow-network`（只在月末做事），23:00 再运行一次。

### 混合模型的一晚（`scripts/hybrid_tonight.py`，联网；每个交易日收盘后起一次）

一条命令走完一晚：依次调用收盘快照、分钟线、退市名单、资金流各表、当天数据文件夹、指标、规则三的询问和名单的程序，等到该等的时刻，已经做完的不再做。它自己不计算、不判断，也没有跳过检查的选项。没有名单的交易日，收齐数据后也按名单日的规则问一次，不打分、不写账本，状态里写明今天会有什么反对出名单。**下面都是北京时间。**

```bash
$PY scripts/hybrid_tonight.py --allow-network               # 当天 15:30 之后、次日交易日 09:15 之前；建议 16:30 起
$PY scripts/hybrid_tonight.py --allow-network --rehearse    # 演练：任何交易日都走到规则三的询问为止，不写账本
```

- **什么时候**：每个交易日都要起，不只是名单日（每五个交易日一次，由程序判断）；收盘快照午夜后不能补，漏一天，后面的数据就接不上。中途停了、重启了机器，再运行同一条命令即可；多起几次无害，同时只有一个在运行，后来的说一声就以 0 结束。
  演练也占这把锁，所以不要在名单日晚上演练。演练取到的是带自己时刻的真实数据，写进同一条数据链，当晚的正式运行直接接着用，规则三照这些时刻判断。
- **数据在哪里**：只由 `--data` 决定（默认是所在检出的 `runtime/data`），每个程序都按它读写；状态里的 `data` 和各步日志都写明用的是哪个文件夹。从别的工作树起，要写 `--data /home/shanhefu/QuantAgent/runtime/data --book /home/shanhefu/QuantAgent/runtime/paper/hybrid_evening`。
  `hybrid_evening.py` 固定读主检出的 `runtime/data`，当天数据程序调用的 `u0_flow_tables.py` 也固定读所属主检出的那一份；`--data` 指向别处时，取完收盘快照就停下并说明。
- **模型**：只用 `configs/hybrid_evening_model.json` 写明的那一个，默认在 `runtime/data/u0/hybrid_evening/kept/<sha256 前 12 位>/`（`--model` 可另指）。没有它时照样收集全部数据，状态从一开始就写明不会有名单及原因。
- **一晚进行时不要动程序**：各步是先后分别启动的。从起命令到它结束，不要在它所用的检出里合并、切换分支或改文件，否则前后几步用的不是同一版程序。
- **被网站拒绝**：记在 `tonight/refused.json`，到次日 07:30 以前任何一步、任何一次启动都不再问它；早上那次若来得及（按最近五晚各步用过的最长时间估计，记在 `tonight/times.json`；还没有测过的步骤用脚本里 `MEASURED` 的试跑时间，那里也没有的按时限的一半算），名单仍可做出。
  例外是收盘快照，它不能补：除明确拒绝以外，不论怎样结束（“太快”或“现在不行”、程序出错、被杀、超时、磁盘不够）都再取，前六次每隔半小时，以后每隔一小时，到 23:30 为止；明确拒绝（401、403、451）就不再问，状态 `stopped`，数据链到此为止，须用 `hybrid_later_tables.py base` 重新开始。
  `www.szse.cn` 每晚最多问六个问题（按退市名单日志里实际问的次数，跨启动累计，记在 `tonight/counts/`，断线重问也算），其中两个留到次日 07:30；答回来的不是名单（例如一页文字）也当作拒绝。等它的时候先读资金流各表。
- **资金流各表的来源没有答完**（`datacenter-web.eastmoney.com` 一页等 75 秒，5、20、60 秒后再问；同一页第四次、或一晚第六次没有回答，或已经读了 24 分钟，那次读取就按它自己的规则结束。本命令给 `flows` 60 分钟、`day` 90 分钟，慢慢传完的最后一页也放得下）：状态写明是来源没有回答、哪几张表还没读到、几点再问，不说成“还没公布”。一次也没问到的表还要隔半小时读两遍，所以一晚可能读三遍以上；来源整夜不答时，留两次到早上再试，第一次按整张读完的时间往回算，早到它被拒以后第二次仍来得及出名单；第二次比最迟时刻早五分钟。
- **每月整张重读**：每份状态都写明股本、行业、融资融券上次整张重读是几天前、还有几天到期（35 天起名单带标记，70 天以后不打分）。这条命令不替你运行，到期前要自己起：`hybrid_later_tables.py monthly` 与 `u0_flow_tables.py margin`；后者占着当晚读表用的同一把锁，可长达约 50 分钟，所以只在前一晚已经读完、或过了 09:15 才起。
- **机器的原因**：显卡打不开或显存不够（`list`、`late` 以 4 结束）、程序被信号结束（内存不够、被杀）、超过时限，都在十分钟后用同样的输入再做，只要到 09:15 还来得及；重新启动也接着做。要联网的程序一次启动最多再做六次。分数写下以后，只有重算核对会再做。
- **记录文件坏了**（断电可能留下空文件）：移到 `tonight/aside/`，状态写明，不因此停下；不知道谁拒绝过，就到 07:30 为止谁也不问；不知道问过几次，就当作已经问完。收盘快照不受这两条限制。取到收盘快照以前，状态、日志、计数或锁写不下来只在屏幕上说明，照样去取；取到以后仍写不下来才停。交易日历读不出来或早已到头时，工作日仍先取当天的收盘快照（它的程序若拒绝，状态里写出原话），再停下。退出码、账本结论、表名或状态里的写法是这个命令不认识的，就停下并说明原因，不当作认识的处理。
- **重算核对**：名单算完紧接着用同样的输入再算一遍；两遍相同以前，状态只说“还没有重算核对”，不说有没有名单，更不说内容。两遍不同，这一晚作废，不再重算，退出码 75。
  第二遍被机器打断的（断电、被杀、超时、显卡），下一次启动在收盘快照之后自动补做，过了 09:15 也可以，最迟到下一个信号日 22:00，到时没有做成的作废；没有开关，也不用人决定。程序自己出错结束的不再重做，同样到期作废。
- **看进展**：`runtime/paper/hybrid_evening/status.json`（中英两种文字；状态、正在做的步骤、原因、下次再试的时刻）。正在运行的步骤写明从几点开始、通常要多久（最近五晚的最长时间，没有就用试跑时间；没量过的写明最多多久）；演练的每份状态第一句都说这是演练。一晚以后才做的整张重读写“在这一晚之后”，日期比今天还晚的旧状态不算数。工作时 `at` 至少每五分钟更新一次：状态是 `collecting` 或 `refused for now` 而 `at` 更旧，就是它已经不在了。
  演练的状态在 `runtime/data/u0/hybrid_evening/tonight/<日期>_rehearsal_<第几次>/status.json`，同一文件夹的 `rehearsal.json` 写明所用模型与各程序的 sha256；每次演练都重新计算、重新询问，旧的演练文件夹可以删。各程序的原始输出在 `tonight/<日期>/logs/<步骤>.log`；每次启动的那一行是北京时间，程序自己印的时刻都带时区，退市名单的是 UTC（`+00:00`），没有东京时间。
- **停止**：对 `hybrid_tonight.py` 的进程发 SIGTERM（`kill <pid>`）；它结束正在运行的子程序，写下 `stopped`。强行结束（`kill -9`）也不会留下子程序；连看管子程序的进程也一起被杀时，下一次启动会结束确属本命令的遗留进程，不能确定的只报出进程号并停下，由人查看。最迟在次日交易日 09:15 自己结束。
- **退出码**：0 做完（也包括：规则三到最后都不同意、没有名单能满足限制、没有指定模型而数据已收齐、无事可做）；2 命令写错；4 停下，原因在 `status.json`，处理后再运行同一条命令；75 这一晚已经结束而有东西没读到或没做完，或这一晚作废。
- **交易日历**只到 2027-12-31：最后 30 天每份状态都提醒，最后一个交易日取完收盘快照与分钟线后以 4 停下；要先接上新的一年。
- 每一步以哪个文件为完成的凭据、时限多长，见脚本开头的表。做了一半的数据文件夹移到 `tonight/aside/`，可以删；`tonight/<日期>/inputs_*` 要留到下一个交易日查完晚录入的增减持。开始每一步前磁盘至少要有 8 GB，每次算指标以前（被杀以后再算也一样）内存至少要有 32 GB 可用，最后十分钟里 29 GB 就够（不够就等，状态写明在等内存、从几点等起，等到最后没有名单也写明是内存；实测 `inputs` 一个进程最多用到 27.9 GB）。

### 公告索引（人工运行，联网）

**现在不运行**：表 `v2` 没有通过最后两项检验，不用于研究；巨潮也拒绝本机（DATA.md“下载纪律”）。命令、闸门与以后再用的条件见 DATA.md“公告索引”。以后若再用：

- 对巨潮每秒至多 1 次、每天的次数有上限（退出码 75：当天到此为止），平日 05:45–08:00（东京）不发请求；下载进行中不改 `u0_notice_index.py`，重启必须跑同一份代码。
- 第一个非正常答复即停，留下 `HOST_REFUSED.json` 或 `REFUSED.marker`：人工查明原因、删掉之前不再请求。进程异常退出（应答格式意外）不留标记：看日志，不要以为它还在运行。

## 2. 任务控制 / Job control（JobRunner）

规则正文见 AGENTS.md“任务控制”。另有两条：

- `blocked`（退出码 4）也是终态：按当时的设置没法执行、什么都没有检验，既不是结论（`rejected`，退出码 3）也不是故障。
- 没有人看到退出码时，先采用任务自己打印的结论；连这个也没有，才记录 `exitStatusObserved=false`。

## 3. 纸面账户 / Paper account

- 连续纸面循环：`quantagent paper-*` 命令（`src/quantagent/cli/paper.py`）；HTTP：`/api/paper/*`。实盘路径终态 `LIVE_DISABLED`。网页委托的规则见 [UI.md](UI.md) §3。
- 风控：日亏 ≥ 开盘净值 5% ⇒ 当日停止买入、次日恢复；回撤 ≥ 20%（相对历史峰值）⇒ 只减仓锁，人工解除（峰值重新锚定到当前净值）：
  `quantagent paper-clear-kill-switch --confirm --author <名字> --reason "<≥8 字理由>"`。`--ledger` 指账户自己的账本：网页账户是 `runtime/paper_orders/` 下的 `operational.jsonl`，先停网页服务再运行。
- 连续循环未提供行业图（`--sector-map`）时一切 BUY 被拒绝 `industry_unmeasured`；网页账户默认读带日期的 `u0/pit/industry_sw/`，`QUANTAGENT_PAPER_SECTOR_MAP` 指定的表优先。
- 分红送转：连续循环在每个执行日按认证面板的 `ca_*` 列入账；网页账户按同一规则（`credit_of_step`）自己判断。
- **网页账户持有股票时，每个交易日收盘后、当天之内要运行**（没有 cron 行，待所有者决定）：
  `cd /home/shanhefu/QuantAgent && P=AI_quant_venv/bin/python3; $P scripts/u0_eod_snapshot.py capture --allow-network; $P scripts/u0_pit_intervals.py dividends --held --allow-network`
- **收盘快照的作用**：它的 `prev_close` 说明那天有没有除权除息；缺了它，又没有在那天之后取得的复权因子，账户就停在前一天，等待中的委托也不成交。
  错过的快照不能补采，只能在之后的日子重取全市场，写入新的文件夹（两张表连同 manifest，`failed` 为 0 才算数；不写 `pit/`），账户下一分钟自动接着处理：
  `$P scripts/u0_pit_intervals.py factors --allow-network --max-minutes 300 --out-dir runtime/data/u0/pit_<日期>`，`dividends` 同样。
- **`dividends --held`** 只读账户持有、当天除权除息而分红页面还没有读过的股票（多数日子没有），写入 `runtime/data/u0/dividends_held/`，不碰 `pit*/`。退出码 0；有页面没读到为 4；另一次运行还没结束为 73。
  - 没有对得上的记录，前一交易日收盘之后也没有读过它的页面，账户就停在前一天，不猜。读过而仍没有对得上的记录（重整转增、配股；北交所多数分红行没有数值），按价值记为现金，页面标明“按价值记账”，卖出时不扣红利税；
    评估器对这种情形照扣（`_apply_corporate_actions`，`src/quantagent/backtest/ashare_execution_simulator_impl.py`）。送转按全部持股取整，不足一股的部分按收盘价付现金，不扣税，与评估器相同。
  - 每次只管账户接下来的那个交易日：隔了几天才运行，就每过一个除权日再运行一次，直到账户不再停住。
  - 页面一直读不到，多半是网页改版，所有股票会同时读不到：修 `SinaSource.dividends`（`src/quantagent/data/ashare/sources.py`）。修好之前账户停在那天之前，委托等待，收盘集合竞价开始前可以撤回；
    已经过了的那天的委托撤不回，账户恢复后按那天的收盘价处理。
- **持有的股票离开市场**：退市日期取 `pit/delisting_intervals.parquet` 与每日刷新的 `pit/delisting_fresh/`。有退市整理期公告的，在退市日之后的第一个交易日按 0 核销，与前向评估相同；
  没有公告的（换股吸收合并、低于一元等）和当天快照里已经查不到的，保持最后收盘价，页面写明，不妨碍其他委托。
  公司一公告退市整理期，网页账户就不再接受买入，卖出不受限；公告文件读不到时，一律不接受买入，也暂不核销，页面写明；卖出照常。
- **一笔委托出错只结束这一笔**，原因写在委托表；账本、日历或磁盘出错时整个账户停下，页面写明，每分钟再试。
- 两个服务指向同一个账户时，后启动的只读：读账户、委托和撤单都答 409，要到持有写锁的那个服务上操作。
- `/api/paper/orders/drain?limit=` 对网页账户不起作用，它总是处理完整的交易日。

## 4. Web 工作站 / Workstation runbook

页面、数据来源、设计规则与已知限制见 [UI.md](UI.md)。

### 启动

一个命令：安装缺失的前端依赖、重新构建 `dist`，由同一个 FastAPI 进程提供 Web 与 API。长期运行用 tmux 启动器（参数相同；返回 session、日志路径和 attach 命令，已有同名 session 时不重复启动）：

```bash
./scripts/run_quant_ui.sh      --runtime /home/shanhefu/QuantAgent/runtime --host 127.0.0.1 --port 8000
./scripts/run_quant_ui_tmux.sh --runtime /home/shanhefu/QuantAgent/runtime --host 127.0.0.1 --port 8000
```

- 代码未变化时可加 `--skip-build` 复用已构建的 `dist`；修改前端后不要用，否则看到的仍是旧 bundle。
- Web `http://127.0.0.1:8000`，API `/api`，OpenAPI `/docs`。
- 只启动 API、复用已有 build：`python3 -m services.quant_api --runtime /home/shanhefu/QuantAgent/runtime --host 127.0.0.1 --port 8000 --no-reload`（缺依赖时先 `python3 -m pip install -e ".[web]"`）。
- 环境变量（命令行参数优先）：`QUANT_UI_HOST`、`QUANT_UI_PORT`、`QUANT_UI_RELOAD`、`QUANT_UI_LOG_LEVEL`。
- 冒烟检查，不占端口：`python3 scripts/quant_ui_api_smoke.py`。
- 前端开发：在 `apps/quant-ui` 首次 `npm install`，再从根目录运行 `./scripts/run_quant_ui_frontend.sh`（Vite，`http://127.0.0.1:5173`，代理 `/api` 到 8000；后端在别处时设 `VITE_API_BASE=http://127.0.0.1:8000/api`）。检查命令见 §0。

### 网页能启动的任务

只有七个，每个都由一个页面上的按钮发起；其余命令照旧用 `quantagent <命令>` 或 `python3 scripts/<脚本>.py` 运行。

| 页面 | 任务 |
|---|---|
| 策略实验室 | `run-full-real-training-v7` |
| 因子实验室 | `synthesize-factors-v7` |
| 因子融合 | `search-factor-fusion` |
| 数据与产物 → 取数 | `fetch-tickflow-daily`、`build-akshare-market-panel-v7`、`record-tickflow-quotes`、`data-manager-transfer` |

策略实验室：行情面板和标签留空就用认证数据；评估会落进隔离窗时不能启动；改动任何一项都要重新批准；「保存」新增一个版本。进度、日志与结论在「研究运行」，复核意见在「决策议事会」。

「数据源密钥」页可配置 TickFlow、同花顺 Fuyao、OpenAI 会话。密钥只保存在 API 进程内存，不进 URL、argv、日志、Runtime 或浏览器存储；只有声明了对应 provider 的任务可以读取。

### API 用例

Job API 不接受 shell command，只接受 allowlisted command ID。输入只能是 `runtime/` 里的文件，`paper/fresh_blind/`、`archives/` 和以点开头的名字除外。输出只能是该命令自己目录里的新位置（`COMMANDS` 的 `output_homes`）。

```bash
curl "http://127.0.0.1:8000/api/system/runtime-index?kind=backtest&pageSize=20"      # 也可用 runId、horizon、modifiedAfter；query 只匹配文件路径
curl -X POST "http://127.0.0.1:8000/api/jobs/data" -H "Content-Type: application/json" -d '{
  "commandId": "data-manager-transfer",
  "parameters": {"operation": "export", "source": "runtime/data/gold/full_universe_r29/adjusted_market_panel.parquet",
                 "output": "runtime/exports/example/600519.csv", "symbols": "600519.SH",
                 "start_date": "2025-01-01", "end_date": "2025-08-29"}}'
```

任务：`GET /api/jobs`、`/api/jobs/{job_id}/logs`、`/api/jobs/{job_id}/stream`（SSE）。策略：`POST /api/strategies/validate`、`/api/strategies`、`/api/strategies/launch`。
密钥：`GET /api/connections`，`POST`、`DELETE /api/connections/{provider_id}`。清理：`GET`、`POST /api/system/runtime-cleanup`。

### 安全

- API 默认 read-only；没有 live-trading/QMT enable command。模型 checkpoint 只返回 metadata。路径输出统一为项目相对路径。
- 没有登录，也不核对请求里的 Host，所以挡不住 DNS rebinding。只监听 `127.0.0.1`，别的设备经隧道打开。要加 Host 白名单，先确认使用者用什么名字打开网页，否则会把他自己挡在外面。
- 策略闭环只能由 `/api/strategies/launch` 原子校验、保存版本并提交；不暴露可绕过 Human Gate 的直接策略 Job 路由。
- 任务只覆盖或删除自己留下的文件：输出位置已有内容时拒绝启动；重试和「连文件一起删」要求文件与任务结束时记录的指纹一致。没有这份记录的旧任务（以及 API 停机期间结束的任务）只能删记录，文件要到服务器上删。
- 股票清单文件（`symbols_file`）只放 `600519.SH` 这样的代码；有一项不是代码就拒绝启动，也不回显文件内容。
- 任务进程不继承名字里带 KEY、TOKEN、SECRET、PASSWORD 等的环境变量，只收到命令声明的那几个。

### Runtime 索引与清理

**登记过的输入与结果文件是只读的**（2027-01-02 起，去掉了写权限）：认证面板、分钟线、资金流、公司与价量表、各轮运行的输出。新版本写进新文件夹，旧文件不改。起因：一段测试代码经由符号链接把分红表 `u0/pit/corporate_actions.parquet` 清空了约一分钟，
随后由存下的原始答复重建，sha256 与登记的相同；那一分钟里没有程序读过它。测试与试算一律用复制品，不在可写的文件夹里放指向真实文件的链接。每天由任务改写的文件（交易日历、ST 公告与登记、盲测面板）不在其内。

- 只索引项目 `runtime/` 和已知的 factor/source metadata；使用缓存，首次较慢。Parquet/CSV/JSON/log 只读取一页预览。
- 「数据与产物」的「清理」视图由后端重新计算候选，不接受任意路径；执行前必须选择候选并输入 `DELETE`。候选只来自逐条写明的规则，不按新旧或名字猜测；列出之后文件有变化，就要重新读取再选。
- 约 39.79 GB 被取代的大型训练数据集没有删除，页面也不再列为候选，等负责人决定（ROADMAP P2-7）。删除 runtime 目录之前，先查每日任务读哪些路径。

- 产物由 `services/quant_api/adapters/` 读取（回测目录须带 `metrics.json` 或 `summary.json`；模型须留有训练记录），任务白名单在 `services/quant_api/services/jobs.py`。
