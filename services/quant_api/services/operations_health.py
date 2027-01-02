"""Operations health: is the daily paper pipeline working, and what expires next.

Everything is derived from artifacts on disk at request time. Whatever cannot be
read is ``unknown``; no branch turns missing evidence into ``healthy``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pyarrow.parquet as pq

from quantagent.data.ashare.calendar_notices import MAX_SESSIONS_BEHIND, published_through
from services.quant_api.adapters.pipeline_runs import (
    STAGES,
    Healthcheck,
    PipelineRun,
    PipelineRunReader,
    read_healthcheck,
)
from services.quant_api.adapters.trading_calendar import TRADING_CALENDAR, read_sessions
from services.quant_api.adapters.utils import in_words
from services.quant_api.config import CERTIFIED_DATASET, ApiSettings, project_relative
from services.quant_api.services.jobs import shell_prefix
from services.quant_api.services.schedule import prices_on

CHINA = ZoneInfo("Asia/Shanghai")
#: docs/OPERATIONS.md section 1: the healthcheck that judges the daily run is at 18:30 JST.
RUN_JUDGED = time(17, 30)
RUNBOOK = "docs/OPERATIONS.md"

_PIPELINE = Path("paper/fresh_blind")
_SNAPSHOTS = "data/u0/eod_snapshots/published/*/manifest.json"
_SNAPSHOT_MISSING = re.compile(r"EOD_SNAPSHOT_MISSING (\S+):")
#: Sessions left at which a dated deadline is shown as urgent / upcoming.
_URGENT_SESSIONS = 10
_SOON_SESSIONS = 40
#: A hand-refreshed reference table older than about a month is shown as stale.
_REFERENCE_MAX_SESSIONS = 20


@dataclass(frozen=True)
class DatasetSpec:
    id: str
    label: str
    feeds: str
    #: Candidate artifacts, each with the parquet column or dotted JSON key that
    #: holds its date. The one covering the latest date wins.
    sources: tuple[tuple[str, str], ...]
    #: daily = the scheduled run needs it; reference = refreshed by hand, so only
    #: its age is judged; snapshot = certified as of a fixed date, never moves.
    cadence: str
    #: Who refreshes it, in China time (docs/OPERATIONS.md section 1).
    updated_by: str
    #: The rows name symbols of three exchanges; the one that ends first counts.
    per_exchange: bool = False
    #: What a person has to run, as arguments of the project's Python. None where there is nothing to do by hand.
    command: str | None = None
    #: The checks of the healthcheck that judge these rows.
    checks: tuple[str, ...] = ()
    #: The first day the daily scoring reads of a table that goes back further: it scores the blinded window anew from its
    #: first session, with the history before it (scripts/score_segments.py).
    scored_from: str | None = None


DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec("market_panel", "日行情面板", "打分、下单、成交",
                (("data/v7/silver/market_panel/market_panel.parquet", "trade_date"),), "daily",
                "每个工作日北京时间 05:00 自动开始，12:00 左右写完（scripts/catchup_supervisor.sh）",
                checks=("panel_freshness", "panel_integrity"), scored_from="2025-03-14"),
    DatasetSpec("forward_scores", "前向打分", "下单",
                (("paper/fresh_blind/daily/composite_forward.parquet", "trade_date"),), "daily",
                "每个工作日北京时间 15:30 自动运行 scripts/fresh_blind_daily.py", checks=("fidelity_certificate",)),
    DatasetSpec("st_evidence", "ST 证据", "可买性、涨跌停幅度",
                (("data/u0/pit/st_pit_evidence.parquet", "end_date"),), "daily",
                "每个工作日北京时间 05:00 自动运行 scripts/u0_st_register_refresh.sh", per_exchange=True, checks=("st_register",)),
    DatasetSpec("halt_evidence", "停牌证据", "成交模拟",
                (("data/u0/pit/suspension_exchange/suspension_manifest.json", "last_read"),
                 ("data/u0/pit/suspension_fresh/suspension_manifest.json", "snapshot_date_range.1")), "daily",
                "每个工作日北京时间 05:00 自动读交易所登记（scripts/u0_pit_intervals.py halts），"
                "15:30 再读东方财富停牌表（scripts/fresh_blind_daily.py）", checks=("exchange_evidence",)),
    DatasetSpec("eod_snapshot", "全市场收盘快照", "纸面账户有持仓时和基本面组合的纸面名单每天都要用；连续 20 个交易日对账通过后，也作行情中断时的备用来源",
                ((_SNAPSHOTS, "session"),), "daily",
                "没有定时任务，收盘后、北京时间 24:00 之前手工运行。漏掉的一天补不回来",
                command="scripts/u0_eod_snapshot.py capture --allow-network", checks=("eod_snapshot",)),
    DatasetSpec("corporate_actions", "分红送转", "研究集的复权与分红",
                (("data/u0/pit/corporate_actions_manifest.json", "generated"),
                 ("data/u0/pit_*/corporate_actions_manifest.json", "generated")), "reference",
                "没有定时任务，每月手工取一次（scripts/u0_pit_intervals.py），哪天做和命令在“数据来源”里。纸面账户另外读持有股票的分红页面"),
    DatasetSpec("security_master", "证券主表", "应有股票清单、上市与退市",
                (("data/u0/security_master_manifest.json", "generated"),), "reference",
                "没有定时任务，由助手重建（scripts/u0_security_master.py），不用你处理。它旧了，之后上市的股票进不了下一版研究集；"
                "搜索里的名称和新股取自最新的收盘快照，盲测和纸面账户的股票名单早已固定，都不受影响"),
    DatasetSpec("share_capital", "股本变动", "市值与换手率",
                (("data/u0/pit/share_capital/manifest.json", "end_date"),), "snapshot",
                "止于隔离窗之前，不日更。重建：scripts/u0_share_capital.py"),
    DatasetSpec("industry", "申万行业", "行业中性与行业上限",
                (("data/u0/pit/industry_sw/manifest.json", "end_date"),), "snapshot",
                "止于隔离窗之前，不日更。重建：scripts/u0_industry_sw.py"),
    DatasetSpec("research_gold", "认证研究集 r29", "训练与回测（含执行面板）",
                ((f"{CERTIFIED_DATASET.as_posix()}/dataset.parquet", "trade_date"),), "snapshot",
                "不更新。重建会写到新目录：scripts/build_u0_full_universe_gold.py"),
)

#: (pattern, code, what it means, what a reader has to do, the steps in full, workstation path or None).
_CAUSES: tuple[tuple[str, str, str, str, str, str | None], ...] = (
    (r"missing_execution_bar", "missing_execution_bar",
     "有目标股票在执行日既没有行情也没有停牌证据。严格成交模拟不猜价格，所以整批下单和成交都没有产生。",
     "需要处理：补齐这些股票的行情或停牌证据。",
     "补齐这些股票的 K 线，或取得交易所停牌证据，然后重跑当日流水线。", "/runtime?view=data"),
    (r"historical ST PIT evidence is required", "st_evidence_missing",
     "缺少带日期的 ST 名单。为避免写入错误数据，行情没有更新。",
     "需要处理：先刷新 ST 名单，再补行情。",
     "先运行 ST 证据刷新，再补行情。", "/runtime?view=data"),
    (r"historical ST evidence does not (?:fully )?cover|names have no dated ST evidence", "st_evidence_behind",
     "ST 名单还没有覆盖要补的交易日或股票。为避免写入错误数据，行情没有更新。",
     "不用做什么。下一次自动更新会再试。",
     "等下一次自动运行（scripts/catchup_supervisor.sh，北京时间 05:00 开始，12:00 左右写完）：它先刷新 ST 证据，再补行情、打分和下单。深交所网站读不到时，"
     "它在当天最后一次尝试改用限时后备（configs/st_sz_backup.json）。不要手工反复重试，网站会因此继续拒绝本机。",
     "/runtime?view=data"),
    (r"owns the staging dir", "data_backlog",
     "早上的补数任务到下午还没有结束，当天的行情没有补齐。",
     "先等它结束，它会自动重新打分和下单。",
     "等它结束：它最后会自动重新打分和下单。如果它已经不在运行，重新运行 scripts/catchup_supervisor.sh。", None),
    (r"TIMEOUT|top-up exceeded", "data_backlog",
     "行情补数超过每日时间窗，数据没有补到最新。",
     "需要处理：单独运行一次补数任务。",
     "单独运行补数任务，直到行情追上最新交易日。", "/runtime?view=data"),
    (r"scoring exceeded|NO_SLEEVE_SCORES|NO_FRESH_SCORES", "no_scores",
     "没有可用的新分数，所以没有下单。",
     "需要处理：确认显卡空闲，再重新打分。",
     "确认 GPU 没有被别的任务占用，再运行 scripts/fresh_blind_daily.py --rescore，它会重新打分和下单。", None),
    (r"scoring input (?:missing|refused|changed|not decided)", "scoring_input",
     "打分缺一项输入，或者有输入与登记的不同，所以不打分，也不下单。",
     "需要处理：先看清缺了哪一项。",
     "看下面的错误原文：缺沪深300收盘价时，下一次运行会自动再取；冻结的模型、公式文件（登记在 configs/fresh_scoring_inputs.json）"
     "变了就恢复原文件，不要改登记；写着 not decided 时，要由你决定是否用补全的输入重新打分。", None),
    (r"FIDELITY_CERT_FAILED|no new fidelity certificate", "scoring_certificate",
     "打分程序没有通过一致性检验，所以不打分，也不下单。",
     "需要处理：看证书和当日日志，不要绕过它。",
     "先看 runtime/reports/h028/forward_fidelity_certificate.json 和当日日志。代码改变后会自动重新检验；"
     "重新通过后才能恢复，不要绕过它。", None),
    (r"has no attribute|Column not found|ImportError|ModuleNotFoundError|NameError|TypeError", "code_error",
     "流水线代码出错，不是数据问题。",
     "需要处理：修复代码后重跑。",
     "查看当日日志，修复代码后重跑。", None),
)

#: Healthcheck findings in reader's words; an unknown code is shown verbatim.
_FINDINGS: tuple[tuple[str, str], ...] = (
    (r"INTERIOR_HOLES_UNEXPLAINED (\d+) \((\d+) symbols\)", "{1} 只股票共有 {0} 个无法解释的缺失交易日"),
    (r"SYMBOLS_STOPPED_WITHOUT_EVIDENCE (\d+)", "{0} 只股票停止更新，且没有停牌或退市证据"),
    (r"VENDOR_EMPTY_NO_EVIDENCE (\d+)", "{0} 只股票供应商返回空，且没有停牌证据"),
    (r"EXPECTED_SYMBOLS_NEVER_IN_WINDOW (\d+)", "{0} 只应有股票在窗口内从未出现"),
    (r"DATE_COVERAGE_BELOW_([\d.]+) on (\d+) sessions \(min ([\d.]+)\)", "{1} 个交易日覆盖率低于 {0}（最低 {2}）"),
    (r"ST_PROVENANCE_UNVERIFIED (\d+) rows", "{0} 行 ST 状态没有带日期的出处"),
    (r"PANEL_STALE max=(\S+) (\d+) sessions", "面板只到 {0}，落后 {1} 个交易日"),
    (r"^(\d{6}\.\w+) (\w+) (\d+) sessions (\S+)\.\.(\S+)", "{0} 被模拟器拒绝 {2} 个交易日，{3} 至 {4}（{1}）"),
    (r"LEDGER_CHAIN_BROKEN at record (\d+)", "账本哈希链在第 {0} 条记录处断开"),
    (r"STALE_DAILY_RECORD last=(\S+) age=(\d+)d", "最后一次运行是 {0}，已过 {1} 天"),
    (r"CALENDAR_EXPIRES (\S+) \((-?\d+) days\)", "交易日历到 {0} 为止，还剩 {1} 天"),
    (r"CALENDAR_PROVISIONAL from ([\d-]+)", "{0} 起的交易日还没有交易所公告支持"),
    (r"CALENDAR_CONFLICT", "交易日历的两个来源互相矛盾"),
    (r"CALENDAR_VENDOR_ERROR", "交易日历的行情商来源读取失败"),
    (r"CALENDAR_UNREADABLE", "交易日历读不出来"),
    (r"(?:PANEL_FRESHNESS_UNKNOWN|PANEL_INTEGRITY_UNMEASURED) (\w+)", "这项检查没有做成（{0}）"),
    (r"EVIDENCE_READ_FAILED halts (\w+) refused: the read lacks (\d+) known halts", "{0}停复牌登记的新结果少了 {1} 条已知停牌，没有采用"),
    (r"EVIDENCE_READ_FAILED halts (\w+) ([\d-]+): \w*[Tt]ime(?:d)?[Oo]ut\w*", "{0}停复牌登记 {1} 那一段读取超时"),
    (r"EVIDENCE_READ_FAILED halts (\w+) ([\d-]+): (\w+)", "{0}停复牌登记 {1} 读取失败（{2}）"),
    (r"EVIDENCE_READ_FAILED delistings (\w+)", "{0}退市登记这次没有读到，仍用上一次的；另一家已更新"),
    (r"EVIDENCE_REFUSED delistings", "退市登记的新结果没有采用"),
    (r"EVIDENCE_NEVER_READ (\w+)", "{0}从未完整读取"),
    (r"EVIDENCE_STALE (\w+) as of (\S+)", "{0}只更新到 {1}"),
    (r"FIDELITY_CERT_MISSING_OR_FAILING", "打分一致性证书缺失或没有通过"),
    (r"CALENDAR_MANIFEST_MISSING", "交易日历没有更新记录，不知道上次什么时候刷新"),
    (r"NO_DAILY_RECORDS", "账本里没有任何一次运行"),
    (r"LAST_RUN_HAD_FAILURES \((\S+):", "{0} 的运行有失败的步骤"),
    (r"NO_SESSIONS_IN_WINDOW", "盲测窗口里没有交易日"),
    (r"EMPTY_EXPECTED_UNIVERSE_ON_SOME_SESSIONS", "按证券主表，有的交易日没有任何应有股票"),
    (r"EXPECTED_UNIVERSE_UNAVAILABLE", "证券主表读不到，不知道应该有哪些股票"),
    (r"ST_PROVENANCE_COLUMN_MISSING", "面板没有记录 ST 状态的出处"),
    (r"AUTO_REMEDIATION_TIMEOUT \S+ after (\d+)s", "自动补数超过 {0} 秒没有完成"),
    (r"HEALTHCHECK_CRASHED (\w+)", "健康检查自己出错了（{0}），其余检查没有做"),
    (r"EOD_SNAPSHOT_MISSING (\S+): no run left a record", "{0} 的全市场收盘快照没有抓到，也没有抓取过的记录"),
    (r"EOD_SNAPSHOT_MISSING (\S+): (.+)", "{0} 的全市场收盘快照抓到了但没有采用，理由：{1}"),
    (r"EOD_SNAPSHOT_UNKNOWN (\w+)", "不知道最近几天的全市场收盘快照是否抓到（{0}）"),
    (r"SZSE_REGISTER_NOT_READ since (\S+)", "{0} 之后还没有读到深交所的 ST 登记"),
    (r"SZSE_REGISTER_ALONE (\S+) table (\S+)", "{0} 读到了深交所的 ST 登记，但巨潮没有回答，生效的 ST 状态还停在 {1}"),
    (r"ST_BACKUP_IN_USE (\d+) of (\d+) sessions", "深市 ST 状态暂时来自限时后备，已用 {0} 个交易日，上限 {1} 个"),
    (r"ST_TWO_LISTS_IN_USE (\d+) sessions", "ST 状态暂时取自当天的两份全市场名单，已用 {0} 个交易日；登记恢复后逐行核对"),
    (r"ST_BACKUP_NOT_IN_FORCE (\d+)", "后备发布过的 {0} 行已经撤下，还没有与深交所登记核对"),
    (r"ST_BACKUP_NOT_COMPARED (\d+) rows up to (\S+),", "截至 {1} 的 {0} 行后备数据还没有核对，深交所登记已经读到这些交易日"),
    (r"ST_BACKUP_JOURNAL holds (\d+) of the (\d+)", "后备的台账只有 {0} 行，生效的有 {1} 行"),
    (r"ST_BACKUP_REFUSED (.+)", "后备没有采用。理由：{0}"),
    (r"ST_BACKUP_READ_INCOMPLETE (.+)", "新读到的深交所登记不完整，后备数据还不能核对：{0}"),
    (r"ST_BACKUP_WRONG_ROW (\S+) (\S+) still in the panel", "{0} 在 {1} 的 ST 状态与深交所登记不同，面板里还没有更正"),
    (r"ST_BACKUP_ENDED", "后备与登记不符，已经永久停用，但开关还开着"),
    (r"ST_REGISTER_UNKNOWN (\w+)", "不知道深市 ST 登记和后备的状态（{0}）"),
)

_REGISTERS = {"halts_SSE": "沪市停复牌登记", "halts_SZSE": "深市停复牌登记", "delistings": "退市登记",
              "SSE": "沪市", "SZSE": "深市"}
_REFUSED = "需要处理：补齐被拒绝股票的行情或停牌证据，再重跑当天。"
_AGAIN = "先不用做什么：下一次自动运行会再试。"
_BACKUP = "当天之内还能手工抓，过了当天就补不回来。纸面账户有持仓时，没有它就停在前一天；基本面组合的纸面名单也要用它。"
#: Each check of the healthcheck: its name, and what the reader has to do when it failed or only warns.
_CHECKS: dict[str, tuple[str, str, str]] = {
    "ledger_chain": ("账本哈希链", "需要处理：先查清账本从哪一条起对不上。查清之前，每日运行会停下，不写新结果。", _AGAIN),
    "daily_run_recent": ("当日是否运行", "需要处理：查看定时任务有没有启动，再手工运行一次。", _AGAIN),
    "daily_run": ("当日各步骤", "需要处理：在当日日志里找到失败的步骤，修好后重跑。", _AGAIN),
    "orders": ("下单", _REFUSED, _AGAIN),
    "panel_freshness": ("行情新鲜度", "先不用做什么：下一次行情补数会再试。到时仍没有跟上，再看补数日志。", _AGAIN),
    "panel_integrity": ("行情完整性", "不用动手修，选股和模拟成交照常。", _AGAIN),
    "fidelity_certificate": ("打分一致性证书", "需要处理：看证书和当日日志，不要绕过它。", _AGAIN),
    "trading_calendar": ("交易日历", "需要处理：更新交易日历，并核对两个来源。", "先不用做什么：每天早上会自动刷新。剩余不到 10 天时必须处理。"),
    "exchange_evidence": ("交易所停复牌与退市登记", "需要处理：登记超过 10 天没有读全，先看登记的读取日志。", "不用你处理：每个工作日早上自动重读。"),
    "eod_snapshot": ("全市场收盘快照", _BACKUP, _BACKUP),
    "st_register": ("深市 ST 登记", "需要处理：按原因逐条处理，步骤在运维手册第 1 节。", "先不用做什么：登记读得到以后会自动核对。"),
    "auto_remediation": ("自动补数", "需要处理：单独运行一次补数任务。", _AGAIN),
    "healthcheck": ("健康检查自身", "需要处理：先修好健康检查，否则不知道其余检查的结果。", _AGAIN),
}
#: Deadlines only the healthcheck knows: label, what happens afterwards, what to do.
_DEADLINES: dict[str, tuple[str, str, str]] = {
    "st_backup_ends": ("深市 ST 限时后备的最后一个交易日",
                       "之后仍读不到深交所登记，三市都没有新行情，也没有盲测下单。",
                       "在这之前恢复读取深交所登记；恢复不了，就要由你决定怎样继续。"),
}
#: Findings about one run, which the run's own record already states.
#: The record of the ST list's refreshes (scripts/u0_st_register_refresh.sh). Its end is enough: a refresh is some 3 KB.
_ST_REFRESH = Path("data/u0/pit/_st_announcements/refresh.log")
_TAIL = 256 * 1024
_STARTED, _ENDED = "=== ST register refresh start ", "=== ST register refresh end "
#: The closing line of a refresh that failed; rc 77 says that the site refused.
_STOPPED = re.compile(r"^=== ST register refresh stopped .*\brc=(\d+) ===")
_REFUSED_RC = "77"
#: A site did not answer, or the time limit ended the refresh: neither a refusal nor an answer.
_NO_ANSWER_RC = ("75", "143")
#: Lines that only a refresh writes which the site has answered.
_ANSWERS = ("crawl complete:", '{"plate":')
#: A refresh that the company-notice site refused; a timeout or a server's own failure is not a refusal.
_REFUSAL = re.compile(r"cninfo .*HTTPError: (?:403|429|555)\b")
#: The causes that a refusal of the site explains.
_ST_CAUSES = {"st_evidence_missing", "st_evidence_behind"}
#: {0} the day of the first refused refresh in China, {1} on how many days since then refreshes were refused.
_REFUSED_SINCE = ("公司公告网站（巨潮资讯网）自 {0} 起拒绝我们的程序，ST 名单的刷新已有 {1} 天被拒，其间一次也没有成功。网站重新回答之前，行情和打分停在最后一天。")
_REFUSED_AT_LEAST = ("公司公告网站（巨潮资讯网）至少自 {0} 起拒绝我们的程序，ST 名单的刷新至少有 {1} 天被拒，其间一次也没有成功。网站重新回答之前，行情和打分停在最后一天。")
_REFUSED_TODO = "不用做什么：网站恢复后，下一次自动更新会自己补齐。不要手工多试，试得越多网站越不放行。"
_REFUSED_ACTION = ("等下一次自动运行（scripts/catchup_supervisor.sh，北京时间 05:00 开始），网站回答后它先刷新 ST 名单，再补行情和打分。"
                   "不要手工运行刷新，也不要反复重试。")
_RUN_CHECKS = {"daily_run_recent", "daily_run", "orders"}


class OperationsHealthService:
    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings
        self.runs = PipelineRunReader(settings.runtime_root / _PIPELINE / "daily")
        self.health_record = settings.runtime_root / _PIPELINE / "health.json"

    def view(self, now: datetime | None = None) -> dict[str, Any]:
        moment = (now or datetime.now(timezone.utc)).astimezone(CHINA)
        sessions, calendar_error = read_sessions(self.settings.runtime_root)
        check = self._healthcheck_since(read_healthcheck(self.health_record, moment))
        datasets = [self._dataset(spec, moment, sessions) for spec in DATASETS]
        return {
            "generatedAt": moment.isoformat(),
            "pipeline": self._pipeline(moment, sessions, check),
            "datasets": datasets,
            "prices": _prices({row["id"]: row["coveredThrough"] for row in datasets}),
            "deadlines": [self._calendar_deadline(moment, sessions, calendar_error),
                          *self._other_deadlines(moment, sessions, check)],
        }

    # -- pipeline ---------------------------------------------------------

    def _healthcheck_since(self, check: Healthcheck) -> Healthcheck:
        """The closing snapshot is taken by hand, often after the healthcheck that missed it: its own files then count."""
        captured = {path.parent.name for path in self.settings.runtime_root.glob(_SNAPSHOTS)}
        rows = []
        for row in check.checks:
            left = [text for text in row["detail"] if not (day := _SNAPSHOT_MISSING.match(text)) or day[1] not in captured]
            rows.append(row if len(left) == len(row["detail"]) else {**row, "detail": left, "state": row["state"] if left else "ok"})
        return replace(check, checks=tuple(rows))

    def _pipeline(self, moment: datetime, sessions: list[date], check: Healthcheck) -> dict[str, Any]:
        records_dir = self._relative(self.runs.records_dir)
        try:
            runs = self.runs.runs(moment)
        except OSError as exc:
            runs, reason = [], f"运行记录目录不可读：{type(exc).__name__}"
        else:
            reason = "没有任何运行记录"
        expected = _expected_run(moment, sessions)
        base = {
            "expectedRunDate": expected.isoformat(), "runbook": RUNBOOK, "sourcePath": records_dir,
            "latestRun": None, "outage": None, "cause": None,
            "healthcheck": self._healthcheck(check, None, _findings(check, None, sessions)),
        }
        if not runs:
            return {**base, "status": "unknown", "reason": reason,
                    "todo": "需要处理：确认定时任务是否启动，并检查运行记录目录。"}

        latest = runs[-1]
        findings = _findings(check, latest, sessions)
        cause = _cause(runs, sessions)
        if cause and cause["code"] in _ST_CAUSES and (refused := _refused(self.settings.runtime_root / _ST_REFRESH)):
            since, times, whole = refused
            cause = {**cause, "code": "st_site_refused", "todo": _REFUSED_TODO, "action": _REFUSED_ACTION,
                     "summary": (_REFUSED_SINCE if whole else _REFUSED_AT_LEAST).format(since.isoformat(), times)}
        status, reason, todo = _judge(latest, expected, check, findings)
        return {
            **base,
            "status": status,
            "reason": reason,
            "todo": cause["todo"] if cause else todo,
            "sourcePath": self._relative(latest.path),
            "latestRun": {
                "runDate": latest.run_date.isoformat(),
                "recordedAt": latest.recorded_at.isoformat(),
                "completed": latest.completed,
                "stages": [{"id": stage, "label": label, "state": latest.states[stage], "raw": latest.raw[stage]}
                           for stage, label in STAGES],
            },
            "outage": _outage(runs, sessions),
            "cause": cause,
            "healthcheck": self._healthcheck(check, latest, findings),
        }

    def _healthcheck(self, check: Healthcheck, latest: PipelineRun | None, findings: list[dict[str, Any]]) -> dict[str, Any]:
        listed, older = {row["id"] for row in findings}, _about_an_older_run(check, latest)
        unlisted = [row for row in check.checks if row["state"] != "ok" and row["id"] not in listed]
        repeats = [row for row in unlisted if row["id"] not in older]
        return {
            "status": check.status,
            "reason": check.reason,
            "generatedAt": check.generated_at.isoformat() if check.generated_at else None,
            "lastWithoutFailures": check.last_without_failures,
            # Every check is accounted for: the findings, the passed ones and those about a run that is no longer the latest.
            # One that repeats what the run's stages already say is named, but it is no check of its own.
            "checks": len(check.checks) - len(repeats),
            "findings": findings,
            "passed": [_check_words(row)[0] for row in check.checks if row["state"] == "ok"],
            "statedAbove": [_check_words(row)[0] for row in repeats],
            "runAgainSince": [_check_words(row)[0] for row in unlisted if row["id"] in older],
            "sourcePath": self._relative(self.health_record),
        }

    # -- datasets ---------------------------------------------------------

    def _dataset(self, spec: DatasetSpec, moment: datetime, sessions: list[date]) -> dict[str, Any]:
        covered: date | None = None
        source = self.settings.runtime_root / spec.sources[0][0]
        error, gap = "产物不存在", None
        for relative, date_field in spec.sources:
            for path in sorted(self.settings.runtime_root.glob(relative), reverse=True):
                try:
                    ends = sorted(_ends_by_exchange(path, date_field) if spec.per_exchange else _ends(path, date_field))
                    found, newest = ends[0], ends[-1]  # a set is only as current as its oldest exchange
                except _NotCovered as exc:
                    error = gap = str(exc)
                    continue
                except (OSError, ValueError, KeyError, IndexError, TypeError, pl.exceptions.PolarsError) as exc:
                    error = f"无法读取日期：{type(exc).__name__}"
                    continue
                if newest > moment.date():
                    error = f"日期在将来（{newest.isoformat()}）"
                    continue
                if covered is None or found > covered:
                    covered, source = found, path
                break  # the newest one that can be used
        behind = None if covered is None else _sessions_behind(covered, moment, sessions)
        row = {
            "id": spec.id, "label": spec.label, "feeds": spec.feeds, "cadence": spec.cadence,
            "updatedBy": spec.updated_by,
            "command": f"{shell_prefix(self.settings.project_root)} {spec.command}" if spec.command else None,
            "checks": list(spec.checks),
            "scoredFrom": spec.scored_from,
            "coveredThrough": covered.isoformat() if covered else None,
            "sessionsBehind": behind,
            "sourcePath": self._relative(source),
        }
        if covered is None:
            return {**row, "status": "unknown", "detail": error}
        row.update(self._age(spec, behind))
        if gap:  # an older or weaker source answers for what the first one lacks
            row["detail"] = "；".join(filter(None, (row["detail"], f"{gap}，现在用的是备用来源")))
        return row

    @staticmethod
    def _age(spec: DatasetSpec, behind: int | None) -> dict[str, Any]:
        if spec.cadence == "snapshot":
            return {"status": "snapshot", "detail": "不每日更新"}
        if behind is None:
            return {"status": "unknown", "detail": "交易日历不覆盖今天，无法判断应到日期"}
        if spec.cadence == "reference":
            if behind > _REFERENCE_MAX_SESSIONS:
                return {"status": "stale", "detail": f"已有 {behind} 个交易日没有刷新"}
            return {"status": "current", "detail": f"{behind} 个交易日前刷新" if behind else None}
        if behind > MAX_SESSIONS_BEHIND:
            return {"status": "late", "detail": f"落后 {behind} 个交易日"}
        return {"status": "current", "detail": f"还差最近 {behind} 个交易日，属于正常节奏" if behind else None}

    # -- calendar and deadlines -------------------------------------------

    def _calendar_deadline(self, moment: datetime, sessions: list[date], error: str | None) -> dict[str, Any]:
        today = moment.date()
        row = {
            "id": "trading_calendar",
            "label": "交易日历最后一天",
            "consequence": "之后行情补数拒绝运行，每日流水线停止。",
            "action": "运行 scripts/u0_pit_intervals.py calendar --allow-network，用休市公告延长日历。",
            "sourcePath": self._relative(self.settings.runtime_root / TRADING_CALENDAR),
        }
        if not sessions:
            return {**row, "status": "unknown", "date": None, "daysLeft": None, "sessionsLeft": None,
                    "consequence": error or "交易日历为空"}
        last = sessions[-1]
        left = sum(day > today for day in sessions)
        return {**row, "status": _deadline_status(last, today, left), "date": last.isoformat(),
                "daysLeft": (last - today).days, "sessionsLeft": left}

    def _other_deadlines(self, moment: datetime, sessions: list[date], check: Healthcheck) -> list[dict[str, Any]]:
        """Deadlines the healthcheck knows and this view does not measure itself."""
        today, rows = moment.date(), []
        for item in check.deadlines:
            if item["id"] == "trading_calendar_expiry":
                continue
            due = item["date"]
            left = sum(today < day <= due for day in sessions)
            label, consequence, action = _DEADLINES.get(
                item["id"], (item["id"], "由健康检查登记。", item["action"]))
            rows.append({
                "id": item["id"], "label": label, "consequence": consequence, "action": action,
                "sourcePath": self._relative(self.health_record), "status": _deadline_status(due, today, left),
                "date": due.isoformat(), "daysLeft": (due - today).days, "sessionsLeft": left,
            })
        return rows

    def _relative(self, path: Path) -> str:
        return project_relative(self.settings, path)


def _prices(covered: dict[str, str | None]) -> dict[str, str | None]:
    """The newest session whose closing prices the pages show. The daily prices, which the factors and the blinded test read,
    get a session at noon of the next weekday (``panelDueOn``); a closing snapshot has it the same evening."""
    panel, snapshot = covered["market_panel"], covered["eod_snapshot"]
    through = max(filter(None, (panel, snapshot)), default=None)
    return {"through": through, "panel": panel, "snapshot": snapshot, "panelDueOn": prices_on(through) if through and through != panel else None}


def _judge(latest: PipelineRun, expected: date, check: Healthcheck,
           findings: list[dict[str, Any]]) -> tuple[str, str, str | None]:
    """Status, headline and what to do. Healthy needs two proofs: a complete latest run and a current, clean healthcheck."""
    status, reason, todo = _judge_run(latest, expected)
    if status == "failed":
        return status, reason, todo
    failed = [row for row in findings if row["state"] == "failed"] if check.status != "unknown" else []
    warned = [row for row in findings if row["state"] != "failed"]
    if failed:
        number, names = len(failed), _labels(failed)
        if status == "unknown":
            said = f"{reason}，而且 {number} 项检查失败：{names}"
        elif warned:
            said = f"运行跑完了，但 {number} 项检查失败：{names}；{len(warned)} 项提醒：{_labels(warned)}"
        else:
            said = f"运行跑完了，但 {number} 项检查失败：{names}"
        return "failed", said, failed[0]["todo"]
    if status == "unknown":
        return status, reason, todo
    if check.status == "unknown":
        return "unknown", check.reason or "健康检查状态未知", "需要处理：确认 17:30 的健康检查有没有启动。没有它的记录，跑完也不算正常。"
    if status == "healthy" and warned:
        return "degraded", f"运行跑完了，有 {len(warned)} 项提醒：{_labels(warned)}", warned[0]["todo"]
    return status, reason, todo


def _labels(findings: list[dict[str, Any]]) -> str:
    return "、".join(row["label"] for row in findings)


def _check_words(row: dict[str, Any]) -> tuple[str, str, str]:
    """A check's name, and what the reader has to do when it failed or only warns."""
    if row["id"].startswith("candidate_"):
        return f"候选 {row['id'].removeprefix('candidate_')} 下单与成交", _REFUSED, _AGAIN
    return _CHECKS.get(row["id"], (row["title"], "需要处理：在当日日志里找到原因。", _AGAIN))


def _about_an_older_run(check: Healthcheck, latest: PipelineRun | None) -> set[str]:
    """The checks that judged a run which has been followed by another one since."""
    if latest is None or check.generated_at is None or check.generated_at >= latest.recorded_at:
        return set()
    return {row["id"] for row in check.checks if row["id"] in _RUN_CHECKS or row["id"].startswith("candidate_")}


def _findings(check: Healthcheck, latest: PipelineRun | None, sessions: list[date]) -> list[dict[str, Any]]:
    """What the healthcheck adds to the latest run's own record."""
    older = _about_an_older_run(check, latest)
    rows = []
    for row in check.checks:
        check_id, state = row["id"], row["state"]
        if state == "ok" or check_id in older:
            continue
        if check_id in _RUN_CHECKS and latest is not None and not latest.completed:
            continue  # the stages and the outage already say it
        details = [in_words(text, _FINDINGS, _REGISTERS) for text in row["detail"]]
        if check_id == "daily_run" and latest is not None:
            if latest.other_failures:
                details = [{"text": text, "raw": " ".join(row["detail"])} for text in latest.other_failures]
            elif any(state != "ok" for state in latest.states.values()):
                continue  # the step that failed has a stage, and mostly a check of its own
        label, when_failed, when_warned = _check_words(row)
        rows.append({
            "id": check_id, "label": label, "state": state, "details": details,
            "todo": when_failed if state == "failed" else when_warned,
            "since": row["since"].isoformat(),
            "sessions": _sessions_between(row["since"], check.generated_at, sessions),
        })
    return rows


def _judge_run(latest: PipelineRun, expected: date) -> tuple[str, str, str | None]:
    """failed > unknown > degraded > healthy, so nothing unmeasured reads as healthy."""
    if latest.run_date < expected:
        return ("unknown", f"{expected.isoformat()} 没有运行记录，最后一次记录是 {latest.run_date.isoformat()}",
                "需要处理：确认 15:30 的定时任务有没有启动。")
    read_the_log = "需要处理：在当日日志里找到原因。"
    if latest.unreadable:
        return "unknown", f"最新运行记录不可读（{latest.unreadable}）", read_the_log
    labels, states, day = dict(STAGES), latest.states, latest.run_date.isoformat()
    # Partly staged data that still produced orders and fills is a degradation;
    # anything short of ok in the producing stages is a failed run.
    producing = ("scoring", "orders", "fills")
    broken = [stage for stage, state in states.items()
              if state in {"failed", "blocked"} or (stage in producing and state == "partial")]
    if broken:
        return "failed", f"{day} 的运行有 {len(broken)} 步没有完成：{'、'.join(labels[stage] for stage in broken)}", read_the_log
    unknown = [stage for stage, state in states.items() if state == "unknown"]
    if unknown:
        return "unknown", f"{day} 的运行有 {len(unknown)} 步读不出状态：{'、'.join(labels[stage] for stage in unknown)}", read_the_log
    degraded = [stage for stage, state in states.items() if state != "ok"]
    if degraded:
        return "degraded", f"运行跑完了，但 {len(degraded)} 步有缺口：{'、'.join(labels[stage] for stage in degraded)}", _AGAIN
    return "healthy", "所有阶段都已完成", None


def _outage(runs: list[PipelineRun], sessions: list[date]) -> dict[str, Any] | None:
    """The unbroken tail of runs that did not produce both orders and fills."""
    tail: list[PipelineRun] = []
    for run in reversed(runs):
        if run.completed:
            break
        tail.append(run)
    if not tail:
        return None
    return {
        "since": tail[-1].run_date.isoformat(),
        "sessions": _sessions_between(tail[-1].run_date, tail[0].run_date, sessions),
        "unreadableRuns": sum(run.unreadable is not None for run in tail),
        "lastCompletedRun": runs[-len(tail) - 1].run_date.isoformat() if len(tail) < len(runs) else None,
    }


def _refused(path: Path) -> tuple[date, int, bool] | None:
    """The unbroken row of refused refreshes up to now: its first day, how many days it covers, and whether its beginning
    was read. None when the newest refresh that tells anything was not refused, or the record cannot be read."""
    try:
        with path.open("rb") as handle:
            cut = max(handle.seek(0, 2) - _TAIL, 0)
            handle.seek(cut)
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    # A line still being written is no line yet.
    text = text[:text.rfind("\n") + 1]
    blocks = [block for block in re.split(f"(?m)^(?={_STARTED})", text) if block.startswith(_STARTED)]
    days: set[date] = set()
    whole = cut == 0
    for age, block in enumerate(reversed(blocks)):
        lines = [line for line in block.splitlines() if line.strip()]
        if any(line.startswith(_ENDED) for line in lines):
            whole = True
            break
        stopped = next((found[1] for line in lines if (found := _STOPPED.match(line))), None)
        answered = any(line.startswith(_ANSWERS) for line in lines)
        refused = stopped == _REFUSED_RC if stopped is not None else bool(_REFUSAL.search(lines[-1]))
        if not refused:
            if stopped is None and not answered and age == 0:
                continue  # running, or killed: it tells nothing
            if days and not answered and stopped in _NO_ANSWER_RC:
                continue  # between two refusals: the site has not answered meanwhile
            # An old record without a closing line does not say how the refresh ended: the row may be longer.
            whole = answered or stopped is not None
            break
        try:
            days.add(datetime.fromisoformat(lines[0][len(_STARTED):].split()[0]).astimezone(CHINA).date())
        except (ValueError, IndexError, OverflowError):
            whole = True
            break
        if answered:  # the row begins with this one
            whole = True
            break
    return (min(days), len(days), whole) if days else None


def _signature(run: PipelineRun) -> tuple[str, str] | None:
    if run.error_stage is None:
        return None
    return run.error_stage, re.sub(r"\d+", "#", run.error or "")[:160]


def _cause(runs: list[PipelineRun], sessions: list[date]) -> dict[str, Any] | None:
    latest = runs[-1]
    signature = _signature(latest)
    if signature is None:
        return None
    first = latest
    for run in reversed(runs):
        if _signature(run) != signature:
            break
        first = run
    known = next((entry for entry in _CAUSES if re.search(entry[0], latest.error or "")), None)
    code, summary, todo, action, path = known[1:] if known else (
        "unclassified", "原因没有归类，请看下面的原始错误。", "需要处理：先找到原因。", "查看当日日志并定位原因。", None)
    return {
        "code": code, "stage": latest.error_stage, "summary": summary,
        "detail": latest.error,
        "since": first.run_date.isoformat(), "sessions": _sessions_between(first.run_date, latest.run_date, sessions),
        "blocking": list(latest.blocking), "todo": todo, "action": action, "path": path,
    }


def _expected_run(moment: datetime, sessions: list[date]) -> date:
    """The last session whose run should already have been judged by the healthcheck."""
    today = moment.date()
    judged_through = today if moment.time() >= RUN_JUDGED else today - timedelta(days=1)
    if sessions and sessions[-1] >= today:
        past = [day for day in sessions if day <= judged_through]
        if past:
            return past[-1]
    # No usable calendar: the cron entry fires every weekday.
    while judged_through.weekday() >= 5:
        judged_through -= timedelta(days=1)
    return judged_through


def _deadline_status(due: date, today: date, sessions_left: int) -> str:
    if due < today:
        return "expired"
    return "urgent" if sessions_left <= _URGENT_SESSIONS else "soon" if sessions_left <= _SOON_SESSIONS else "ok"


def _sessions_behind(covered: date, moment: datetime, sessions: list[date]) -> int | None:
    """Published sessions after ``covered``; None when the calendar ends before today."""
    if not sessions or sessions[-1] < moment.date():
        return None
    through = published_through(moment).date()
    return sum(covered < day <= through for day in sessions)


def _sessions_between(first: date, last: date, sessions: list[date]) -> int | None:
    """Trading days from the first day to the last, both counted; None where the calendar does not reach."""
    last = _as_date(last)
    if not sessions or first < sessions[0] or last > sessions[-1]:
        return None
    return sum(first <= day <= last for day in sessions)


def _ends(path: Path, date_field: str) -> list[date]:
    """The last day a file covers, or one for every exchange it names."""
    if path.suffix == ".json":
        value: Any = json.loads(path.read_text(encoding="utf-8"))
        if "symbols_with_data" in value and (value["failed"] or value["symbols_with_data"] + value["empty"] < value["universe"]):
            raise _NotCovered("最近一次抓取没有完成")
        for key in date_field.split("."):
            value = value[int(key)] if isinstance(value, list) else value[key]
        if not isinstance(value, dict):
            return [_as_date(value)]
        absent = [name for code, name in (("SSE", "沪市"), ("SZSE", "深市")) if code not in value]
        if absent:
            raise _NotCovered(f"交易所登记里没有{'、'.join(absent)}")
        return [_as_date(day) for day in value.values()]
    metadata = pq.ParquetFile(path).metadata
    column = metadata.schema.names.index(date_field)
    latest: date | None = None
    for group in range(metadata.num_row_groups):
        statistics = metadata.row_group(group).column(column).statistics
        if statistics is None or not statistics.has_min_max:
            raise ValueError("parquet has no date statistics")
        value = _as_date(statistics.max)
        latest = value if latest is None or value > latest else latest
    if latest is None:
        raise ValueError("parquet has no rows")
    return [latest]


class _NotCovered(Exception):
    """A dataset is readable but says nothing about a whole exchange, or its download stopped half-way."""


def _ends_by_exchange(path: Path, date_field: str) -> list[date]:
    last = dict(pl.read_parquet(path, columns=["symbol", date_field])
                .group_by(pl.col("symbol").str.slice(-2)).agg(pl.col(date_field).max()).iter_rows())
    absent = [name for code, name in (("SH", "沪市"), ("SZ", "深市"), ("BJ", "北交所")) if last.get(code) is None]
    if absent:
        raise _NotCovered(f"{'、'.join(absent)}没有带日期的证据")
    return [_as_date(day) for day in last.values()]


def _as_date(value: Any) -> date:
    if isinstance(value, datetime):
        # A timezone-aware stamp is read on the China calendar like every session.
        return (value.astimezone(CHINA) if value.tzinfo else value).date()
    if isinstance(value, date):
        return value
    text = str(value)
    if re.fullmatch(r"\d{8}", text):
        return date(int(text[:4]), int(text[4:6]), int(text[6:]))
    return _as_date(datetime.fromisoformat(text))
