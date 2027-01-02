#!/usr/bin/env python3
"""The raw tables of ALPHA_C37 after its last day, 2025-08-29: what ``hybrid_evening.py --more`` names (src/quantagent/research/hybrid_evening_tables.py).

  base     every table from the sources that are stored, up to the session --to, in the new folder --out: one file for each table with the
           columns of the registered one, more.json, and manifest.json with the sources, their sha256, counts and holes. Asks nobody
  day      on the evening of --day the rows of that session, on top of the folder --on, which ends on the session before. Files of earlier
           evenings are named again in more.json, not copied. --allow-network asks the vendors, from 22:00 in China on; --vendor FOLDER reads stored
           answers instead. The command of the flow tables wants two readings, half an hour apart: call it once at 22:00, then ``day``, which calls
           it again for what is not settled. An ex-day for which the vendor shows no step yet is in ex_days.parquet, with its stand-in or the reason why there is none
  monthly  both registers that are read whole once a month, into the new folder --out: the share capital of every stock since 1984 (datacenter-web.eastmoney.com,
           about 400 questions) and Shenwan's list of industry changes (www.swsresearch.com, 3 files). ``day`` takes the newest of these folders
  against  the files of --on with the registered ones, row by row: counts only. For a folder with a pretended end
  proof    three steps for a session of the study: its certified rows in the form of a closing capture, ``day`` on it, and ``against``
  evenings closing captures against the forward panel, prices and states only: counts and differences, no row is kept

Days after the study are refused until configs/hybrid_evening.json says that the owner agreed. --pretended-end, which proves
the program where the right answer is known, goes with days of the study only. Nothing is overwritten.

  AI_quant_venv/bin/python3 scripts/hybrid_later_tables.py base --to 2026-12-31 --present ../present-tables --out runtime/data/u0/hybrid_evening/base_2026-12-31
  AI_quant_venv/bin/python3 scripts/hybrid_later_tables.py day --day 2027-01-04 --on runtime/data/u0/hybrid_evening/base_2026-12-31 \\
      --present ../present-tables --allow-network --out runtime/data/u0/hybrid_evening/2027-01-04

A host that answers with a refusal is named in one line, "REFUSED BY <host>: <code>", at once and whatever the exit code.

Exit codes: 2 refused, 4 written, but a table does not reach the day or was not read completely (manifest.json names them).
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import gzip
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TextIO
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(REPO)]

import build_u0_full_universe_gold as gold  # noqa: E402
import u0_extend_panel as extend  # noqa: E402

from quantagent.data.ashare import forward_execution as forward  # noqa: E402
from quantagent.data.ashare import industry_sw, later_tables as later, notice_distributions, second_source, share_capital  # noqa: E402
from quantagent.data.ashare.datacenter import MAX_PAGE_BYTES, PAGE_SIZE, DatacenterError, fetch_rows  # noqa: E402
from quantagent.data.ashare.eod_reconcile import align_to_tickflow  # noqa: E402
from quantagent.data.ashare.flow_tables import TABLES as FLOW_TABLES, normalise  # noqa: E402
from quantagent.data.ashare.http import HOST_MIN_INTERVAL, RETRY_EMPTY, RETRY_ENTITLEMENT, RETRY_OK, RETRY_RATE_LIMITED, FetchOutcome, HttpClient, utc_now  # noqa: E402
from quantagent.data.ashare.panel_states import LIMIT_EXCEPTIONS  # noqa: E402
from quantagent.data.ashare.session_gaps import classify_session_gaps, find_session_gaps  # noqa: E402
from quantagent.data.ashare.sources import SinaSource, TickFlowSource  # noqa: E402
from quantagent.backtest.quarantine import load_windows, log_access  # noqa: E402
from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.factors.company_items import members_known  # noqa: E402
from quantagent.factors.fields import A_SHARE  # noqa: E402
from quantagent.factors.published_items import A_STEP, DIVIDEND  # noqa: E402
from quantagent.market_rules.ashare import half_up_cents  # noqa: E402
from quantagent.research import hybrid_evening_tables as tables  # noqa: E402
from quantagent.research.hybrid_evening_tables import END, TABLES, Raw, Refused, a_time, check, may_read, read_more  # noqa: E402

DATA = Path(os.environ.get("QUANTAGENT_DATA_ROOT", REPO / "runtime/data"))
DECISION = REPO / "configs/hybrid_evening.json"
FLOWS = ("margin", "block_trades", "unusual", "institutions", "holders")
#: where a row comes from and when it was read: two sources say the same about a day although these differ
ORIGIN = ("source", "source_endpoint", "retrieved_at", "available_at", "serving_provider", "amount_source", "quality_status", "confirmed_by", "vendor_entry")
DIVIDENDS = ["cash_dividend_per_share", "stock_dividend_ratio", "rights_ratio"]
#: what of a panel row follows from the steps of the stock; the price of a halted one is carried over them
OF_A_STEP = ["open", "high", "low", "close", "adjust_factor", "is_limit_up", "is_limit_down", "limit_up_status", "limit_down_status", "ca_cash_per_share", "ca_share_ratio", "ca_basis", "buy_excluded", "buy_excluded_reason"]
LACKING = "lacking though the source has it"            # the evening's program reads this key of the manifest: {"industry": [stocks], "shares": [stocks]}
NEVER_A_NUMBER = frozenset({"689009.SH"})               # depositary receipts: the study scored it without a number of shares on every day, whatever a source says
NOT_TAKEN = "stocks of the source for which the table has nothing"
SH_SZ_CODES = r"(60|68|00|30)\d{4}"                     # the same as Shenwan's list writes them
SH_SZ = r"(60|68)\d{4}\.SH|(00|30)\d{4}\.SZ"      # A shares of both exchanges, as the command of the flow tables counts them
BARS = ["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount", "serving_provider", "available_at"]
#: the three collections of one-minute bars, each from the session after the last one of the one before it
MINUTES = (("collection", "u0/minute_1m/raw", "2026-08-06"), ("second", "u0/minute_1m/gap_2026/raw", "2026-12-18"), ("capture", "u0/minute_1m/live", None))
TOO_LATE = pd.Timedelta(hours=9, minutes=15)      # rule (4): on the next session nothing counts for an evening from then on
#: rule (6): where the bar of a stock on an evening comes from. The first that has the stock counts, whole, and its name stands in the row (serving_provider). Measured on 2026-12-23 to 12-31 (docs/DATA.md).
#: The minute bars are no third one: their highest and lowest minute is not the highest and lowest price of the day
MARGIN_FALL = 0.98
STATES_NAMED, STATES_AT_THE_END = 0.01, 0.03      # fourth supplement, point (2): from which share of unknown states on a session is named; a base does not end on one without the risk warnings of more stocks than the second
PRICE_SOURCES = (later.PROVIDER, "tickflow")
SECOND_PAUSE, SECOND_MOST = 7.5, 60      # its quota is ten questions a minute for everybody here; more stocks than this are no gap in the capture but no capture
MONTHLY, WHOLE = "hybrid_evening/monthly", {"shares": "shares/share_capital.parquet", "industry": "industry/industry_sw.parquet"}
FIRST_SHARES = "1984-01-01"      # the register has nothing older
REMEMBERED, PUBLISHED, AGAIN, GONE = "ex_days_remembered.parquet", "published_during_a_halt.parquet", "asked_again.parquet", "rows_gone.parquet"
CORRECTIONS = REPO / "configs/hybrid_evening_corrections.json"      # rows that are gone for good, as both reviews have written down; the same file in every branch
OWN_TABLES = ("adjust_factors", "dividends", "shares", "industry")      # whose rows this program looks for; the command of the flow tables looks for those of the others
#: names that more.json carries for the evening's program, in the folders of every evening, also when there is none: that program decides what they mean, here they change no exit code
OTHER_TERMS = "the vendor's terms do not give its step"          # the panel's credit follows the step there, and the table of distributions keeps what the vendor says
SIZE_DISPUTED, STILL_DIFFERENT = ("adjust_factors", "size disputed"), ("shares", "still different")
PAUSE = 1.0                      # seconds between two questions to one host, whoever it is
AFTER_A_FAILURE = 30.0           # before the one repetition of a question that failed; the second failure in a row ends the host
DATACENTER = "datacenter-web.eastmoney.com"
SLOW_ANSWERS = {DATACENTER: 75.0}      # seconds to wait for an answer: most come in 0.3 to 4, about one in thirteen needs more than 30, at random (first rehearsal of a real evening, 2027-01-02). The other hosts keep 30
BEFORE_THE_THIRD = 20.0          # seconds before one of these hosts, which did not answer twice, is asked a third and last time
REFUSALS = (401, 403, 429, 451, 456, 501, 555)      # 501 is Tencent's and 456 Sina's way of saying 429; 555 is cninfo's. After one the host is asked nothing more in this run, and the evening's command is told
IN_A_MESSAGE = re.compile(rf"\bHTTP ({'|'.join(map(str, REFUSALS))})\b")
#: whom a command of the other program asks, where its message names no address
ASKED_BY = {"u0_flow_tables.py": DATACENTER, "u0_minute_bars.py": "web.ifzq.gtimg.cn"}
HANDSHAKES = 8                   # Shenwan's: some of its servers show an incomplete chain of certificates; nothing was asked then, and nothing is skipped
TICKFLOW = "https://api.tickflow.org"
AT_ONCE = 50                     # stocks in one question to it


@dataclass(frozen=True)
class Sources:
    """Where the later rows come from; by default the newest folders on disk."""
    forward: Path                 # an execution panel of u0_extend_panel.py
    shares: Path
    industry: Path
    reports: Path                 # folder with periodic_reports, first_reported_values and a manifest with covered_to
    lists: Path                   # the newest dated list of all stocks
    delistings: Path
    present: Path | None = None   # checkout whose commands make the flow tables and the minute statistics
    flow_answers: Path | None = None
    flows_from: str | None = None
    minutes: tuple = MINUTES

    @classmethod
    def newest(cls, data: Path, **given) -> Sources:
        u0 = data / "u0"

        def last(pattern: str) -> Path:
            found = sorted(u0.glob(pattern))
            if not found:
                raise Refused(f"no {u0 / pattern}")
            return found[-1]

        chosen = {k: v for k, v in given.items() if v is not None}
        def whole(name: str) -> Path:
            """The last finished monthly reading, or before there is one the folder that the study's followers were made from."""
            return max((p for p in u0.glob(f"{MONTHLY}/[!.]*/{name}") if (p.parents[1] / "manifest.json").is_file()), default=None) or last(f"pit_????-??-??*/{name}")

        ways = {"shares": lambda: whole(WHOLE["shares"]), "industry": lambda: whole(WHOLE["industry"]),
                "reports": lambda: last("fundamentals/fwd_*/tables"), "lists": lambda: last("pit/_st_forward/instrument_snapshots/instruments_*.parquet"),
                "delistings": lambda: u0 / "pit/delisting_fresh/delisting_intervals.parquet", "flow_answers": lambda: u0 / "flows/_raw_present",
                "forward": lambda: max(u0.glob("panel/extended/????-??-??/execution_v*"), key=lambda p: (p.parent.name, int(p.name.removeprefix("execution_v"))))}
        return cls(**{name: chosen[name] if name in chosen else way() for name, way in ways.items()},
                   **{name: chosen[name] for name in ("present", "flows_from", "minutes") if name in chosen})


@dataclass
class Folder:
    """A folder that is being written: one file for each table, and what is said about it."""
    at: Path
    raw: Raw
    more: dict = field(default_factory=dict)
    said: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    spent: dict = field(default_factory=dict)
    incomplete: dict = field(default_factory=dict)
    replaced: dict = field(default_factory=dict)       # files of earlier evenings that are no longer named, because a row of them has changed
    ex_days: pd.DataFrame = field(default_factory=later.no_ex_days)       # of a base: the days on which the exchange's previous close moved and the vendor shows no step,
    open: pd.DataFrame = field(default_factory=later.nothing_open)        # and the steps of another size or without terms
    instead: dict = field(default_factory=dict)        # by table that is not complete only because rows are gone, the time that it would have

    def source(self, path: Path) -> Path:
        self.sources.setdefault(str(path), hash_file(path))
        return path

    def add(self, name: str, frame: pd.DataFrame | None, up_to: pd.Timestamp, before: Sequence[dict] = (), *, lacks: Sequence[pd.Timestamp] = (), checked: pd.Timestamp | None = None, **said) -> None:
        """One table: its new rows, if it has any, behind the files of the evenings before. ``up_to``: the time in China before which everything that was published has been read. ``lacks``: the sessions whose
        rows an event table does not hold; ``checked``: when the last 70 days of the margin numbers were last held against a new reading."""
        files = list(before)
        if frame is not None and len(frame):
            path = self.at / f"{name}.parquet"
            pq.write_table(later.conform(frame, pq.read_schema(self.raw.path(name))), path, compression="zstd")
            files.append({"path": str(path), "sha256": hash_file(path)})
        besides = {"missing sessions": [str(d.date()) for d in lacks]} if name in tables.EVENT_FIELDS else {"checked whole": in_china(checked or up_to)} if name == "margin" else {}
        self.more[name] = {"files": files, "fetched up to": in_china(up_to), **besides}
        self.said[name] = {"new rows": 0 if frame is None else len(frame), "fetched up to": in_china(up_to), **besides, **said}

    def without_rows(self, name: str, files: Sequence[dict], gone: pd.DataFrame) -> list[dict]:
        """The files of earlier evenings without the rows that ``gone`` names, which a new version replaces. A file that holds one stays as it is and is no longer named: its other rows go into a file of this evening."""
        kept, rest = [], []
        for one in files:
            hit = pd.MultiIndex.from_frame(pd.read_parquet(one["path"], columns=list(gone))).isin(pd.MultiIndex.from_frame(gone)) if len(gone) else np.zeros(1, dtype=bool)
            if hit.any():
                rest.append(pd.read_parquet(one["path"])[~hit])
                self.replaced.setdefault(name, []).append(one["path"])
            else:
                kept.append(one)
        if rest and len(rows := pd.concat(rest, ignore_index=True)):
            path = self.at / f"{name}_earlier.parquet"
            pq.write_table(later.conform(rows, pq.read_schema(self.raw.path(name))), path, compression="zstd")
            kept.insert(0, {"path": str(path), "sha256": hash_file(path)})
        return kept

    def read(self, name: str, reading: later.Reading) -> dict:
        """What is said of a reading. An incomplete one counts as none: the table keeps its older time."""
        if reading.why:
            self.incomplete[name] = reading.why
        return {"complete": not reading.why, **({"why not": reading.why} if reading.why else {}), **({"the source no longer has": list(reading.gone)} if reading.gone else {}), **({"the same row twice": list(reading.twice)} if reading.twice else {})}

    @contextmanager
    def timed(self, what: str) -> Iterator[None]:
        begun = time.perf_counter()
        yield
        self.spent[what] = round(time.perf_counter() - begun, 1)
        print(f"{what}: {self.spent[what]} s", flush=True)


def add_again(folder: Folder, rows: pd.DataFrame, day: pd.Timestamp) -> dict:
    """The one list of what is open after the evening of ``day`` (``later.asked_again``), and how a manifest names it: what is asked on the next evening, every step of another size and every step
    without terms. For the program that scores, more.json has the numbers of shares that still differ, [table, capture]: a stock that one of the two does not know stands in the manifest alone."""
    rows.to_parquet(folder.at / AGAIN, index=False)
    disputed, without = rows[rows["why"].eq(later.SIZE) & ~later.too_far(rows["vendor"], rows["exchange"])], rows[rows["why"].eq(later.NO_TERMS)]
    sizes = [{"symbol": s, "ex_date": str(d.date()), "vendor": round(float(a), 6), "exchange": round(float(b), 6)} for s, d, a, b in zip(disputed["symbol"], disputed["ex_date"], disputed["vendor"], disputed["exchange"])]
    both = [{"symbol": s, "total": [total_here, total], "listed": [listed_here, listed]} for s, (total, listed, total_here, listed_here) in sorted(folder.said.get("shares", {}).get("still different", {}).items()) if None not in (total, listed, total_here, listed_here)]
    for (table, field_), rows_of_it in ((SIZE_DISPUTED, sizes), (STILL_DIFFERENT, both)):
        folder.more.setdefault(table, {})[field_] = rows_of_it
    return {"asked again on the next evening": {str(why): [s if pd.isna(d) else f"{s} {d.date()}" for s, d in zip(one["symbol"], one["ex_date"])] for why, one in rows[later.asked_next(rows, day, folder.raw.sessions)].groupby("why")},
            "size disputed": sizes, "steps without terms": [f"{s} {d.date()}" for s, d in zip(without["symbol"], without["ex_date"])]}


def add_gone(folder: Folder, rows: pd.DataFrame) -> dict:
    """The rows that the sources no longer show, for the next evening and for the manifest."""
    rows.to_parquet(folder.at / GONE, index=False)
    return {"rows gone": {str(name): as_gone(one) for name, one in rows.groupby("table")}}


def all_gone(**lost: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([x.assign(table=name) for name, x in lost.items() if len(x)] or [NO_ROWS_GONE], ignore_index=True)


def as_gone(lost: pd.DataFrame) -> list[dict]:
    return [{"row": name, "day": str(d.date()), "since": str(since.date())} for name, d, since in zip(lost["name"], lost["day"], lost["since"])]


def gone_by(path: Path, name: str) -> pd.DataFrame:
    """The rows that the monthly reading behind a register, or one before it, has lost. A register that no monthly reading made says nothing of it."""
    about = path.parents[1] / "manifest.json"
    rows = (json.loads(about.read_text(encoding="utf-8")).get("tables", {}).get(name, {}).get("rows gone", []) if about.is_file() else [])
    return pd.DataFrame({"name": [x["row"] for x in rows], "day": [x["day"] for x in rows], "since": [x["since"] for x in rows]}).astype(later.nothing_lost().dtypes.to_dict()) if rows else later.nothing_lost()


def recorded_gone(day: pd.Timestamp) -> dict[str, set[str]]:
    """By table of this program, the rows that no longer count as gone on the evening of ``day``, because both reviews have written down that the source corrected itself. An entry of another form, of whatever table, stops the program, and so
    does one without two different reviews, or that counts from the day on which it was recorded: the rules of ``recorded_gone`` in ``flow_tables``, which reads the same file."""
    whole, out = json.loads(CORRECTIONS.read_text(encoding="utf-8")), {name: set() for name in OWN_TABLES}
    if not isinstance(whole, dict) or set(whole) != {"note", "rows gone"} or not isinstance(whole["rows gone"], list):
        raise Refused(f"{CORRECTIONS}: another form than a note and the rows gone")
    words = lambda x: isinstance(x, str) and bool(x.strip())  # noqa: E731
    for one in whole["rows gone"]:
        fits = isinstance(one, dict) and set(one) == {"table", "key", "reason", "reviews", "recorded", "from"} and one["table"] in (*OWN_TABLES, *FLOW_TABLES) and isinstance(one["key"], dict) and one["key"] and all(map(words, [*one["key"].values(), one["reason"]]))
        fits = fits and isinstance(one["reviews"], list) and all(map(words, one["reviews"])) and len({" ".join(x.split()).casefold() for x in one["reviews"]}) >= 2
        fits = fits and tables._a_day(one["recorded"]) and tables._a_day(one["from"]) and one["from"] > one["recorded"]
        if fits and one["table"] in out:
            stock, own = TABLES[one["table"]].keys
            fits = set(one["key"]) == {stock, own} and re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", one["key"][stock]) and tables._a_day(one["key"][own])
            if fits and pd.Timestamp(one["from"]) <= day:
                out[one["table"]].add(f"{one['key'][stock][:6] if one['table'] == 'industry' else one['key'][stock]} {one['key'][own]}")          # Shenwan's list has the code alone
        if not fits:
            raise Refused(f"{CORRECTIONS}: an entry of another form, {json.dumps(one, ensure_ascii=False)[:300]}")
    return out


def add_ex_days(folder: Folder, rows: pd.DataFrame | None, up_to: pd.Timestamp, published: pd.Series | None = None) -> None:
    """The ex-days after the study that are not simply the vendor's. This file replaces that of the evening before, also when it has no row. What this program has to remember besides, the ex-days that count
    as no change while the vendor is still asked, and the exchange's previous closes of the halted stocks, stands in two files that only the next evening reads, as the list of ``add_again`` does."""
    rows = later.no_ex_days() if rows is None else rows
    told = rows[~rows["treated"].isin(later.OWN)].reset_index(drop=True)
    path = folder.at / f"{tables.EX_DAYS}.parquet"
    told.to_parquet(path, index=False)
    rows.to_parquet(folder.at / REMEMBERED, index=False)
    published = pd.Series(dtype=float) if published is None else published
    pd.DataFrame({"symbol": published.index.astype(object), "prev_close": published.to_numpy(float)}).to_parquet(folder.at / PUBLISHED, index=False)
    folder.more[tables.EX_DAYS] = {"files": [{"path": str(path), "sha256": hash_file(path)}], "fetched up to": in_china(up_to)}
    folder.said[tables.EX_DAYS] = {"rows": len(told), "fetched up to": in_china(up_to), "replaces": "the file of the evening before",
                                   **{how: [f"{s} {d.date()}" for s, d in zip(one["symbol"], one["ex_date"])] for how, one in rows.groupby("treated")}}


@contextmanager
def new_folder(out: Path) -> Iterator[Path]:
    """A folder that appears only when everything in it is finished."""
    if out.exists():
        raise Refused(f"{out} exists; nothing is overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        yield work
        os.rename(work, out)
    finally:
        if work.exists():
            shutil.rmtree(work)


def finish(folder: Folder, out: Path, day: pd.Timestamp, kind: str, **said) -> dict:
    """more.json and manifest.json, with the paths that hold once the folder has its name, and what the reader of the evening says of them."""
    more = {name: {**one, "files": [{**f, "path": str(out / Path(f["path"]).name) if Path(f["path"]).parent == folder.at else f["path"]} for f in one["files"]]} for name, one in folder.more.items()}
    def judged(tables_then: dict) -> str | None:
        try:
            return check(replace(folder.raw, more=tables_then), day)
        except Refused as no:
            return str(no)

    handed = read_more(folder.more)
    verdict = judged(handed)
    # rows that are gone make an evening count for nothing until they are written down, and that holds from the next evening on: so the next one must be able to stand on this one
    goes_on = verdict is None or judged(handed | {name: replace(handed[name], up_to=at) for name, at in folder.instead.items()}) is None
    behind = replace(folder.raw, more=handed).behind(day) if verdict is None else {}
    manifest = {"kind": kind, "day": str(day.date()), "end of the registered files": str(folder.raw.end.date()), "made at": utc_now(), "commit": gold._source_commit(), "the evening's program refuses": verdict, "the next evening can stand on it": goes_on,
                "behind": {name: str(x.date()) for name, x in behind.items()}, "not read completely": folder.incomplete, "files of earlier evenings that this one replaces": folder.replaced, "tables": folder.said, **said, "sources": folder.sources,
                "seconds": folder.spent, "peak memory in MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                "files": {p.name: hash_file(p) for p in sorted(folder.at.glob("*.parquet"))}}
    (folder.at / "more.json").write_text(json.dumps(more, indent=1), encoding="utf-8")
    (folder.at / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return manifest


def in_china(moment: pd.Timestamp) -> str:
    """A time as more.json gives it: never a day alone."""
    return f"{moment:%Y-%m-%dT%H:%M:%S}+08:00"


def begun(read_at: pd.Series) -> pd.Timestamp:
    """When the first of these answers was given, in China: only what was published before it is certainly in all of them."""
    return pd.to_datetime(read_at, utc=True, format="ISO8601").dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).min()


def end_of(day: str | pd.Timestamp) -> pd.Timestamp:
    """The midnight that ends a day: the time for a manifest that names the last complete day only, and for a source that was asked for earlier days only."""
    return pd.Timestamp(day).normalize() + pd.Timedelta(days=1)


def older_rows(whole: pd.DataFrame, registered: pd.DataFrame, name: str, end: pd.Timestamp) -> dict:
    """How a later reading of a source differs from the registered file in the rows that the registered file gives."""
    when, keys = TABLES[name].when, TABLES[name].keys
    until = end + later.LATEST
    return later.compare(*(f[later.moments(f[when]) <= until] for f in (whole, registered)), keys, [c for c in ORIGIN if c in registered and c not in keys])


NO_ROWS_GONE = later.nothing_lost().assign(table=pd.Series(dtype=object))


def states_not_known(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(the counts of every session, what the manifest says): the sessions on which more than one in a hundred A shares of Shanghai and Shenzhen have an unknown state, which the program that scores judges; and of Beijing, which is
    never scored, on how many sessions nobody knows the risk warnings of more than that."""
    counts, beijing = (later.unknown_states(panel, stocks) for stocks in (SH_SZ, r"\d{6}\.BJ"))
    many, there = counts[counts["together"] > STATES_NAMED * counts["stocks"]], beijing[beijing["risk warning"] > STATES_NAMED * beijing["stocks"]].index
    return counts, {"sessions with unknown states of more than 1 % of the A shares of Shanghai and Shenzhen": {str(d.date()): {k: int(v) for k, v in one.items()} for d, one in many.to_dict("index").items()},
                    "risk warnings of Beijing unknown": {"sessions": len(there), **({"from": str(there[0].date()), "to": str(there[-1].date())} if len(there) else {})}}


# -- base ---------------------------------------------------------------------------------------------------

def base_prices(folder: Folder, src: Sources, to: pd.Timestamp) -> pd.Timestamp:
    """The panel, the bars, the factors and the dividends, all from the evidence of one forward panel. Returns the first session of that panel: certified rows count before it."""
    raw, end = folder.raw, folder.raw.end
    about = json.loads((src.forward / forward.MANIFEST_FILE).read_text())
    used = {name: Path(one["path"]) if Path(one["path"]).is_absolute() else raw.data / "u0" / one["path"] for name, one in about["inputs"].items()}
    for name in ("bars", "certified_factors", "adjust_factors", "certified_corporate_actions", "corporate_actions"):
        if hash_file(used[name]) != about["inputs"][name]["sha256"]:
            raise Refused(f"{used[name]} is not the file that {src.forward} was made from: the panel and the library would not agree")
        folder.source(used[name])
    join, last = map(pd.Timestamp, about["window"])

    differences = pd.read_parquet(src.forward / forward.DIFFERENCES_FILE)
    open_gaps = forward.gaps(pd.read_parquet(src.forward / forward.MISSING_FILE), differences, about)
    with folder.timed("steps and dividends"):
        before, newer = (pd.read_parquet(used[name]) for name in ("certified_factors", "adjust_factors"))
        chain, moved, doubtful = forward.continue_factors(before, newer, join)
        ledger = used["adjust_factors"].with_name("adjust_factors_ledger.csv")
        empty = pd.read_csv(ledger, dtype=str).query("retry_class == 'EMPTY'")["recorded_at"] if ledger.exists() else pd.Series(dtype=object)
        chain, by_notice = with_notices(chain, pl.scan_parquet(used["bars"]), join, to, pq.read_schema(raw.path("adjust_factors")).names)
        paid_before, paid_newer = (pd.read_parquet(used[name]) for name in ("certified_corporate_actions", "corporate_actions"))
        paid = pd.concat([paid_before[paid_before["ex_date"] <= join], paid_newer[paid_newer["ex_date"] > join]], ignore_index=True)
    with folder.timed("panel"):
        panel = forward.load_forward_panel(src.forward, accepted=open_gaps)[0]
        folder.source(src.forward / forward.PANEL_FILE)
        certified = pd.read_parquet(folder.source(raw.path("panel")), filters=[("trade_date", ">", end), ("trade_date", "<", join), ("trade_date", "<=", to)])
        bars = pl.scan_parquet(used["bars"])
        corrected = bars.filter(pl.col("quality_status") == extend.QUALITY_CORRECTED, pl.col("trade_date") > end).select(BARS).collect().to_pandas()
        certified, mended = with_corrections(certified, corrected)
        rows = pd.concat([x for x in (certified, panel[(panel["trade_date"] > end) & (panel["trade_date"] <= to)]) if len(x)], ignore_index=True)
        rows, chain, paid, added = with_errata(raw, rows, chain, paid, bars, to)
        errata_files(folder)
        rows_of_prices = rows[["symbol", "trade_date", "close", "delisting_writeoff"]]
        folder.add("panel", rows, end_of(min(last, to)), from_the_errata=added, certified_rows=len(certified), corrected=mended, without_a_measured_amount=int((~rows["amount_measured"]).sum()),
                   holes={what: {"names": len(names), **({"which": sorted(names)} if len(names) <= 40 else {})} for what, names in open_gaps.items()}, **{OTHER_TERMS: later.other_terms(rows, paid)}, **named_differences(differences, end, to))
    with folder.timed("bars"):
        old = pl.scan_parquet(raw.path("bars")).filter(pl.col("trade_date") <= end)
        pair = old.select(BARS[:8]).join(bars.filter(pl.col("trade_date") <= end).select(BARS[:8]), on=later.KEYS, how="full", suffix="_later")
        counts = pair.select(rows=pl.len(), only_registered=pl.col("symbol_later").is_null().sum(), only_later=pl.col("symbol").is_null().sum(),
                             **{f"{c}_differs": (pl.col(c).ne_missing(pl.col(f"{c}_later")) & pl.col("symbol").is_not_null() & pl.col("symbol_later").is_not_null()).sum() for c in BARS[2:8]}).collect(engine="streaming")
        rows = bars.filter(pl.col("trade_date") > end, pl.col("trade_date") <= to).select(pq.read_schema(raw.path("bars")).names).collect().to_pandas()
        folder.source(raw.path("bars"))
        folder.add("bars", rows, end_of(min(last, to)), older_rows=counts.row(0, named=True), without_an_amount=int(rows["amount"].isna().sum()))
    with folder.timed("adjust_factors, dividends"):
        folder.add("adjust_factors", chain[(chain["effective_date"] > end) & (chain["effective_date"] <= to)], min(begun(pd.concat([newer["retrieved_at"], empty])), end_of(to)),
                   joined_on=str(join.date()), older_rows=older_rows(newer, before, "adjust_factors", min(end, join)), rescaled={str(s): float(v) for s, v in moved.items()},
                   not_joined=doubtful.to_dict(), from_notices=by_notice, from_the_errata=added)
        folder.ex_days, folder.open = left_by_the_panel(raw, differences, rows_of_prices, chain, paid, errata_days(raw.data), to)
        folder.add("dividends", paid[(paid["ex_date"] > end) & (paid["ex_date"] <= to)], min(begun(paid_newer["retrieved_at"]), end_of(to)), joined_on=str(join.date()),
                   older_rows=older_rows(paid_newer, paid_before, "dividends", min(end, join)), not_in_the_vendors_table=by_notice, from_the_errata=added)
    return join


def named_differences(differences: pd.DataFrame, end: pd.Timestamp, to: pd.Timestamp) -> dict:
    """What the exchanges published otherwise than the forward panel has it, by stock and day, as an evening hands on its own; no price."""
    if not len(differences):
        return {"differences": {}, "the previous close is not the exchange's": []}
    rows = differences[differences["trade_date"].gt(end) & differences["trade_date"].le(to)].sort_values(["trade_date", "symbol"])
    names = {str(check): [f"{s} {d.date()}" for s, d in zip(one["symbol"], one["trade_date"])] for check, one in rows.groupby("check")}
    return {"differences": names, "the previous close is not the exchange's": names.get("previous_close", [])}


def left_by_the_panel(raw: Raw, differences: pd.DataFrame, rows: pd.DataFrame, chain: pd.DataFrame, paid: pd.DataFrame, settled: pd.DataFrame, to: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(the days of the base on which the exchange's previous close moved and the vendor shows no step; the steps that are there with another size or without terms), as an evening leaves them.

    For the size only what the forward panel's own comparison with the exchange names is looked at. ``rows``: stock, day, close and write-off of the panel; ``chain``, ``paid``: its steps and distributions."""
    sessions, listed = raw.sessions[raw.sessions <= to], set(rows.loc[rows["trade_date"].eq(to) & ~rows["delisting_writeoff"].astype(bool), "symbol"])
    moved = differences[differences["check"].eq("previous_close")] if len(differences) else pd.DataFrame(columns=["symbol", "trade_date", "published"])
    moved = moved[moved["trade_date"].gt(raw.end) & moved["trade_date"].le(to) & moved["symbol"].isin(listed)]
    stepped = chain[chain["effective_date"].isin(sessions[sessions > raw.end]) & chain["symbol"].isin(listed)]
    names = sorted({*moved["symbol"], *stepped["symbol"]})
    closes = pd.concat([pd.read_parquet(raw.path("panel"), columns=["symbol", "trade_date", "close"], filters=[("trade_date", "==", raw.end), ("symbol", "in", names or [""])]), rows.loc[rows["symbol"].isin(names), ["symbol", "trade_date", "close"]]])
    closes, in_errata, terms = closes.set_index(["symbol", "trade_date"])["close"].astype(float), settled.groupby("symbol")["ex_date"].agg(set).to_dict(), later.terms_of(paid[paid["symbol"].isin(names)])
    ex_days, left = [], []
    for s in names:
        own = chain[chain["symbol"].eq(s)]
        days = {d: {"close_before": np.nan, "reference_price": np.nan, "first_seen": to} for d in stepped.loc[stepped["symbol"].eq(s), "effective_date"]}
        for d, published in moved.loc[moved["symbol"].eq(s), ["trade_date", "published"]].itertuples(index=False):
            days[d] = {"close_before": closes.get((s, sessions[sessions < d][-1]), np.nan), "reference_price": float(published), "first_seen": to}
            if d not in later._real(later.steps_in(own)).index:
                waited = int((sessions > d).sum())
                ex_days.append({"symbol": s, "ex_date": d, **days[d], "step_exchange": days[d]["close_before"] / days[d]["reference_price"], "retrieved_at": str(to.date()),
                                "treated": later.NO_CHANGE if waited >= later.SESSIONS_TO_ANSWER else later.UNRESOLVED, "reason": "the exchange published another previous close than the panel has, and the vendor's page shows no step"})
        left += (found := later.open_steps(s, own, days, terms, in_errata.get(s, ())))
        ex_days += [{c: one[c] for c in ("symbol", "ex_date", "close_before", "reference_price", "first_seen")} | {"step_exchange": one["exchange"], "retrieved_at": str(to.date()), "treated": later.UNRESOLVED, "reason": "the vendor's step is not the exchange's, 5 % or more away"}
                    for one in found if one["why"] == later.SIZE and later.too_far(one["vendor"], one["exchange"])]
    empty = later.no_ex_days(), later.nothing_open()
    return tuple(pd.DataFrame(x, columns=list(e)).astype(e.dtypes.to_dict()) if x else e for x, e in zip((ex_days, left), empty))


def pages_not_joined(folder: Folder, to: pd.Timestamp) -> pd.DataFrame:
    """The listed stocks of whose later factor page nothing could be used: nobody knows their steps since, so each goes on as unresolved and is asked for on every evening."""
    panel = pd.concat([pd.read_parquet(f["path"], columns=["symbol", "delisting_writeoff"], filters=[("trade_date", "==", to)]) for f in folder.more["panel"]["files"]] or [pd.DataFrame(columns=["symbol", "delisting_writeoff"])])
    listed = set(panel.loc[~panel["delisting_writeoff"].astype(bool), "symbol"])
    rows = [{"symbol": s, "ex_date": to, "treated": later.UNRESOLVED, "reason": f"the later factor page is not used: {why}", "first_seen": to, "retrieved_at": folder.more["adjust_factors"]["fetched up to"]}
            for s, why in sorted(folder.said["adjust_factors"]["not_joined"].items()) if s in listed]
    return pd.DataFrame(rows, columns=later.EX_COLUMNS).astype(later.no_ex_days().dtypes.to_dict())


def with_corrections(panel: pd.DataFrame, corrected: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Certified rows whose volume or amount was proven wrong later and is right in the bars: both tables say the same then."""
    if not len(panel) or not len(corrected):
        return panel, []
    keys = pd.MultiIndex.from_frame(panel[later.KEYS])
    right = corrected.set_index(later.KEYS)
    hit = np.flatnonzero(keys.isin(right.index))
    own = right.loc[keys[hit]]
    if not np.allclose(own["close"].to_numpy(float), panel["close"].to_numpy(float)[hit]):
        raise Refused("a corrected bar has another close than the panel")
    panel = panel.copy()
    for column, value in (("volume", own["volume"].to_numpy(float)), ("amount", own["amount"].to_numpy(float)), ("amount_measured", own["amount"].notna().to_numpy()), ("amount_source", own["serving_provider"].to_numpy())):
        panel.iloc[hit, panel.columns.get_loc(column)] = value
    return panel, [f"{s} {d.date()}" for s, d in keys[hit]]


def with_notices(chain: pd.DataFrame, bars: pl.LazyFrame, join: pd.Timestamp, to: pd.Timestamp, columns: list[str]) -> tuple[pd.DataFrame, dict]:
    """A stock whose factor page is empty has its steps from its own notices, as in the forward panel. Those up to the end of the study, which the study's rows lack, stay out (rule 9)."""
    dividends, searched = notice_distributions.load_notice_distributions()
    searched = searched[~searched.index.isin(chain["symbol"])]
    closes = bars.filter(pl.col("symbol").is_in(list(searched.index)), pl.col("trade_date") > join - pd.Timedelta(days=gold.LIMIT_LOOKBACK_DAYS), pl.col("trade_date") <= to, pl.col("volume") > 0).select("symbol", "trade_date", "close").collect().to_pandas()
    pages = notice_distributions.factor_pages(dividends[dividends["ex_date"] <= to], searched, closes)
    pages = pages[pages["hfq_factor"].ne(1.0) & pages["effective_date"].gt(max(join, END))]
    if not len(pages):
        return chain, {}
    rows = pages.assign(adjustment_method="hfq", source=later.NOTICES, source_endpoint=notice_distributions.TABLE.name, available_at=pages["effective_date"].dt.strftime("%Y-%m-%d"), quality_status="OK")
    return pd.concat([chain, rows[columns]], ignore_index=True), {str(s): [str(d.date()) for d in days] for s, days in pages.groupby("symbol")["effective_date"]}


def errata(data: Path, after: pd.Timestamp, to: pd.Timestamp) -> pd.DataFrame:
    """Rule (9): distributions of ordinary holders that the vendor's pages lack, found since and read in the company's notice. Only ex-days after the study: its own rows stay what they are."""
    path = data / "u0/second_source" / later.ERRATA
    rows = pd.read_csv(path).astype({"ex_date": "datetime64[ns]"})
    rows = rows[(rows["ex_date"] > max(after, END)) & (rows["ex_date"] <= to) & rows["step_notice"].notna()].reset_index(drop=True)
    told = pd.to_datetime(rows["notice"].astype(str).str.extract(r"/(\d{4}-\d{2}-\d{2})/")[0]).astype("datetime64[ns]").fillna(rows["ex_date"])
    return pd.DataFrame({"symbol": rows["symbol"], "ex_date": rows["ex_date"], "step": rows["step_notice"], "cash": rows["our_cash"].fillna(0.0), "new": rows["our_new_shares"].fillna(0.0), "told": told, "notice": rows["notice"], "over": rows["problem"].ne("step missing"),
                         "read": json.loads(path.with_name("manifest.json").read_text())["retrieved_at"] if len(rows) else ""})


def errata_files(folder: Folder) -> None:
    """The manifest names the list and where it says when it was read, with their sha256, also on an evening for which the list has nothing."""
    for name in (later.ERRATA, "manifest.json"):
        folder.source(folder.raw.data / "u0/second_source" / name)


def errata_days(data: Path) -> pd.DataFrame:
    """Every ex-day of the errata, those of the study included: there a page may differ from what was stored."""
    return pd.read_csv(data / "u0/second_source" / later.ERRATA, usecols=["symbol", "ex_date"]).astype({"ex_date": "datetime64[ns]"})


def errata_factors(wrong: pd.DataFrame) -> pd.DataFrame:
    """Their steps with the origin of the row, on no level yet."""
    return pd.DataFrame({"symbol": wrong["symbol"], "effective_date": wrong["ex_date"], "step": wrong["step"], "over": wrong["over"], "adjustment_method": "hfq", "source": later.ERRATA, "source_endpoint": wrong["notice"], "retrieved_at": wrong["read"],
                         "available_at": wrong["ex_date"].dt.strftime("%Y-%m-%d"), "quality_status": "OK"})


def errata_dividends(wrong: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame({"symbol": wrong["symbol"], "ex_date": wrong["ex_date"], "action_type": "dividend", "cash_dividend_per_share": wrong["cash"], "stock_dividend_ratio": wrong["new"], "rights_ratio": 0.0, "announce_date": wrong["told"],
                         "record_date": pd.NaT, "source": later.ERRATA, "source_endpoint": wrong["notice"], "retrieved_at": wrong["read"], "available_at": wrong["told"].dt.strftime("%Y-%m-%d"), "quality_status": "OK"})[list(columns)]


def not_used_yet(wrong: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """The errata for which the steps have still another row: a step that the vendor lacks is used only as long as it does, one that it has wrong is replaced (``over``)."""
    keys, factors = pd.MultiIndex.from_frame(wrong[["symbol", "ex_date"]]), factors[factors["source"].ne(later.EXCHANGE)]
    there, used = (pd.MultiIndex.from_frame(f[["symbol", "effective_date"]]) for f in (factors, factors[factors["source"].eq(later.ERRATA)]))
    return wrong[np.where(wrong["over"].astype(bool), ~keys.isin(used), ~keys.isin(there))]


def made_again(old: pd.DataFrame, since: dict[str, pd.Timestamp], bars: pl.LazyFrame, master: pd.DataFrame, factors: pd.DataFrame, dividends: pd.DataFrame, known: pd.Series, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Panel rows of stocks whose steps are known otherwise now, each from ``since`` on, made by the functions that made them. ``old``: their rows, those of the session before included.

    What the exchanges said of these days (halts, risk warnings, delisting periods) is taken from the rows themselves; only what follows from a step is taken from the new ones.
    """
    mine = bars.filter(pl.col("symbol").is_in(list(since)))
    valued = dividends[dividends["symbol"].isin(since) & dividends[DIVIDENDS].fillna(0.0).gt(0).any(axis=1)]
    rows, out = old[old["symbol"].isin(since)].copy(), []
    for day in sorted(d for d in rows["trade_date"].unique() if d >= min(since.values())):
        names = [s for s, first in since.items() if first <= day]
        previous = sessions[sessions < day][-1]
        was, before = (rows[rows["trade_date"].eq(d) & rows["symbol"].isin(names)] for d in (day, previous))
        evidence = capture_of(was, before, day, pd.Series(dtype=object))[1]
        then = later.Before(previous, before, master[master["symbol"].isin(names)], factors[factors["symbol"].isin(names)], valued, later.no_ex_days())
        now = evening_panel(then, mine.filter(pl.col("trade_date") <= day, pl.col("symbol").is_in(names)), evidence, valued, known, day, sessions)[0].set_index("symbol")
        fresh = was.set_index("symbol")
        if set(fresh.index) != set(now.index):
            raise Refused(f"the rows of {day.date()} cannot be made again: {sorted(set(fresh.index) ^ set(now.index))[:3]}")
        fresh[OF_A_STEP] = now.loc[fresh.index, OF_A_STEP].to_numpy()
        fresh = fresh.reset_index()[list(rows)].astype(rows.dtypes.to_dict())
        rows = pd.concat([rows[~(rows["trade_date"].eq(day) & rows["symbol"].isin(names))], fresh], ignore_index=True)
        out.append(fresh)
    return pd.concat(out, ignore_index=True)


def with_errata(raw: Raw, rows: pd.DataFrame, chain: pd.DataFrame, paid: pd.DataFrame, bars: pl.LazyFrame, to: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """(panel rows, steps and dividends after the end with what the errata add, which these are)."""
    wrong = errata(raw.data, raw.end, to)
    wrong = not_used_yet(wrong, chain)
    master = pd.read_parquet(raw.path("master"))
    for n in range(len(wrong)):
        one = wrong.iloc[[n]]
        s, day, step = one["symbol"].iloc[0], one["ex_date"].iloc[0], float(one["step"].iloc[0])
        own = chain[chain["symbol"].eq(s)].sort_values("effective_date")
        level = own.loc[own["effective_date"] < day, "hfq_factor"]
        had = own.loc[own["effective_date"].eq(day), "hfq_factor"]
        change = step * (level.iloc[-1] if len(level) else 1.0) / had.iloc[0] if len(had) else step                    # of the vendor's own step, where it has one
        chain = chain[~(chain["symbol"].eq(s) & chain["effective_date"].eq(day))].reset_index(drop=True)
        behind = chain["symbol"].eq(s) & (chain["effective_date"] > day)
        row = errata_factors(one).rename(columns={"step": "hfq_factor"}).assign(hfq_factor=(level.iloc[-1] if len(level) else 1.0) * step)[list(chain)]
        chain = together(chain.assign(hfq_factor=chain["hfq_factor"].where(~behind, chain["hfq_factor"] * change)), row)
        if not (paid["symbol"].eq(s) & paid["ex_date"].eq(day)).any():                     # the vendor may have the dividend and only lack the step
            paid = together(paid, errata_dividends(one, list(paid)))
        previous = raw.sessions[raw.sessions < day][-1]
        mine = rows["symbol"].eq(s)
        if previous <= raw.end:
            raise Refused(f"the ex-day {s} {day.date()} of the errata is the first session after the end: its row needs the one before")
        fresh = made_again(rows[mine & rows["trade_date"].between(previous, day)], {s: day}, as_bars(bars.filter(pl.col("symbol") == s)), master, chain, paid, pd.Series({s: to}), raw.sessions)
        later_rows = mine & (rows["trade_date"] > day)
        rows = rows.assign(adjust_factor=rows["adjust_factor"].where(~later_rows, rows["adjust_factor"] * change))
        rows = together(rows[~(mine & rows["trade_date"].eq(day))], fresh)
    return rows, chain, paid, [f"{s} {d.date()}" for s, d in zip(wrong["symbol"], wrong["ex_date"])]


def base_histories(folder: Folder, src: Sources, to: pd.Timestamp) -> None:
    """Tables whose later source holds the whole history: shares, industry, reports, readings, shareholder counts."""
    raw, end = folder.raw, folder.raw.end
    reports = json.loads((src.reports / "manifest.json").read_text())
    counted = json.loads(raw.path("holder_counts").with_suffix(".manifest.json").read_text())
    ways = {"shares": (src.shares, None), "industry": (src.industry, None), "reports": (src.reports / "periodic_reports.parquet", reports["covered_to"]),
            "readings": (src.reports / "first_reported_values.parquet", reports["covered_to"]), "holder_counts": (raw.path("holder_counts"), covered_by(raw, counted))}
    for name, (path, covered) in ways.items():
        with folder.timed(name):
            whole, registered = pd.read_parquet(folder.source(path)), pd.read_parquet(folder.source(raw.path(name)))
            rows = later.industry_after(whole, end, to) if name == "industry" else later.after(whole, TABLES[name].when, end, to)
            rows, had = (rows, 0) if name == "industry" else later.without(rows, registered[later.moments(registered[TABLES[name].when]) <= end + later.LATEST], TABLES[name].keys)
            said = {"older_rows": older_rows(whole, registered, name, end), "already registered": had}
            if name == "industry":
                said["closed on another day than before their successor"] = later.closed_otherwise(registered, whole, end)
            up_to = min(end_of(covered), end_of(to)) if covered else begun(whole["retrieved_at"])                     # shares and industry: when their last whole reading began
            folder.add(name, rows, up_to, **said)


def covered_by(raw: Raw, manifest: dict) -> str:
    """The last day of notices that the registered reports were made from; the shareholder counts are read in the same filings."""
    notices = raw.path("reports").with_name("announcements.manifest.json")
    return json.loads(notices.read_text())["end_date"] if notices.exists() else manifest["end_date"]


def broken(readings: pd.DataFrame, stores: Sequence[Path], workers: int, columns: list[str]) -> pd.DataFrame:
    """Figures broken over a line end in the filings behind ``readings``, as ``u0_fundamentals_build.py rests`` writes them."""
    import u0_fundamentals_build as fundamentals

    about = readings.astype({"announcementId": str}).set_index("announcementId")
    cells = [{"announcementId": a, "field": f, **cell} for store in stores for a, of in fundamentals.read_rests(store, about["report_type"].to_dict(), workers) for f, cell in of.items()]
    found = pd.DataFrame(cells, columns=["announcementId", "field", "printed", "value", "how"]).astype({"announcementId": object, "field": object, "printed": float, "value": float, "how": object})
    found = found.drop_duplicates(["announcementId", "field"])
    of = about.loc[found["announcementId"]]
    used = [of[f].iloc[i] for i, f in enumerate(found["field"])]
    found = found.assign(**{c: of[c].to_numpy() for c in ("symbol", "report_period", "ann_date", "available_at", "retrieved_at", "document_url")})
    found = found[found["printed"].eq(used)].reset_index(drop=True)
    return found.assign(source="cninfo", source_endpoint="static finalpage document", quality_status=np.where(found["value"].notna(), "OK", "LEFT"))[columns]


def base_rests(folder: Folder, src: Sources, to: pd.Timestamp, workers: int) -> None:
    raw, end = folder.raw, folder.raw.end
    with folder.timed("rests"):
        readings = later.after(pd.read_parquet(src.reports / "first_reported_values.parquet"), TABLES["readings"].when, end, to)
        stores = [p for p in (raw.data / "u0/fundamentals/_raw/filings.sqlite", src.reports.parent / "_raw/filings.sqlite") if p.exists()]
        rows = broken(readings, stores, workers, pq.read_schema(raw.path("rests")).names)
        folder.add("rests", rows, min(end_of(json.loads((src.reports / "manifest.json").read_text())["covered_to"]), end_of(to)), readings_looked_at=len(readings), by_kind=rows["how"].value_counts().to_dict())


def base_turnovers(folder: Folder, to: pd.Timestamp) -> None:
    """Amounts for the bars that have none, where the second source and the minute bars agree: the rule of ``u0_second_source.py check, build``."""
    raw, root, minutes = folder.raw, folder.raw.data / "u0/second_source", folder.raw.data / "u0/minute_1m/raw"
    with folder.timed("measured_turnover"):
        bars = pd.concat([pd.read_parquet(f["path"], columns=BARS) for f in folder.more["bars"]["files"]], ignore_index=True) if folder.more["bars"]["files"] else pd.DataFrame(columns=BARS)
        lacking = bars[bars["amount"].isna() & (bars["volume"] > 0) & bars["symbol"].str.fullmatch(SH_SZ)]
        rows, confirmed, last = pd.DataFrame(), 0, raw.end
        if len(lacking):
            bundle = root / "unpacked/inv/qlib_bin"
            last = pd.Timestamp(pd.read_csv(bundle / "calendars/day.txt", header=None)[0].iloc[-1])
            theirs = second_source.read_qlib(bundle, lacking["trade_date"].min(), lacking["trade_date"].max(), sorted(lacking["symbol"].unique())).astype({"trade_date": "datetime64[ns]"})
            own = [second_source.minute_daily(minutes / s[-2:] / f"{s[:6]}.parquet", s, g["trade_date"].min(), g["trade_date"].max()).astype({"trade_date": "datetime64[ns]"})
                   for s, g in lacking.groupby("symbol") if (minutes / s[-2:] / f"{s[:6]}.parquet").exists()]
            table = lacking.merge(theirs[[*later.KEYS, "volume", "amount"]], on=later.KEYS, how="left", suffixes=("", "_ref"))
            table = table.merge(pd.concat(own)[[*later.KEYS, "volume", "amount"]].rename(columns={"volume": "volume_min", "amount": "amount_min"}) if own else pd.DataFrame(columns=[*later.KEYS, "volume_min", "amount_min"]).astype({"trade_date": "datetime64[ns]"}), on=later.KEYS, how="left")
            good = same_turnover(table)
            rows, confirmed = table[good], int(good.sum())
            registered = pd.read_parquet(raw.path("measured_turnover")).iloc[0]
            rows = rows[later.KEYS].assign(amount=rows["amount_ref"], available_at=rows["trade_date"] + pd.Timedelta(hours=15), retrieved_at=json.loads((root / "manifest.json").read_text())["retrieved_at"],
                                           quality_status="OK", **{c: registered[c] for c in ("source", "source_endpoint", "confirmed_by")})
        asked = to if not len(lacking) or lacking["trade_date"].max() <= last else last          # the table answers only for bars without an amount
        folder.add("measured_turnover", rows, end_of(asked), bars_without_an_amount=len(lacking), stocks=sorted(lacking["symbol"].unique()), confirmed=confirmed, not_confirmed=len(lacking) - confirmed)


def same_turnover(table: pd.DataFrame) -> pd.Series:
    """Rows whose turnover may be taken from the second source: it, the minute bars and the bar say the same of the volume, the first two of the amount, and the average price is one of the day."""
    near = [later.off_by(table[a], table[b]) <= 1e-3 for a, b in (("amount_ref", "amount_min"), ("volume_ref", "volume"), ("volume_min", "volume"))]
    return near[0] & near[1] & near[2] & second_source.units_hold(table[["volume", "low", "high"]].assign(amount=table["amount_ref"]))


def base_master(folder: Folder, src: Sources, to: pd.Timestamp) -> None:
    raw, end = folder.raw, folder.raw.end
    with folder.timed("master"):
        registered = pd.read_parquet(folder.source(raw.path("master")))
        if src.lists == raw.path("master"):                                                     # a proof on open days: the list of the day is the register itself
            registered = registered[registered["listing_date"] <= end]
        first = pd.concat([pd.read_parquet(f["path"], columns=later.KEYS) for f in folder.more["bars"]["files"]]).groupby("symbol")["trade_date"].min() if folder.more["bars"]["files"] else pd.Series(dtype="datetime64[ns]")
        older = set(pd.read_parquet(raw.path("bars"), columns=["symbol"], filters=[("trade_date", "<=", end)])["symbol"].unique())
        first = first[~first.index.isin(older - set(registered.loc[later.without_a_day(registered), "symbol"]))]
        rows, unsure = later.master_after(registered, stock_list(folder.source(src.lists)), delisting_days(folder.source(src.delistings)), end, to, first)
        bars_without_a_stock(unsure)
        folder.add("master", rows, min(end_of(to), begun(pd.read_parquet(src.delistings, columns=["retrieved_at"])["retrieved_at"])), **unsure,
                   listed_since=int((rows["listing_date"] > end).sum()), delisted_since=int((rows["delisting_date"] > end).sum()))


def bars_without_a_stock(unsure: dict) -> None:
    """Every stock with a bar after the study has a listing day, if only that of its first bar: one without is a fault of this program, and its dividends would stop the evening."""
    if bad := unsure["bars without a stock"]:
        raise Refused(f"stocks with a bar and without a listing day in the registered file and in the rows that go on with it: {few(bad)}")


def same_dividends(raw: Raw, day: pd.Timestamp) -> None:
    """The comparison of ``published_items._not_known``, which would stop the evening half an hour later, for the rows after the registered files: the dividend that the panel enters is the sum of the records that
    belong to the row. A record belongs to the stock's first row on or after its ex-day; one from before the listing to none."""
    parts = raw.later("panel", day, [*later.KEYS, "adjust_factor", "ca_cash_per_share", "ca_basis", "delisting_writeoff"])
    if not parts:
        return
    rows = pd.concat(parts, ignore_index=True)
    rows = rows[rows["symbol"].str.fullmatch(A_SHARE) & ~rows["delisting_writeoff"].eq(True) & rows["adjust_factor"].notna()].sort_values(later.KEYS, ignore_index=True)
    rows["before"] = rows.groupby("symbol")["trade_date"].shift()
    rows = rows[rows["ca_basis"].eq(DIVIDEND)]
    if first := sorted(rows.loc[rows["before"].isna(), "symbol"]):                # the row before is one of the study, where the stock has any
        old = pd.read_parquet(raw.path("panel"), columns=later.KEYS, filters=[("symbol", "in", first), ("trade_date", "<=", raw.end)])
        rows["before"] = rows["before"].fillna(rows["symbol"].map(old.groupby("symbol")["trade_date"].max()))
    records = raw.known("dividends", day, ["symbol", "ex_date", "cash_dividend_per_share"])
    records = records[(records["cash_dividend_per_share"] > 0) & (records["ex_date"] >= records["symbol"].map(raw.listed))]
    both = rows[["symbol", "trade_date", "before"]].merge(records, on="symbol")
    paid = both[(both["ex_date"] <= both["trade_date"]) & ~(both["ex_date"] <= both["before"])].groupby(later.KEYS, as_index=False)["cash_dividend_per_share"].sum()
    rows = rows.merge(paid, how="left", on=later.KEYS).fillna({"cash_dividend_per_share": 0.0})
    other = rows[(rows["cash_dividend_per_share"] - rows["ca_cash_per_share"]).abs() > A_STEP]
    if len(other):
        named = [f"{one.symbol} {one.trade_date.date()}: {one.ca_cash_per_share:g} in the panel, {one.cash_dividend_per_share:g} in the table" for one in other.itertuples()]
        raise Refused(f"the panel enters another dividend than the table has, and the evening's builder of the published measures would end with it: {few(named)}")


def stock_list(path: Path) -> pd.DataFrame:
    rows = pd.read_parquet(path)
    rows = rows[rows["instrument_type"].eq("stock")] if "instrument_type" in rows else rows
    rows = rows[["symbol", "name", "listing_date"]].assign(source=rows["source"], read_at=rows["retrieved_at"] if "retrieved_at" in rows else rows["source_timestamp"])
    dates = pd.to_datetime(rows["listing_date"])
    return rows.assign(listing_date=dates.where(dates >= "1990-01-01")).reset_index(drop=True)


def delisting_days(path: Path) -> pd.Series:
    rows = pd.read_parquet(path)
    return pd.to_datetime(rows.set_index("symbol")["effective_start"], errors="coerce").dropna()


_TOLD: set[str] = set()


def shortly(said: object) -> object:
    """What is printed of a manifest: in the first days of January a thousand stocks have another number of shares than the register."""
    if isinstance(said, dict):
        return {k: shortly(v) for k, v in said.items()}
    return {"how many": len(said), "the first of them": said[:20]} if isinstance(said, list) and len(said) > 40 else said


def few(names: Sequence[str], most: int = 20) -> str:
    return ", ".join(list(names)[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def refused_by(host: str, code: object) -> None:
    """One line for a host that refused, for the command that runs this one: it leaves that host alone until the next morning. Said at once, so that it stands there however the program ends."""
    if host not in _TOLD:
        _TOLD.add(host)
        print(f"REFUSED BY {host}: {code}", flush=True)


def _pass_on(lines: Iterator[str], to: TextIO, script: str) -> None:
    for line in lines:
        if said := re.fullmatch(r"REFUSED BY (\S+): (\S+)", line.strip()):
            refused_by(*said.groups())
            continue
        to.write(line)
        to.flush()
        if code := IN_A_MESSAGE.search(line):
            where = re.search(r"https?://[^\s/]+", line)
            refused_by(urlparse(where[0]).netloc if where else ASKED_BY.get(script, script), code[1])


def present(src: Sources, script: str, *args, allowed: Sequence[int] = (0,)) -> None:
    """A command of the program that makes the flow tables and the minute statistics, in its own checkout."""
    env = {**os.environ, "PYTHONPATH": f"{src.present / 'src'}:{src.present}"}
    with subprocess.Popen([sys.executable, str(src.present / "scripts" / script), *map(str, args)], env=env, cwd=src.present, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace") as done:
        beside = threading.Thread(target=_pass_on, args=(done.stderr, sys.stderr, script))
        beside.start()
        _pass_on(done.stdout, sys.stdout, script)
        beside.join()
    if done.returncode not in allowed:
        raise Refused(f"{script} {args[0]} ended with {done.returncode}")


def reason(raw: Raw, day: pd.Timestamp) -> list[str]:
    return [] if day <= END else ["--allow-quarantined", f"the owner's decision of {raw.decision.get('decided_on')} that the hybrid may be given days up to {raw.decision.get('up_to')}"]


def base_flows(folder: Folder, src: Sources, to: pd.Timestamp, workers: int) -> None:
    """Registered rows that became public after the end (the margin of its last session), and behind them those of the answers since."""
    raw, end = folder.raw, folder.raw.end
    begin = src.flows_from or str((end + pd.offsets.MonthBegin(1)).date())
    work = folder.at / "_flows"
    with folder.timed("flows"):
        present(src, "u0_flow_tables.py", "build", "--start", begin, "--end", to.date(), "--raw", src.flow_answers, "--calendar", raw.calendar, "--out", work, *reason(raw, to))
        for name in FLOWS:
            built = pd.read_parquet(work / f"{name}.parquet")
            own = pd.read_parquet(folder.source(raw.path(name))) if end == END else built.iloc[:0]
            keys = TABLES[name].keys
            there = later.after(own, "available_at", end, to)
            rows, had = later.without(later.after(built, "available_at", end, to), own, keys)
            whole = together(there, rows)
            lacks, checked = unpublished(name, built, raw.sessions[(raw.sessions > end) & (raw.sessions <= to)], to), None
            if name == "margin" and len(built):
                checked = min(begun(built.loc[built["trade_date"] > to - later.LOOK_BACK, "retrieved_at"]), end_of(to))
            lost = [str(d.date()) for d in pd.date_range(end + pd.Timedelta(days=1), pd.Timestamp(begin) - pd.Timedelta(days=1))] if name == "holders" else []
            folder.add(name, whole, end_of(to), lacks=lacks, checked=checked,
                       of_the_registered_file=len(there), in_both=had, days_nobody_asked_for=lost)
    shutil.rmtree(work)


def unpublished(name: str, built: pd.DataFrame, asked: pd.DatetimeIndex, to: pd.Timestamp) -> list[pd.Timestamp]:
    """Of the answers behind a base: which of its last sessions had not been published when they were read. The first evening reads them all again and says it better."""
    if name not in tables.EVENT_FIELDS or not len(built) or not len(asked):
        return []
    read = begun(pd.Series([built["retrieved_at"].max()]))
    if name == "holders":
        return [asked[-1]] if not built["vendor_entry"].max() >= asked[-1] else []
    return later.not_published(name, built.groupby(["trade_date", built["symbol"].str[-2:]]).size(), read, asked)


def base_minutes(folder: Folder, src: Sources, to: pd.Timestamp, workers: int) -> None:
    raw, end, parts, held, lost = folder.raw, folder.raw.end, [], [], []
    daily = [Path(f["path"]) for f in folder.more["panel"]["files"]]
    with folder.timed("intraday"):
        begin = raw.sessions[raw.sessions > end][0]
        for n, (source, place, last) in enumerate(src.minutes):
            until = to if last is None else min(to, pd.Timestamp(last))
            if begin > until:
                continue
            raws = sorted((raw.data / place).iterdir()) if source == "capture" else [raw.data / place]
            work = folder.at / f"_minutes_{n}"
            present(src, "u0_minute_bars.py", "days", "--source", source, *(x for r in raws for x in ("--raw", r)), "--data", raw.data, *(x for d in daily for x in ("--daily", d)), "--start", begin.date(), "--end", until.date(), "--workers", workers,
                    "--out", work, *reason(raw, to), allowed=(0, 4))
            said = json.loads((work / "intraday_manifest.json").read_text())["extra"]["range"]
            parts.append(pd.read_parquet(work / "intraday.parquet"))
            lost += said["missing"]
            held.append({"source": source, "from": str(begin.date()), "to": str(until.date()), "rows": len(parts[-1]), "missing sessions": said["missing"]})
            shutil.rmtree(work)
            begin = raw.sessions[raw.sessions > until][0]
        rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        reached = to if not lost or max(lost) != str(to.date()) else raw.sessions[raw.sessions < pd.Timestamp(min(lost))][-1]
        folder.add("intraday", rows, end_of(reached), parts=held, missing_sessions=lost)


def cmd_base(args) -> int:
    to, raw = pd.Timestamp(args.to), raw_tables(args)
    may_read(to, raw.decision)
    if to not in raw.sessions or to < raw.end:
        raise Refused(f"{to.date()} is no session after {raw.end.date()}")
    if to == raw.end:                                        # nothing goes on yet: the folder that the first evening stands on
        with new_folder(args.out) as work:
            folder = Folder(work, raw)
            for name in TABLES:
                folder.add(name, None, end_of(to))
            add_ex_days(folder, None, end_of(to))
            finish(folder, args.out, to, "base", **add_again(folder, later.nothing_open(), to), **add_gone(folder, NO_ROWS_GONE))
        return 0
    src = Sources.newest(raw.data, **{k: getattr(args, k) for k in ("forward", "shares", "industry", "reports", "lists", "delistings", "present", "flow_answers", "flows_from")})
    left = set(args.without)
    with new_folder(args.out) as work:
        folder = Folder(work, raw)
        join = base_prices(folder, src, to)
        counts, unknown = states_not_known(pd.read_parquet(work / "panel.parquet", columns=["symbol", "trade_date", "st_status", "suspension_status", "limit_up_status", "limit_down_status", "gap_classification", "delisting_writeoff"]))
        lacking = counts["risk warning"] > STATES_AT_THE_END * counts["stocks"]
        if to not in counts.index or lacking[to]:
            known = lacking.index[~lacking]
            raise Refused(f"nobody knows on {to.date()} which stocks carry a risk warning ({int(counts['risk warning'].get(to, 0))} of {int(counts['stocks'].get(to, 0))} A shares of Shanghai and Shenzhen): a base can go on to "
                          f"{known[-1].date() if len(known) else 'no session'}, and the sessions after it are made with `day`, one by one, from the closing captures")
        base_histories(folder, src, to)
        base_rests(folder, src, to, args.workers)
        base_turnovers(folder, to)
        base_master(folder, src, to)
        same_dividends(replace(raw, more=read_more(folder.more)), to)
        for names, make in ((FLOWS, base_flows), (("intraday",), base_minutes)):
            if left & set(names) or src.present is None:
                for name in names:
                    folder.add(name, None, end_of(raw.end), reason="left out" if left & set(names) else "no --present: nobody made it")
            else:
                make(folder, src, to, args.workers)
        ex_days = together(pages_not_joined(folder, to), folder.ex_days).drop_duplicates(["symbol", "ex_date"]).reset_index(drop=True)
        add_ex_days(folder, ex_days, end_of(to))
        manifest = finish(folder, args.out, to, "base", **{"certified rows before": str(join.date())}, **unknown, **add_again(folder, later.asked_again(ex_days, folder.open, [], [], to), to), **add_gone(folder, NO_ROWS_GONE))
    print(json.dumps({**{k: shortly(manifest[k]) for k in ("the evening's program refuses", "behind", "size disputed", "steps without terms", "asked again on the next evening", "seconds", "peak memory in MB") if k in manifest}}, indent=1, ensure_ascii=False))
    return 4 if manifest["the evening's program refuses"] or manifest["behind"] else 0


def raw_tables(args) -> Raw:
    """The registered files. A pretended end proves the program where the answer is known, and only there."""
    end = pd.Timestamp(args.pretended_end) if getattr(args, "pretended_end", None) else END
    day = pd.Timestamp(getattr(args, "to", None) or getattr(args, "day", None) or end)
    if end != END and (end > END or day > END):
        raise Refused("a pretended end goes with days of the study only")
    return Raw(args.data, args.flows or args.data / "u0/flows/v1", args.calendar or args.data / "u0/pit/trading_calendar.parquet", json.loads(DECISION.read_text(encoding="utf-8")), {}, end)


# -- day ----------------------------------------------------------------------------------------------------

class Careful(HttpClient):
    """One question a second and host, no answer from another host, none without an end, and no host is asked any more after its first refusal or the second failure in a row;
    one of ``SLOW_ANSWERS`` has more time, and is asked a third time when it gave no answer at all. ``asked``: the questions by host."""

    def __init__(self, asked: dict[str, int], timeout: float = 30, max_bytes: int = MAX_PAGE_BYTES, handshakes: int = 2) -> None:
        super().__init__(timeout=timeout, max_attempts=1, follow_redirects=False, max_bytes=max_bytes)
        self.asked, self.handshakes, self.ended, self.usual = asked, handshakes, {}, timeout

    def _request(self, method: str, url: str, **how) -> FetchOutcome:
        host, n = urlparse(url).netloc, 0
        HOST_MIN_INTERVAL[host] = max(HOST_MIN_INTERVAL.get(host, 0.0), PAUSE)
        self.timeout = SLOW_ANSWERS.get(host, self.usual)
        while host not in self.ended:
            time.sleep(0 if not n else BEFORE_THE_THIRD if n == 2 and host in SLOW_ANSWERS else AFTER_A_FAILURE)
            self.asked[host], n = self.asked.get(host, 0) + 1, n + 1
            answer = super()._request(method, url, **how)
            if answer.status_code in REFUSALS:
                refused_by(host, answer.status_code)
            if answer.ok:
                return answer
            most = self.handshakes if "SSLError" in (answer.error or "") else 3 if host in SLOW_ANSWERS and answer.status_code is None else 2
            if answer.status_code in REFUSALS or n >= most:
                self.ended[host] = f"{host} is not asked any more after {answer.error}"
        return FetchOutcome(False, url, RETRY_RATE_LIMITED, error=self.ended[host])


class Vendor:
    """Who is asked on an evening. ``asked``: how many questions went to which host."""

    def __init__(self) -> None:
        self.asked: dict[str, int] = {}

    def now(self, day: pd.Timestamp) -> pd.Timestamp:
        """The time in China that a fetch which begins now answers for."""
        return pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None).floor("s")

    def count(self, host: str, n: int = 1) -> None:
        self.asked[host] = self.asked.get(host, 0) + n

    def shares_since(self) -> pd.Timestamp:
        """The first effective day of the entries that ``shares`` asks for. Older ones stand in the last whole reading."""
        return pd.Timestamp(pd.Timestamp.now().year - 1, 1, 1)


class Network(Vendor):
    def __init__(self) -> None:
        super().__init__()
        self.client = Careful(self.asked)
        self.sina = SinaSource(self.client)

    def pages(self, kind: str, symbols: Sequence[str]) -> tuple[pd.DataFrame, dict[str, str]]:
        """(the factor or dividend pages of some stocks, why a stock has none); the endpoint of u0_pit_intervals.py. Two pages in a row that cannot be read end the reading: a host may refuse with a page of words."""
        ask, parts, none, unread = getattr(self.sina, kind), [], {}, 0
        for n, symbol in enumerate(symbols):
            if unread == 2:
                none |= dict.fromkeys(symbols[n:], f"not read: nobody asked after two pages in a row that could not be read, the last of {symbols[n - 1]}")
                break
            answer = ask(symbol)
            declared = (answer.metadata or {}).get("total_declared")
            if answer.rows and isinstance(declared, int) and declared > answer.rows:
                none[symbol] = f"not read: {answer.rows} of the {declared} rows that the page declares"
            elif answer.rows:
                parts.append(answer.frame)
            else:
                none[symbol] = "an empty page" if answer.retry_class == RETRY_EMPTY else f"not read: {answer.error}"
            unread = unread + 1 if none.get(symbol, "").startswith("not read") else 0
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(), none

    def bars(self, symbols: Sequence[str], day: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, str]]:
        """(the daily bars of some stocks from the second source, why a stock has none). One question for a stock; the quota is shared with the program that extends the panel, and its lock says who has it."""
        parts, none = [], {}
        with (DATA / "u0/bars/tickflow_quota.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                owner = extend.quota_owner_running() or (extend.in_reserved_window(dt.datetime.now(extend.JST)) and "the morning run")
            except BlockingIOError:
                owner = "the program that extends the panel"
            if owner:
                return pd.DataFrame(), dict.fromkeys(symbols, f"not read: {owner} has the quota of the source")
            source = TickFlowSource(max_retries=0)
            for n, symbol in enumerate(symbols):
                for again in (False, True):                                                                                # the second failure in a row ends it, as the first refusal does
                    time.sleep(SECOND_PAUSE if n or again else 0)
                    answer = source.daily_bars(symbol, day - pd.Timedelta(days=3), day)                                           # its bounds are midnights of another zone
                    self.count("tickflow")
                    if (code := (getattr(answer, "metadata", None) or {}).get("status_code")) in REFUSALS:
                        refused_by(urlparse(getattr(getattr(source, "client", None), "base_url", None) or TICKFLOW).netloc, code)
                    failed = not answer.rows and answer.retry_class != RETRY_EMPTY
                    if not failed or code in REFUSALS or answer.retry_class in (RETRY_RATE_LIMITED, RETRY_ENTITLEMENT):
                        break
                if failed:
                    none |= dict.fromkeys(symbols[n:], f"not read: the source is not asked any more after {answer.error}")
                    break
                rows = answer.frame[answer.frame["trade_date"].eq(day) & answer.frame["volume"].gt(0)] if answer.rows else answer.frame
                if len(rows):
                    parts.append(rows)
                else:
                    none[symbol] = "no bar of the day"
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(), none

    def shares(self, symbols: Sequence[str]) -> pd.DataFrame:
        parts = []
        for n in range(0, len(symbols), AT_ONCE):
            names = ",".join(f'"{s}"' for s in symbols[n:n + AT_ONCE])
            where = f'(SECURITY_TYPE_CODE="{share_capital.A_SHARE_TYPE}")(SECUCODE in ({names}))(END_DATE>=\'{self.shares_since().date()}\')'
            parts.append(share_capital.normalise(fetch_rows(self.client, share_capital.REPORT, share_capital._FIELDS, where, ("SECUCODE", "END_DATE"), empty_ok=True), utc_now()))
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=share_capital.COLUMNS)


class Stored(Vendor):
    """Answers that were stored: a later reading of the same pages, cut by the program at the evening. For proofs."""

    def __init__(self, pit: Path, shares: Path, silent: Sequence[str] = (), withheld: Sequence[pd.Timestamp] = ()) -> None:
        """``silent``: stocks without a page; ``withheld``: days of which the factor pages do not show a step yet."""
        super().__init__()
        self.pit, self.share_table, self.silent, self.withheld = pit, shares, set(silent), list(withheld)

    def now(self, day: pd.Timestamp) -> pd.Timestamp:
        """They were asked for earlier days, and answer for no later one than that of ``day`` and of their own reading."""
        read = [pd.read_parquet(self.pit / f"{name}.parquet", columns=["retrieved_at"])["retrieved_at"] for name in ("adjust_factors", "corporate_actions")]
        return min(begun(pd.concat(read)), end_of(day))

    def pages(self, kind: str, symbols: Sequence[str]) -> tuple[pd.DataFrame, dict[str, str]]:
        name = "adjust_factors" if kind == "adjust_factors" else "corporate_actions"
        rows = pd.read_parquet(self.pit / f"{name}.parquet", filters=[("symbol", "in", [s for s in symbols if s not in self.silent] or [""])])
        self.count(f"stored {name}", len(symbols))
        if kind == "adjust_factors":
            rows = rows[~rows["effective_date"].isin(self.withheld) | rows["effective_date"].eq(rows.groupby("symbol")["effective_date"].transform("min"))].reset_index(drop=True)
        return rows, {s: "an empty page" for s in sorted(set(symbols) - set(rows["symbol"]))}

    def bars(self, symbols: Sequence[str], day: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, str]]:
        path = self.pit / "second_bars.parquet"
        rows = pd.read_parquet(path, filters=[("symbol", "in", list(symbols) or [""]), ("trade_date", "==", day)]) if path.exists() else pd.DataFrame(columns=["symbol"])
        self.count("stored second bars", len(symbols))
        return rows, {s: "no bar of the day" if path.exists() else f"nobody asked: {self.pit.name} holds no bars" for s in sorted(set(symbols) - set(rows["symbol"]))}

    def shares(self, symbols: Sequence[str]) -> pd.DataFrame:
        self.count("stored shares", -(-len(symbols) // AT_ONCE))
        return pd.read_parquet(self.share_table, filters=[("symbol", "in", list(symbols) or [""])])


def together(*parts: pd.DataFrame) -> pd.DataFrame:
    """The rows of some frames with the same columns; an empty one among them changes no type."""
    return pd.concat([x for x in parts if len(x)] or [parts[0]], ignore_index=True)


def of_these(lost: pd.DataFrame, table: str, symbols: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(the rows of a table that are gone, of some stocks; those of all others)."""
    mine = lost[lost["table"].eq(table)].drop(columns="table")
    read = mine["name"].str.split(" ").str[0].isin(list(symbols))
    return mine[read], mine[~read]


def whole_pages(vendor: Vendor, kind: str, symbols: Sequence[str], stored: pd.DataFrame, when: str, day: pd.Timestamp, lost: pd.DataFrame, recorded: dict[str, set[str]]) -> tuple[later.Reading, dict[str, str]]:
    """(the pages of some stocks, why a stock has none). Complete when every page was read and has the vendor's rows of the last 70 days that were stored before."""
    first, none = vendor.pages(kind, symbols)
    read = [s for s in symbols if not none.get(s, "").startswith("not read")]
    known = stored[stored["symbol"].isin(read) & ~stored["source"].isin([later.EXCHANGE, later.ERRATA, later.NOTICES])]

    def again(gone: list[str]) -> pd.DataFrame:
        names = sorted({x.split(" ")[0] for x in gone})
        pages, left = vendor.pages(kind, names)
        for s in names:
            none.pop(s, None)
        none.update(left)
        parts = [x for x in (first[~first["symbol"].isin(names)] if len(first) else first, pages) if len(x)]
        return pd.concat(parts, ignore_index=True) if parts else stored.iloc[:0]

    reading = later.read_twice(first if len(first) else stored.iloc[:0], again, known, ["symbol", when], when, day, *of_these(lost, kind, read), recorded[kind], ahead=kind == "dividends")
    unread, twice = {s: why for s, why in none.items() if why.startswith("not read")}, ()
    if kind == "dividends":                       # the evening's program refuses a table with the same row twice, and no later evening could stand on it
        same = reading.frame.duplicated([c for c in reading.frame if c not in ("retrieved_at", "source_endpoint")])
        reading, twice = replace(reading, frame=reading.frame[~same]), tuple(sorted({f"{s} {d.date()}" for s, d in zip(reading.frame.loc[same, "symbol"], reading.frame.loc[same, when])}))
    return replace(reading, twice=twice, whole=not unread, why="; ".join(x for x in (f"{len(unread)} pages were not read, {sorted(unread)}" if unread else "", reading.why) if x)), none


def some_shares(vendor: Vendor, symbols: Sequence[str], stored: pd.DataFrame, day: pd.Timestamp, lost: pd.DataFrame, recorded: Collection[str] = ()) -> later.Reading:
    """The share register's rows of some stocks."""
    def ask(names: Sequence[str]) -> pd.DataFrame:
        rows = vendor.shares(names)
        return rows if len(rows) else stored.iloc[:0]

    try:
        return later.read_twice(ask(symbols), lambda gone: ask(symbols), stored[stored["symbol"].isin(symbols)], TABLES["shares"].keys, "effective_date", day, *of_these(lost, "shares", symbols), recorded)
    except DatacenterError as no:
        return later.Reading(stored.iloc[:0], f"{few(symbols)} not read: {no}", lost=lost.loc[lost["table"].eq("shares"), list(later.nothing_lost())])


def public(raw: Raw, name: str, day: pd.Timestamp) -> pd.DataFrame:
    """Every row of a table that was there on the evening of ``day``. Some tables keep their times as text."""
    may_read(day, raw.decision)
    whole = pd.read_parquet(raw.path(name))
    return pd.concat([x for x in (whole[later.moments(whole[TABLES[name].when]) <= raw.until(day)], *raw.later(name, day)) if len(x)] or [whole.iloc[:0]], ignore_index=True)


def session_rows(raw: Raw, name: str, day: pd.Timestamp) -> pd.DataFrame:
    """The rows of one session from the registered file or from those that go on with it."""
    may_read(day, raw.decision)
    at = [("trade_date", "==", day)]
    return pd.read_parquet(raw.path(name), filters=at) if day <= raw.end else pd.concat([x for p in raw.rest(name) if len(x := pd.read_parquet(p, filters=at))], ignore_index=True)


def as_bars(rows: pl.LazyFrame | pl.DataFrame) -> pl.LazyFrame:
    """Daily bars with one set of types, whichever file they come from."""
    return rows.lazy().select(pl.col("symbol").cast(pl.String), pl.col("trade_date").cast(pl.Datetime("ns")), *(pl.col(c).cast(pl.Float64) for c in BARS[2:8]), *(pl.col(c).cast(pl.String) for c in BARS[8:]))


def history(raw: Raw, until: pd.Timestamp) -> pl.LazyFrame:
    parts = [pl.scan_parquet(raw.path("bars")).filter(pl.col("trade_date") <= min(raw.end, until)), *(pl.scan_parquet(p).filter(pl.col("trade_date") <= until) for p in (raw.rest("bars") if until > raw.end else []))]
    return pl.concat([as_bars(p) for p in parts])


def with_second_source(bars: pd.DataFrame, evidence: pd.DataFrame, stocks: pd.DataFrame, vendor: Vendor, day: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """(the bars of the capture and behind them those of the stocks that it does not have, what was found). A stock that the capture calls halted has no bar and is not missing."""
    alive = stocks["listing_date"].le(day) & ~stocks["delisting_date"].le(day)
    lacking = sorted(set(stocks.loc[alive, "symbol"]) - set(evidence["symbol"]))
    if len(lacking) > SECOND_MOST:
        raise Refused(f"the closing capture of {day.date()} lacks {len(lacking)} stocks: that is no capture, and the second source cannot be asked for so many")
    found, none = vendor.bars(lacking, day) if lacking else (pd.DataFrame(), {})
    first = bars.assign(serving_provider=PRICE_SOURCES[0], available_at=later.moments(bars["available_at"]).dt.strftime("%Y-%m-%d %H:%M:%S"))
    said = {"order": list(PRICE_SOURCES), "not in the capture": lacking, "from the second": sorted(found["symbol"]) if len(found) else [], "in no source": none}
    if not len(found):
        return first, said
    read = pd.to_datetime(found["retrieved_at"], utc=True, format="ISO8601").dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d %H:%M:%S")
    return pd.concat([first, found.assign(serving_provider=PRICE_SOURCES[1], available_at=read).reindex(columns=list(first))], ignore_index=True), said


def evening_panel(before: later.Before, bars: pl.LazyFrame, evidence: pd.DataFrame, records: pd.DataFrame, known: pd.Series, day: pd.Timestamp,
                  sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    """(the panel rows of ``day``, what the checks say), by the functions that made the forward panel. ``bars``: everything up to ``day``, the evening's own included."""
    stocks, learned_late = later.leaving_days(before.master, before.rows, before.session, day)
    rows = gold.fill_measured_turnover(extend.rows_since(bars, stocks, day, day), pd.DataFrame({"symbol": pd.Series(dtype=object), "trade_date": pd.Series(dtype="datetime64[ns]"), "amount": pd.Series(dtype=float), "source": pd.Series(dtype=object)}))
    states = later.states_of_tonight(evidence, day)
    # also the sessions before it: an ex-day during a halt was credited on its own day, not again on the first day of trading
    gaps = classify_session_gaps(find_session_gaps(rows, sessions[sessions <= day]), suspension_intervals=states["halts"], snapshot_dates=[day])
    gaps = gaps[~(gaps["trade_date"] > gaps["symbol"].map(stocks.set_index("symbol")["delisting_date"]))]
    inputs = gold.Inputs(panel=rows, master=stocks, start=str(day.date()), end=str(day.date()), factors=before.factors, corporate_actions=records, session_gaps=gaps, suspension=states["halts"],
                         st=states["st"], st_complete=frozenset(), delisting_periods=states["delisting_periods"], limit_exceptions=LIMIT_EXCEPTIONS, limits_inside_band=("BSE",),
                         unknown_reference=pd.DataFrame({"symbol": pd.Series(dtype=object), "trade_date": pd.Series(dtype="datetime64[ns]")}))
    columns = [*gold.EXECUTION_INPUT_COLUMNS, "available_at"]
    panel, _ = gold.execution_frame(pd.concat([gold.masked_block(block, inputs)[columns] for block in gold.symbol_blocks(rows)], ignore_index=True), inputs)
    panel = forward.exclude_unknown_adjustment(panel, known)
    expected = forward.expected_rows(stocks, pd.DatetimeIndex([before.session, day]))
    missing = forward.missing_evidence(panel, expected[expected["trade_date"].eq(day)], stocks.set_index("symbol")["delisting_date"], known, records)
    counts, differences = forward.against_exchange(pd.concat([before.rows, panel], ignore_index=True), evidence, day, before.session)
    return panel, {"delisting learned late": learned_late, "delisting_writeoff": sorted(panel.loc[panel["delisting_writeoff"], "symbol"]),
                   "missing": {str(what): sorted(r["symbol"])[:40] for what, r in missing.groupby("what")}, "against the exchange": counts,
                   "differences": [f"{r.symbol} {r.check}: {r.ours} here, {r.published} published" for r in differences.itertuples()][:60], "number of differences": len(differences)}


def tonight(before: later.Before, past: pl.LazyFrame, bars: pd.DataFrame, evidence: pd.DataFrame, vendor: Vendor, day: pd.Timestamp, sessions: pd.DatetimeIndex, wrong: pd.DataFrame, asked_at: pd.Timestamp,
            since_then: Callable[[pd.Timestamp, list[str]], pd.DataFrame], settled: pd.DataFrame, recorded: dict[str, set[str]]) -> dict:
    """Panel rows, factor steps and dividends of an evening from the closing capture, and the pages of the stocks with an ex-day; also what it changes in the rows of earlier evenings.

    ``wrong``: the errata up to ``day``; ``asked_at``: when the questions begin; ``since_then``: the stored panel rows of some stocks from a day on;
    ``settled``: every ex-day of the errata; ``recorded``: of ``recorded_gone``.
    """
    others = sorted(set(bars["symbol"]) - set(evidence["symbol"]))
    names = [*evidence["symbol"], *others]
    closes = past.filter(pl.col("symbol").is_in(names), pl.col("volume") > 0).sort("trade_date").group_by("symbol").agg(pl.col("trade_date", "close").last()).collect().to_pandas()
    pair = later.references(later.last_prices(closes, before), evidence, others)
    why = later.to_ask(pair, before.dividends, before.again, before.session, day, sessions)
    why["the errata name an ex-day"] = sorted(set(not_used_yet(wrong, before.factors)["symbol"]) & set(names))
    why["rows of it were gone"] = sorted(set(before.lost.loc[before.lost["table"].isin(["adjust_factors", "dividends"]), "name"].str.split(" ").str[0]) & set(names))
    asked = sorted(set().union(*why.values()))
    (pages, no_factors), (table, no_records) = (whole_pages(vendor, kind, asked, stored, when, day, before.lost, recorded) for kind, stored, when in (("adjust_factors", before.factors, "effective_date"), ("dividends", before.dividends, "ex_date")))
    factors, records = (x.frame if len(x.frame) else stored.iloc[:0] for x, stored in ((pages, before.factors), (table, before.dividends)))
    window = records[(records["ex_date"] > before.session) & (records["ex_date"] <= day)]
    unread_table = before.dividends[before.dividends["symbol"].isin([s for s, x in no_records.items() if x.startswith("not read")])]
    announced = unread_table[(unread_table["ex_date"] > before.session) & (unread_table["ex_date"] <= day)]
    new = together(window, announced)
    given = together(errata_factors(wrong[wrong["symbol"].isin(asked)]), notices_tonight(no_factors, past, before.session, day))
    captured = f"{later.moments(evidence['available_at']).min():%Y-%m-%dT%H:%M:%S}+08:00"
    incomplete = table.why or ("it was read before 22:00" if asked_at < day + later.LATEST else "")
    made = later.steps_of_tonight(before, factors, {s: x for s, x in no_factors.items() if x.startswith("not read")}, given, pair, asked, together(records, unread_table), incomplete, day, sessions, captured, in_china(asked_at), settled)

    # the terms of an ex-day that is not settled may have come or changed since: where the vendor's set of rows is another one, all of it counts. An empty set only when two readings say so
    keys, read = ["symbol", "ex_date"], [s for s in asked if not no_records.get(s, "").startswith("not read")]
    open_days = before.again.loc[before.again["ex_date"].notna() & before.again["symbol"].isin(read), keys].drop_duplicates()
    changed = later.other_rows(before.dividends, records[records["ex_date"] <= before.session], open_days, keys, DIVIDENDS)
    changed = changed[changed["there"] | (not table.why)][keys]
    late = records.merge(changed, on=keys)
    missing = not_used_yet(wrong, before.factors)
    late = together(late, later.without(errata_dividends(missing, list(before.dividends)), together(before.dividends, new), keys)[0])
    changed = pd.concat([changed, late[keys]], ignore_index=True).drop_duplicates()
    gone = before.dividends.merge(changed, on=keys)[keys].drop_duplicates()
    dividends = together(later.without(before.dividends[before.dividends["ex_date"] <= before.session], gone, keys)[0], late, new)
    stale = before.factors[before.factors["effective_date"] >= before.factors["symbol"].map(pd.Series(made.since, dtype="datetime64[ns]"))][["symbol", "effective_date"]]
    now = replace(before, factors=together(later.without(before.factors, stale, list(stale))[0], made.factors), dividends=dividends)

    # the rows since a step that is another one now, or since the day of terms that came or changed behind a step
    stepped = pd.MultiIndex.from_frame(now.factors[["symbol", "effective_date"]])
    came = changed[pd.MultiIndex.from_frame(changed).isin(stepped)].groupby("symbol")["ex_date"].min()
    redo = {s: min(x for x in (made.since.get(s), came.get(s)) if x is not None) for s in sorted({*made.since, *came.index})}
    again = before.rows.iloc[:0]
    if redo:
        first = sessions[sessions < min(redo.values())][-1]
        again = made_again(since_then(first, sorted(redo)), redo, past, before.master, now.factors, dividends, made.known, sessions)
        last = again[again["trade_date"].eq(before.session)]
        now = replace(now, rows=together(before.rows[~before.rows["symbol"].isin(last["symbol"])], last))
    valued = dividends[dividends["ex_date"].gt(before.session) & dividends[DIVIDENDS].fillna(0.0).gt(0).any(axis=1)]
    panel, checks = evening_panel(now, pl.concat([past, as_bars(pl.from_pandas(bars[BARS]))]), evidence, valued, made.known, day, sessions)
    return {"panel": panel, "again": again, "steps": made.factors, "stale steps": stale, "dividends": together(new, late), "stale dividends": gone, "now": now, "ex_days": made.ex_days, "open": made.open, "published": later.published_during_a_halt(before.published, evidence, bars), "bars": bars, "said": {
        "ex-days": {"asked because": {k: len(v) for k, v in why.items()}, "asked": len(asked), "steps": int(made.factors["effective_date"].eq(day).sum()), "from notices or errata": sorted(set(made.factors.loc[made.factors["source"].isin([later.NOTICES, later.ERRATA]), "symbol"])),
                    "no factor page": no_factors, "no dividend page": no_records, **made.said, "rows of earlier evenings made again": {s: str(d.date()) for s, d in redo.items()},
                    "replaced": {"steps": replaced_steps(before.factors, now.factors, made.since, before.session), "terms": replaced_terms(before.dividends, dividends, changed)},
                    "the previous close is not the exchange's": [x for x in checks["differences"] if " previous_close: " in x]}, "checks": checks}, "readings": {"adjust_factors": pages, "dividends": table}}


def replaced_steps(was: pd.DataFrame, now: pd.DataFrame, since: dict[str, pd.Timestamp], previous: pd.Timestamp) -> dict[str, dict]:
    """By stock and ex-day up to ``previous``, the step that stood in the files of earlier evenings and the one that takes its place, each with the source of its row."""
    out = {}
    for s, first in since.items():
        own = [f[f["symbol"].eq(s)].drop_duplicates("effective_date", keep="last") for f in (was, now)]
        steps, origin = [later.steps_in(f) for f in own], [f.set_index("effective_date")["source"] for f in own]
        for d in sorted(d for d in {*steps[0].index, *steps[1].index} if first <= d <= previous):
            (a, b), (x, y) = ((one.get(d) for one in pair) for pair in (steps, origin))
            if x != y or not np.isclose(a, b, rtol=1e-9, atol=0):
                out[f"{s} {d.date()}"] = {"was": None if a is None else round(float(a), 6), "now": None if b is None else round(float(b), 6), "source was": x, "source now": y}
    return out


def replaced_terms(was: pd.DataFrame, now: pd.DataFrame, days: pd.DataFrame) -> dict[str, dict]:
    """By stock and ex-day, cash, new shares and rights per share as they stood and as they stand now."""
    def of(frame: pd.DataFrame, s: str, d: pd.Timestamp) -> list:
        return [[None if pd.isna(x) else float(x) for x in row] for row in frame.loc[frame["symbol"].eq(s) & frame["ex_date"].eq(d), DIVIDENDS].to_numpy()]

    return {f"{s} {d.date()}": {"was": of(was, s, d), "now": of(now, s, d)} for s, d in zip(days["symbol"], days["ex_date"])}


def notices_tonight(none: dict[str, str], past: pl.LazyFrame, previous: pd.Timestamp, day: pd.Timestamp) -> pd.DataFrame:
    """Tonight's steps of the stocks that the vendor has no page of, from their own notices (docs/DATA.md names the one there is)."""
    dividends, searched = notice_distributions.load_notice_distributions()
    searched = searched[searched.index.isin(none)]
    dividends = dividends[(dividends["ex_date"] <= day) & (dividends["ex_date"] > max(previous, END)) & dividends["symbol"].isin(searched.index)]
    if not len(dividends):
        return errata_factors(pd.DataFrame(columns=["symbol", "ex_date", "step", "over", "notice", "read"]).astype({"ex_date": "datetime64[ns]"}))
    closes = past.filter(pl.col("symbol").is_in(list(searched.index)), pl.col("trade_date") > previous - pd.Timedelta(days=gold.LIMIT_LOOKBACK_DAYS), pl.col("volume") > 0).select("symbol", "trade_date", "close").collect().to_pandas()
    own = notice_distributions.factor_pages(dividends, searched, closes)
    own = own[own["hfq_factor"].ne(1.0)].rename(columns={"hfq_factor": "step"})
    return own.assign(adjustment_method="hfq", source=later.NOTICES, source_endpoint=notice_distributions.TABLE.name, available_at=own["effective_date"].dt.strftime("%Y-%m-%d"), quality_status="OK")


def capture_files(args, day: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The published closing capture of the session, its volumes counted as in the daily bars."""
    if args.capture:
        bars, evidence = (pd.read_parquet(args.capture / name) for name in ("daily_bars.parquet", "security_evidence.parquet"))
        return bars, evidence, {str(args.capture / n): hash_file(args.capture / n) for n in ("daily_bars.parquet", "security_evidence.parquet")}
    import u0_eod_snapshot as captures

    try:
        bars, evidence = captures.load_published(day)
    except (SystemExit, OSError) as no:
        raise Refused(f"no closing capture of {day.date()} ({no}): the chain of evenings ends before it. Only a new `base --to` a later session goes on, and it reaches as far as the stored answers do") from no
    return align_to_tickflow(bars, hours_counted(captures)), evidence, {f"capture of {day.date()}": captures.published_hash(day)}


def hours_counted(captures) -> dict[str, str]:
    """By board whether the daily bars count the trades after the close: as the last reconciled session showed it."""
    entries, damaged = captures._ledger()
    good = [e for e in entries if e.get("passed") and e.get("convention")]
    if damaged or not good:
        raise Refused("no reconciled capture says how the daily bars count the trades after the close")
    return good[-1]["convention"]


def cmd_day(args, vendor: Vendor | None = None) -> int:
    day = pd.Timestamp(args.day)
    on = json.loads((args.on / "manifest.json").read_text(encoding="utf-8"))
    args.pretended_end = on["end of the registered files"] if on["end of the registered files"] != str(END.date()) else None
    raw = raw_tables(args)
    may_read(day, raw.decision)
    named = json.loads((args.on / "more.json").read_text(encoding="utf-8"))
    previous = pd.Timestamp(on["day"])
    if day not in raw.sessions or raw.sessions[raw.sessions < day][-1] != previous:
        raise Refused(f"{args.on} ends on {previous.date()}, which is not the session before {day.date()}")
    raw = replace(raw, more=read_more(named))
    recorded = recorded_gone(day)
    if wrong := [str(p) for one in raw.more.values() for p, digest in one.files.items() if not p.is_file() or hash_file(p) != digest]:
        raise Refused(f"not the files that {args.on} names: {wrong[:3]}")
    if not on["the next evening can stand on it"]:
        raise Refused(f"{args.on} does not reach its own day: {on['the evening' + chr(39) + 's program refuses']}")
    src = Sources.newest(raw.data, **{k: getattr(args, k) for k in ("shares", "industry", "reports", "lists", "delistings", "present", "flow_answers")}, forward=args.on)
    # a stock is written off on the session after its delisting: what the register said on the morning of the day is enough
    if (register := begun(pd.read_parquet(src.delistings, columns=["retrieved_at"])["retrieved_at"])) < day:
        raise Refused(f"the register of delistings was last read at {in_china(register)}, not on {day.date()}; read it first: scripts/u0_pit_intervals.py delistings --allow-network")
    if vendor is None:
        if not args.allow_network and not args.vendor:
            raise Refused("an evening asks its vendors: --allow-network, or --vendor with stored answers")
        vendor = Network() if args.allow_network else Stored(args.vendor, src.shares, withheld=pd.DatetimeIndex(getattr(args, "withhold", None) or []))
    left = set(args.without)
    with new_folder(args.out) as work:
        folder = Folder(work, raw)
        files = {name: one["files"] for name, one in named.items()}
        folder.more = {name: dict(one) for name, one in named.items()}
        with folder.timed("prices"):
            bars, evidence, origin = capture_files(args, day)
            folder.sources |= origin
            before = later.Before(previous, session_rows(raw, "panel", previous), None, public(raw, "adjust_factors", previous), public(raw, "dividends", previous),
                                  *remembered(args.on, on))
            limit = raw.sessions[raw.sessions > day][0] + TOO_LATE
            bars, evidence = later.night_bars(bars, evidence, day, limit)
            captured = min(later.moments(f["available_at"]).min() for f in (bars, evidence))
            master, rows, unsure = evening_master(raw, src, evidence, day, previous)
            ahead = pd.read_parquet(args.vendor / "corporate_actions.parquet") if args.vendor else pd.read_parquet(newest_dividends(raw.data))
            before = replace(before, master=master, dividends=pd.concat([before.dividends, ahead[(ahead["ex_date"] > previous) & (ahead["ex_date"] <= day)]], ignore_index=True))
            bars, sources = with_second_source(bars, evidence, master, vendor, day)
            doubtful = suspect(bars, evidence)
            if unread := {s: why for s, why in sources["in no source"].items() if why.startswith("not read")}:
                folder.incomplete["bars"] = f"{len(unread)} stocks that the capture lacks, {sorted(unread)}: {next(iter(unread.values()))}"
            asked_at = vendor.now(day)
            errata_files(folder)
            made = tonight(before, history(raw, previous), bars, evidence, vendor, day, raw.sessions, errata(raw.data, raw.end, day), asked_at,
                           lambda first, names: pd.concat([x for p in raw.rest("panel") if len(x := pd.read_parquet(p, filters=[("symbol", "in", names), ("trade_date", ">=", first)]))]), errata_days(raw.data), recorded)
            panel = together(made["panel"], made["again"])
            folder.add("panel", panel, captured, folder.without_rows("panel", files["panel"], made["again"][later.KEYS]), **made["said"], **{OTHER_TERMS: later.other_terms(panel, made["now"].dividends)})
            bar_columns = pq.read_schema(raw.path("bars")).names
            folder.add("bars", made["bars"][bar_columns], captured, files["bars"], sources=sources, suspect=doubtful, without_an_amount=int(made["bars"]["amount"].isna().sum()))
            for name, rows_of_it, stale in (("adjust_factors", made["steps"], made["stale steps"]), ("dividends", made["dividends"], made["stale dividends"])):
                reading = made["readings"][name]
                folder.add(name, rows_of_it, raw.more[name].up_to if reading.why else asked_at, folder.without_rows(name, files[name], stale), **folder.read(name, reading))
                if reading.why and reading.whole:
                    folder.instead[name] = asked_at
            add_ex_days(folder, made["ex_days"], asked_at, made["published"])
            folder.source(src.delistings)
            folder.add("master", rows, captured, [], **unsure, delistings_read=in_china(register), replaces="the file of the evening before: a stock has one row among the files that go on", listed_tonight=sorted(rows.loc[rows["listing_date"].eq(day), "symbol"]))
            same_dividends(replace(raw, more=read_more(folder.more)), day)
            whole = not made["bars"]["amount"].isna().any()
            folder.add("measured_turnover", None, captured if whole and raw.answers_for("measured_turnover") >= previous else raw.more["measured_turnover"].up_to, files["measured_turnover"], why="every bar of the capture has its amount")
        with folder.timed("shares"):
            stocks = {*evidence["symbol"], *made["bars"]["symbol"]}                                # the capture, and who got a bar from the second source
            shares_gone, no_number, asked_for_it = evening_shares(folder, src, files["shares"], evidence, day, vendor, sorted(before.again.loc[before.again["why"].eq(later.OTHER_SHARES), "symbol"]), before.lost, recorded["shares"], stocks)
            gone = master.loc[master["delisting_date"] <= day, "symbol"]
            open_now = add_again(folder, later.asked_again(made["ex_days"], made["open"], sorted(folder.said["shares"]["still different"]), gone, day), day)
            open_now |= add_gone(folder, all_gone(**{name: reading.lost for name, reading in made["readings"].items()}, shares=shares_gone))
        with folder.timed("industry"):
            whole = pd.read_parquet(folder.source(src.industry))
            folder.add("industry", later.industry_after(whole, raw.end, day), begun(whole["retrieved_at"]), [], replaces="the file of the evening before: an interval that ended meanwhile stands in it once",
                       closed_otherwise=later.closed_otherwise(pd.read_parquet(raw.path("industry")), whole, raw.end))
            if (raw_list := src.industry.parent / "_raw" / industry_sw.FILES["history"]).is_file():
                folder.source(raw_list)
            no_industry, held_against = industries_lacking(replace(raw, more=read_more(folder.more)), src.industry, stocks, day)
        with folder.timed("stored filings"):
            evening_filings(folder, src, files, day, args.workers)
        for names, make in ((FLOWS, evening_flows), (("intraday",), evening_minutes)):
            if left & set(names) or src.present is None:
                for name in names:
                    folder.said[name] = {"new rows": 0, "reason": "left out" if left & set(names) else "no --present: nobody made it"}
            else:
                make(folder, src, files, day, args)
        manifest = finish(folder, args.out, day, "day", on=str(args.on), asked=vendor.asked, **{
            LACKING: {"industry": no_industry, "shares": no_number}, f"what '{LACKING}' rests on": {"industry": held_against, "shares": asked_for_it},
            "number of shares still unknown": sorted(folder.said["shares"]["still different"]), "no number of shares in the capture": folder.said["shares"]["no number in the capture"], "suspect": doubtful, **open_now, **states_not_known(made["panel"])[1],
            "too late for a list of its own": f"asked at {in_china(asked_at)}: the folder only carries the evenings after it" if asked_at >= limit else None})
    print(json.dumps({k: shortly(manifest[k]) for k in ("the evening's program refuses", "behind", "not read completely", "too late for a list of its own", LACKING, "number of shares still unknown", "no number of shares in the capture", "size disputed", "steps without terms", "asked again on the next evening", "suspect", "asked", "seconds", "peak memory in MB")}, indent=1, ensure_ascii=False))
    return exit_code(manifest)


def exit_code(manifest: dict) -> int:
    """4 for an evening from which no list can be made as it is, or not a whole one."""
    return 4 if any(manifest[k] for k in ("the evening's program refuses", "behind", "not read completely", "too late for a list of its own")) else 0


def suspect(bars: pd.DataFrame, evidence: pd.DataFrame) -> dict[str, list[str]]:
    """Stocks of which the capture itself says that something does not fit, and those whose close no trade of the day can have made. They are used and named: no later comparison mends a bar."""
    close, near = bars["close"].astype(float), later.MOVED + 1e-9
    limits = evidence.set_index("symbol")[["limit_up", "limit_down"]].astype(float).reindex(bars["symbol"])
    wrong = {"in the bars": bars["quality_status"].eq("SUSPECT"), "close outside low and high": ~close.between(bars["low"] - near, bars["high"] + near),
             "close outside the limits of the day": close.gt(limits["limit_up"].to_numpy() + near) | close.lt(limits["limit_down"].to_numpy() - near)}
    return {**{what: sorted(bars.loc[hit, "symbol"]) for what, hit in wrong.items()}, "in the evidence": sorted(evidence.loc[evidence["quality_status"].eq("SUSPECT"), "symbol"])}


def remembered(place: Path, manifest: dict) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    """Of the evening before: every ex-day that was not simply the vendor's, the exchange's previous closes of the halted stocks, what is asked again, and the rows that are gone."""
    for name in (REMEMBERED, PUBLISHED, AGAIN, GONE):
        if not (place / name).is_file() or hash_file(place / name) != manifest["files"].get(name):
            raise Refused(f"{place / name} is not the file that {place / 'manifest.json'} names")
    return pd.read_parquet(place / REMEMBERED), pd.read_parquet(place / PUBLISHED).set_index("symbol")["prev_close"], pd.read_parquet(place / AGAIN), pd.read_parquet(place / GONE)


def newest_dividends(data: Path) -> Path:
    """The last reading of the whole market: it names ex-days ahead."""
    return sorted((data / "u0").glob("pit_????-??-??*/corporate_actions.parquet"))[-1]


def evening_master(raw: Raw, src: Sources, evidence: pd.DataFrame, day: pd.Timestamp, previous: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(every stock known on the evening, the rows that go on with the registered master, what could not be dated)."""
    registered = pd.read_parquet(raw.path("master"))
    registered = registered[registered["listing_date"] <= raw.end] if raw.end != END else registered
    prior = [pd.read_parquet(p) for p in raw.rest("master")]
    whole = pd.concat([registered, *prior], ignore_index=True).drop_duplicates("symbol", keep="last")
    bare = set(whole.loc[later.without_a_day(whole), "symbol"])
    first = pd.Series(day, index=pd.Index(sorted(set(evidence["symbol"]) - (set(whole["symbol"]) - bare))), dtype="datetime64[ns]")
    if bare:                                                                  # only behind a folder that an earlier version of this program made, or on the evening of its first session
        seen = pd.concat([pd.read_parquet(p, columns=later.KEYS, filters=[("symbol", "in", sorted(bare))]) for p in raw.rest("bars")] or [pd.DataFrame(columns=later.KEYS)])
        first = pd.concat([first, seen.groupby("symbol")["trade_date"].min().astype("datetime64[ns]")]).groupby(level=0).min()
    listed = stock_list(src.lists)
    listed = listed.assign(listing_date=listed["listing_date"].where(listed["listing_date"] <= day))
    nameless = sorted(set(first.index) - set(listed["symbol"]) - bare)
    listed = pd.concat([listed, pd.DataFrame({"symbol": nameless, "name": evidence.set_index("symbol")["security_name"].reindex(nameless).to_numpy(), "listing_date": pd.NaT, "source": later.PROVIDER, "read_at": str(day.date())})], ignore_index=True) if nameless else listed
    rows, unsure = later.master_after(whole, listed, delisting_days(src.delistings), raw.end, day, first)
    if bad := unsure["listed before the end and not in the registered file"]:
        raise Refused(f"stocks of the capture that no table knows, listed long ago: {bad[:5]}")
    bars_without_a_stock(unsure)
    stocks = later.known_stocks(pd.concat([whole, rows], ignore_index=True), day)
    return stocks[stocks["security_type"].eq("A_share")].reset_index(drop=True), rows, unsure


def without_number(table: pd.DataFrame, stocks: Collection[str], day: pd.Timestamp) -> dict[str, set[str]]:
    """For each of the two numbers of shares, the ``stocks`` for which the table has none that may be used on the evening."""
    return {c: set(stocks) - set(later.shares_on(table, day, c).index) for c in ("total_shares", "listed_a_shares")}


def evening_shares(folder: Folder, src: Sources, files: list[dict], evidence: pd.DataFrame, day: pd.Timestamp, vendor: Vendor, again: Sequence[str], lost: pd.DataFrame, recorded: Collection[str],
                   stocks: Collection[str]) -> tuple[pd.DataFrame, list[str], str]:
    """The last whole reading of the register, and since it the stocks for which the closing capture shows another number, or showed one on the evening before (``again``) and none tonight. Where the register now says something else of an entry after the study, that counts.
    One of the ``stocks`` of the day for which the table lacks either of the two numbers is asked for like one that differs, whatever the capture says of it.
    Returns the rows of the register that are gone: those of the evenings before and of the monthly readings are looked for again; and which A shares of Shanghai and Shenzhen lack a number that
    the source has, or may have, because it gave no answer; and what that rests on."""
    raw, keys = folder.raw, list(TABLES["shares"].keys)
    whole, table = pd.read_parquet(folder.source(src.shares)), public(raw, "shares", day)
    registered = later.moments(table["available_at"]) <= raw.end + later.LATEST
    read, before = begun(whole["retrieved_at"]), raw.more["shares"].up_to
    newly = later.without(later.after(whole if read > before else whole.iloc[:0], "available_at", raw.end, day), table[registered], keys)[0]
    held = together(later.without(table, newly, keys)[0], newly)
    found = later.share_differences(held, evidence, day)
    unseen = sorted(set(again) - set(evidence.loc[evidence[["total_shares", "float_shares"]].notna().any(axis=1), "symbol"]))
    never = sorted(set().union(*without_number(held, stocks, day).values()) - {*found, *unseen})
    lost = pd.concat([lost[lost["table"].eq("shares")], gone_by(src.shares, "shares").assign(table="shares")], ignore_index=True).drop_duplicates("name")
    reading = some_shares(vendor, sorted({*found, *unseen, *never, *lost["name"].str.split(" ").str[0]}), table, day, lost, recorded)
    asked = later.without(later.after(reading.frame, "available_at", raw.end, day), table[registered], keys)[0]
    now = together(asked, later.without(newly, asked, keys)[0])
    new, had = later.without(now, table, [*keys, "total_shares", "listed_a_shares"])
    changed = new.merge(table.loc[~registered, keys], on=keys)[keys]
    held = together(later.without(table, new, keys)[0], new)
    still = later.share_differences(held, evidence, day)
    still |= {s: [None] * 4 for s in unseen if s not in set(new["symbol"])}                       # the capture says nothing tonight, and the source has nothing new: as open as before
    folder.add("shares", new, max(read, before), folder.without_rows("shares", files, changed), **{"asked, because the capture has another number": len(found), "asked, because it had one before": unseen, "asked, because the table lacks one of the two numbers": never, "in the table already": had, "changed by the source since": len(changed), "still different": still, "no number in the capture": sorted(evidence.loc[evidence[["total_shares", "float_shares"]].isna().any(axis=1), "symbol"])}, **folder.read("shares", reading))
    lack = without_number(held, [s for s in set(stocks) - NEVER_A_NUMBER if re.fullmatch(SH_SZ, s)], day)
    none = set().union(*lack.values())
    said = together(reading.frame, whole[whole["effective_date"] < vendor.shares_since()])           # of the entries that were asked for, the answer of tonight counts
    there = set().union(*(names - without_number(said, names, day)[c] for c, names in lack.items()))
    why = (f"{len(none)} stocks lack the total or the listed shares that may be used on the evening; the register was last read whole at {in_china(read)} ({src.shares}), and "
           + (f"gave no answer for them tonight, so that all of them count: {reading.why}" if reading.why and none else "answered for them tonight" if none else "there was nothing to ask"))
    return reading.lost, sorted(none if reading.why else there), f"{why}. Never in the list: {', '.join(sorted(NEVER_A_NUMBER))}"


def industries_lacking(raw: Raw, table: Path, stocks: Collection[str], day: pd.Timestamp) -> tuple[list[str], str]:
    """(the A shares of Shanghai and Shenzhen among ``stocks`` that have no industry on the evening as its program reads the table, though Shenwan's raw list of the last whole reading, beside ``table``, has a row
    for the code that the study's rule on time lets us use; what that rests on). Neither the table made from that list nor any list of stocks is asked. Without the raw list nobody knows, and all of them count."""
    known = members_known(raw.membership, day, raw.sessions)
    none = sorted(s for s in set(stocks) - set(known.loc[known["end_date"].isna() | (known["end_date"] >= day), "symbol"]) if re.fullmatch(SH_SZ, s))
    path, read = table.parent / "_raw" / industry_sw.FILES["history"], in_china(begun(pd.read_parquet(table, columns=["retrieved_at"])["retrieved_at"]))
    if not path.is_file():
        return none, f"{len(none)} stocks have no industry on the evening; there is no raw list of Shenwan at {path}, so that all of them count"
    has = later.codes_in(industry_sw.parse_history(path.read_bytes()), day)[1]
    return [s for s in none if s[:6] in has], f"{len(none)} stocks have no industry on the evening, held against Shenwan's raw list as it was read at {read}: {path}"


def evening_filings(folder: Folder, src: Sources, files: dict, day: pd.Timestamp, workers: int) -> None:
    """Reports, figures read in them and shareholder counts that are stored and not handed on yet. Their site is not asked."""
    raw = folder.raw
    covered = end_of(json.loads((src.reports / "manifest.json").read_text())["covered_to"])
    counted = end_of(covered_by(raw, {})) if raw.path("reports").with_name("announcements.manifest.json").exists() else end_of(raw.end)
    for name, path, up_to in (("reports", src.reports / "periodic_reports.parquet", covered), ("readings", src.reports / "first_reported_values.parquet", covered), ("holder_counts", raw.path("holder_counts"), counted)):
        keys = list(TABLES[name].keys)
        whole = pd.read_parquet(path)
        there = pd.concat([whole.loc[whole["available_at"] <= raw.end + later.LATEST, keys], *(pd.read_parquet(p, columns=keys) for p in raw.rest(name))])
        rows, _ = later.without(later.after(whole, "available_at", raw.end, day), there, keys)
        folder.add(name, rows, max(min(up_to, end_of(day)), raw.more[name].up_to), files[name])
        if name == "readings":
            columns = pq.read_schema(raw.path("rests")).names
            stores = [p for p in (raw.data / "u0/fundamentals/_raw/filings.sqlite", src.reports.parent / "_raw/filings.sqlite") if p.exists()]
            rests = broken(rows, stores, workers, columns) if len(rows) and stores else None
            folder.add("rests", rests, max(min(up_to, end_of(day)), raw.more["rests"].up_to) if stores else raw.more["rests"].up_to, files["rests"], readings_looked_at=len(rows))


def evening_flows(folder: Folder, src: Sources, files: dict, day: pd.Timestamp, args) -> None:
    """The four event tables and the margin numbers from the answers of this evening, which hold the last weeks once more.

    What a reading is worth is said by the command that made it, in its status file, for each of the tables::

        {"complete": true, "began": "2027-01-07T22:31:00+08:00", "from": "2026-10-29", "files": ["2027-01-07/2027-01-07_unusual_....json.gz"], "gone": ["600001.SH 2026-12-30 ..."],
         "sessions": {"2027-01-07": {"published": false, "why": "SZ has 12 rows", "readings": [{"rows": {"SH": 30, "SZ": 12}, ...}]}, ...}}

    ``complete``: no error, as many rows as the vendor says, and what was stored of the last weeks is still there; ``began``: when the first of the readings that count did; ``files``: the answers that count, in the
    folder of the answers, which hold every day since ``from``; ``checked whole``, of margin alone and only when it is so: when its last 70 days were last read again. The rows of every session that was published take the place of those that are stored;
    of an event table only when as many of them are here as the last of its ``readings`` counted on each exchange: otherwise nobody knows what was lost, and the session is missing.
    """
    raw = folder.raw
    with folder.timed("flows"):
        store, host = args.flow_store or raw.data / "u0/flows/evenings", ASKED_BY["u0_flow_tables.py"]
        refused = host in _TOLD                                  # by the question for the numbers of shares, a moment ago: what was stored before still counts
        if args.allow_network and not refused:
            present(src, "u0_flow_tables.py", "evening", "--allow-network", "--day", day.date(), "--out", store, "--calendar", raw.calendar, *reason(raw, day), allowed=(0, 4))
        found = sorted(store.glob(f"*/{day.date()}_status_*.json"))
        if not found and refused:
            for name in FLOWS:
                folder.incomplete[name] = f"{host} refused in this run and was not asked again"
                folder.said[name] = {"new rows": 0, "reason": folder.incomplete[name]}
            return
        if not found:
            raise Refused(f"no answers of {day.date()} in {store}")
        status = json.loads(folder.source(found[-1]).read_text(encoding="utf-8"))["tables"]
        if silent := {name: what for name in FLOWS if (what := not_said(status.get(name) or {}, None if name == "margin" else day))}:
            raise Refused(f"{found[-1].name} does not say of its tables what they are worth: {silent}")
        for name in FLOWS:
            keys, one, schema = list(TABLES[name].keys), status[name], pq.read_schema(raw.path(name))
            sessions = {pd.Timestamp(d): bool(x["published"]) for d, x in one["sessions"].items()}
            prior, answered = raw.more[name], raw.answers_for(name)
            said = {"gone": list(one.get("gone", [])), "not published": {d: x.get("why") for d, x in one["sessions"].items() if not x["published"]}, "status": str(found[-1])}
            if not one["complete"]:                              # nothing of it is used: the table stays what it was
                folder.add(name, None, prior.up_to, files[name], lacks=prior.missing, checked=prior.checked, **folder.read(name, later.Reading(pd.DataFrame(), one.get("why not") or "the command that asked says so")), **said)
                continue
            whole, dated, since, holes = answers_in(folder, name, store, one["files"]), TABLES[name].late, pd.Timestamp(one["from"]), []
            if name == "margin":
                for d in raw.sessions[(raw.sessions > answered) & (raw.sessions < day)]:          # of which the status does not speak: read before the first evening, and nobody has handed it on
                    if d not in sessions and not whole[dated].eq(d).any() and len(rows := stored_margin(folder, src.flow_answers, d, together(whole, *(pd.read_parquet(p) for p in raw.rest(name))))):
                        whole, since, sessions = together(whole, rows), min(since, d), sessions | {d: True}
                        said.setdefault("from the stored answers", []).append(str(d.date()))
            if name == "margin":                                 # a session counts when its rows are here, not when somebody says that they were published
                wanted, had = raw.sessions[(raw.sessions > answered) & (raw.sessions < day)], [pd.read_parquet(p, columns=[dated])[dated] for p in raw.rest(name)]
                holes = [d for d in wanted if sessions.get(d) and not any(x.eq(d).any() for x in (whole[dated], *had))]
                if holes and len(older := answers_of_earlier_evenings(folder, store, raw.sessions[(raw.sessions >= holes[0]) & (raw.sessions < day)], holes)):
                    whole, since, holes = together(whole, older), min(since, holes[0]), [d for d in holes if not older[dated].eq(d).any()]
            read = pd.DatetimeIndex([d for d, there in sessions.items() if there]).sort_values()
            read = read[read.isin(whole["trade_date"])] if name == "margin" else read                   # its answers are of one session each, and the status also speaks of sessions that it read on earlier evenings
            now, stored = (later.conform(f, schema).to_pandas() for f in (later.after(whole, "available_at", raw.end, day) if len(whole) else whole, pd.concat([pd.read_parquet(p) for p in raw.rest(name)] or [pd.DataFrame(columns=schema.names)])))
            everything = now, stored
            now, stored = (f[later.days_read(f[dated], read, since, raw.sessions)] for f in everything)
            fresh, old = later.renewed(stored, now, keys, [c for c in ORIGIN if c not in keys])
            if name != "margin" and (other := other_counts(together(fresh, later.without(stored, old, keys)[0]), dated, read[read >= since], one["sessions"])):
                sessions, read = sessions | dict.fromkeys(other, False), read[~read.isin(list(other))]
                said["not published"] |= {str(d.date()): why for d, why in other.items()}
                now, stored = (f[later.days_read(f[dated], read, since, raw.sessions)] for f in everything)
                fresh, old = later.renewed(stored, now, keys, [c for c in ORIGIN if c not in keys])
            came = len(later.without(fresh, stored, keys)[0])
            if name == "margin":
                up_to, lacks = hour(one["began"]) if all(sessions.get(d) for d in wanted) and not holes else prior.up_to, ()
                if holes:
                    folder.incomplete[name] = f"said to be published, and no answer here has a row of {', '.join(str(d.date()) for d in holes)}"
            else:
                up_to, lacks = hour(one["began"]), later.lacking(prior.missing, answered, sessions, day, raw.sessions, raw.end)
            checked = max([prior.checked, *([hour(one["checked whole"])] if "checked whole" in one else [])]) if name == "margin" else None
            folder.add(name, fresh, up_to, folder.without_rows(name, files[name], old), lacks=lacks, checked=checked, **{"complete": True, **said, "already there": len(now) - len(fresh), "new": came,
                       "changed or no longer there": len(old), "of earlier sessions": int((fresh[dated] < (wanted[-1] if name == "margin" and len(wanted) else day)).sum())})


def other_counts(rows: pd.DataFrame, dated: str, read: pd.DatetimeIndex, said: dict) -> dict[pd.Timestamp, str]:
    """The sessions of which there are more or fewer rows here than the command counted when it read them: A shares, by exchange."""
    mine = rows[rows["symbol"].str.fullmatch(SH_SZ).eq(True)]
    here = mine.groupby([mine[dated].dt.normalize(), mine["symbol"].str[-2:]]).size()
    out = {}
    for d in read:
        for place, n in said[str(d.date())]["readings"][-1]["rows"].items():
            if here.get((d, place), 0) != n:
                out[d] = "; ".join(x for x in (out.get(d), f"{place} has {n} rows in the status and {here.get((d, place), 0)} here") if x)
    return out


def answers_in(folder: Folder, name: str, store: Path, files: Sequence[str]) -> pd.DataFrame:
    """The rows of some stored answers of one table."""
    parts = []
    for path in (store / p for p in files):
        answer = json.loads(gzip.decompress(folder.source(path).read_bytes()))
        if answer["columns"] != list(FLOW_TABLES[name].columns):
            raise Refused(f"{path} answers another question")
        parts.append(normalise(FLOW_TABLES[name], [dict(zip(answer["columns"], row)) for row in answer["rows"]], folder.raw.sessions, answer["retrieved_at"]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=pq.read_schema(folder.raw.path(name)).names)


def answers_of_earlier_evenings(folder: Folder, store: Path, evenings: Sequence[pd.Timestamp], wanted: Sequence[pd.Timestamp]) -> pd.DataFrame:
    """Margin rows of the sessions ``wanted`` from the newest complete reading that has them: one that came to an end after the folder of its own evening had been made. None: a frame without rows."""
    parts, left = [pd.DataFrame(columns=["trade_date"])], set(wanted)
    for path in (p for d in reversed(evenings) for p in sorted(store.glob(f"*/{d.date()}_status_*.json"), reverse=True)):
        one = json.loads(path.read_text(encoding="utf-8"))["tables"].get("margin") or {}
        if left and not not_said(one, None) and one["complete"]:
            folder.source(path)
            rows = answers_in(folder, "margin", store, one["files"])
            good = {d for d in left if one["sessions"].get(str(d.date()), {}).get("published")}
            parts.append(rows[rows["trade_date"].isin(good)])
            left -= set(parts[-1]["trade_date"])
    return together(*parts)


def stored_margin(folder: Folder, place: Path | None, d: pd.Timestamp, there: pd.DataFrame) -> pd.DataFrame:
    """The margin rows of one session from the answers that the base was made from: read after they were published, for both exchanges, and by the rule of the command that reads an evening not fewer than 98 % of the session before."""
    path, raw = (place or Path()) / "margin" / f"{d.date()}.json.gz", folder.raw
    if not path.is_file():
        return pd.DataFrame()
    rows, before = answers_in(folder, "margin", path.parent, [path.name]), raw.sessions[raw.sessions < d][-1]
    there = there if before > raw.end else pd.read_parquet(raw.path("margin"), filters=[("trade_date", "==", before)])
    counts, stood = ([int((f["trade_date"].eq(at) & f["symbol"].str.endswith(f".{place_}")).sum()) for place_ in ("SH", "SZ")] for f, at in ((rows, d), (there, before)))
    published = raw.sessions[raw.sessions > d][0] + pd.Timedelta(hours=9)
    whole = rows["trade_date"].eq(d).all() and len(rows) and begun(rows["retrieved_at"]) >= published and all(n > 0 and m > 0 and n >= MARGIN_FALL * m for n, m in zip(counts, stood))
    return rows if whole else rows.iloc[:0]


def hour(x: object) -> pd.Timestamp | None:
    """A time that says where it is, as one in China to the second; none for a day alone or an hour of nowhere."""
    at = pd.Timestamp(x) if isinstance(x, str) and "T" in x else None
    return at.tz_convert("Asia/Shanghai").tz_localize(None).floor("s") if at is not None and at.tzinfo is not None else None


def _counted(session: dict) -> bool:
    runs = session.get("readings")
    rows = runs[-1].get("rows") if isinstance(runs, list) and runs and isinstance(runs[-1], dict) else None
    return isinstance(rows, dict) and set(rows) == {"SH", "SZ"} and all(type(n) is int for n in rows.values())


def not_said(one: dict, day: pd.Timestamp | None) -> str:
    """What a status file leaves open about one table. ``day``: the session that an event table must speak of."""
    sessions = one.get("sessions")
    if not isinstance(one.get("complete"), bool):
        return "whether the reading is complete"
    if not isinstance(sessions, dict) or not sessions or not all(isinstance(x, dict) and isinstance(x.get("published"), bool) for x in sessions.values()) or (one["complete"] and day is not None and str(day.date()) not in sessions):
        return "which sessions were published"
    if day is not None and one["complete"] and not all(_counted(x) for x in sessions.values() if x["published"]):
        return "how many rows a published session had"
    if hour(one.get("began")) is None or ("checked whole" in one and hour(one["checked whole"]) is None):
        return "at what time in China it began"
    return "" if isinstance(one.get("files"), list) and (not one["complete"] or (one["files"] and tables._a_day(one.get("from")))) else "which answers count, and since which day they go"


def evening_minutes(folder: Folder, src: Sources, files: dict, day: pd.Timestamp, args) -> None:
    """The minute statistics of the evening from our own captures, which hold five sessions, compared with the bars of these sessions."""
    raw = folder.raw
    with folder.timed("intraday"):
        place = args.minutes or raw.data / "u0/minute_1m/live"
        work = folder.at / "_minutes"
        five = raw.sessions[raw.sessions <= day][-5:]
        daily = folder.at / "_daily.parquet"
        pd.concat([*(session_rows(raw, "bars", d)[BARS] for d in five[:-1]), pd.read_parquet(folder.at / "bars.parquet", columns=BARS)], ignore_index=True).to_parquet(daily, index=False)
        captures = sorted(p for p in place.iterdir() if p.is_dir())[-3:]
        present(src, "u0_minute_bars.py", "days", "--source", "capture", *(x for c in captures for x in ("--raw", c)), "--data", raw.data, "--daily", daily, "--evening", day.date(), "--out", work, "--workers", args.workers, *reason(raw, day), allowed=(0, 4))
        said = json.loads((work / "intraday_manifest.json").read_text())["extra"]["evening"]
        rows, missing = pd.read_parquet(work / "intraday.parquet"), pd.DatetimeIndex(said["missing"])
        rows, keys = rows[~rows["trade_date"].isin(missing)], list(TABLES["intraday"].keys)                            # of such a session too few stocks: it is not handed on, and the evening's program sees that it is missing
        there = public(raw, "intraday", day)[keys]
        fresh, had = later.without(later.after(rows, "available_at", raw.end, day), there, keys)
        reached = raw.more["intraday"].up_to if day in missing else begun(rows.loc[rows["trade_date"].eq(day), "retrieved_at"])
        folder.add("intraday", fresh, reached, files["intraday"], **{"evening": said, "in the table already": had})
        daily.unlink()
        shutil.rmtree(work)


# -- once a month ---------------------------------------------------------------------------------------------

def share_windows(until: pd.Timestamp) -> list[tuple[str, str]]:
    """The register in parts of a year each; the last one holds two, so that it has rows also on the first days of a year."""
    return [(FIRST_SHARES, "1999-12-31"), *((f"{y}-01-01", f"{y}-12-31") for y in range(2000, until.year - 1)), (f"{until.year - 1}-01-01", f"{until.date()}")]


def all_shares(client: HttpClient, stored: pd.DataFrame, until: pd.Timestamp, lost: pd.DataFrame, recorded: Collection[str] = ()) -> tuple[later.Reading, int]:
    """(every entry of the share register up to a day, how many questions it took). A part that fails is asked for once more."""
    windows, asked, parts = share_windows(until), [0], {}

    def part(window: tuple[str, str]) -> pd.DataFrame:
        try:
            rows = share_capital.fetch_window(client, *window)
        except DatacenterError as no:
            print(f"{window[0]}: {no}", flush=True)
            time.sleep(AFTER_A_FAILURE)
            rows = share_capital.fetch_window(client, *window)
        asked[0] += -(-len(rows) // PAGE_SIZE)
        return rows

    def again(gone: list[str]) -> pd.DataFrame:
        for window in {w for w in windows for x in gone if w[0] <= x.split(" ")[1] <= w[1]}:
            parts[window] = part(window)
        return pd.concat([parts[w] for w in windows], ignore_index=True)

    for window in windows:
        parts[window] = part(window)
        print(f"{window[0]}: {len(parts[window])} entries", flush=True)
    due = stored[(stored["effective_date"] <= until) & stored["symbol"].str.match(r"\d{6}\.")]                 # a company that only applies for a listing has a number like A25196, which goes when it gets a code
    due = due.assign(seen=due[["effective_date", "available_at"]].max(axis=1))
    return later.read_twice(pd.concat([parts[w] for w in windows], ignore_index=True), again, due, TABLES["shares"].keys, "seen", until, lost, recorded=recorded), asked[0]


def all_industries(client: HttpClient, before: Path, symbols: Sequence[str], until: pd.Timestamp, lost: pd.DataFrame, recorded: Collection[str] = ()) -> tuple[later.Reading, dict[str, bytes], pd.DataFrame]:
    """(Shenwan's list of changes up to a day, the three workbooks, the intervals made from them). The list only grows: older rows that are gone count as well."""
    content = {name: industry_sw.download(client, name) for name in industry_sw.FILES}
    stored = industry_sw.parse_history((before / industry_sw.FILES["history"]).read_bytes())

    def again(gone: list[str]) -> pd.DataFrame:
        content["history"] = industry_sw.download(client, "history")
        return industry_sw.parse_history(content["history"][0])

    reading = later.read_twice(industry_sw.parse_history(content["history"][0]), again, stored[stored["inclusion"] <= until], ["code", "inclusion"], "inclusion", until, lost, recorded=recorded)
    if not reading.why and len(reading.frame) < len(stored) - later.MAY_BE_GONE - len(recorded):
        reading = replace(reading, why=f"{len(reading.frame)} rows, before there were {len(stored)}")
    codes, history = {s[:6]: s for s in symbols}, reading.frame[reading.frame["inclusion"] <= until]
    table = industry_sw.build_intervals(history.assign(symbol=history["code"].map(codes)).dropna(subset=["symbol"]), {k: industry_sw.parse_level1(content[k][0]) for k in ("SW2014", "SW2021")})
    table = table.assign(source="swsresearch", source_endpoint=industry_sw.BASE_URL + industry_sw.FILES["history"], retrieved_at=content["history"][1], quality_status=RETRY_OK)[industry_sw.COLUMNS]
    return reading, {name: one[0] for name, one in content.items()}, table


def cmd_monthly(args) -> int:
    """Both registers as they are now. A register that was not read completely is not written: the older reading goes on, and its age shows."""
    now = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None)
    until = pd.Timestamp(args.until) if args.until else now.normalize()
    may_read(until, json.loads(DECISION.read_text(encoding="utf-8")))
    if not args.allow_network:
        raise Refused("the two registers are read from their sites: --allow-network")
    data, about = args.data, {"until": str(until.date()), "began": in_china(now.floor("s")), "commit": gold._source_commit(), "tables": {}}
    src = Sources.newest(data, **{k: getattr(args, k) for k in ("shares", "industry", "lists", "reports", "delistings")}, forward=data)
    recorded = recorded_gone(until)
    symbols = pd.concat([pd.read_parquet(data / TABLES["master"].file, columns=["symbol"])["symbol"], stock_list(src.lists)["symbol"]]).unique()
    with new_folder(args.out) as work:
        for name, left in (("shares", args.only == "industry"), ("industry", args.only == "shares")):
            if left:
                continue
            begin, target = time.perf_counter(), work / WHOLE[name]
            try:
                if name == "shares":
                    reading, asked = all_shares(Careful({}), pd.read_parquet(src.shares), until, gone_by(src.shares, name), recorded[name])
                    table = reading.frame
                else:
                    reading, books, table = all_industries(Careful({}, 60, industry_sw.MAX_FILE_BYTES, HANDSHAKES), src.industry.parent / "_raw", symbols, until, gone_by(src.industry, name), recorded[name])
                    asked = len(books) + bool(reading.gone)
            except (DatacenterError, industry_sw.IndustrySourceError) as no:
                reading, asked, table = later.Reading(pd.DataFrame(), f"not read: {no}"), None, pd.DataFrame()
            about["tables"][name] = {"complete": not reading.why, "why not": reading.why, "the source no longer has": list(reading.gone), "rows gone": as_gone(reading.lost), "rows": len(table), "questions": asked, "minutes": round((time.perf_counter() - begin) / 60, 1),
                                     "held against": str(getattr(src, name))}
            if reading.why:
                continue
            target.parent.mkdir(parents=True)
            table.to_parquet(target, index=False)
            if name == "industry":
                (target.parent / "_raw").mkdir()
                for key, content in books.items():
                    (target.parent / "_raw" / industry_sw.FILES[key]).write_bytes(content)
            if name == "shares":                                 # the answer is taken whole: a stock may lack one of its two numbers all the same, or the answer a stock of our lists
                answered, ours = ({s for s in of if re.fullmatch(SH_SZ, s)} for of in (table["symbol"], symbols))
                lack = without_number(table, answered, until)
                left = {"no total that may be used yet": sorted(lack["total_shares"]), "no listed A shares that may be used yet": sorted(lack["listed_a_shares"]), "in our lists and not in the answer at all": sorted(ours - answered)}
            else:
                left = later.not_taken(reading.frame, table, {s[:6] for s in symbols}, SH_SZ_CODES, until)
            about["tables"][name] |= {NOT_TAKEN: left, "retrieved_at": table["retrieved_at"].min(), "sha256": hash_file(target)}
        (work / "manifest.json").write_text(json.dumps(about, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(about, indent=1, ensure_ascii=False, default=str))
    return 0 if all(one["complete"] for one in about["tables"].values()) else 4


# -- proofs -------------------------------------------------------------------------------------------------

def cmd_against(args) -> int:
    """Every file that goes on with the registered one from a pretended end, compared with the rows that the registered one has for the same time."""
    on = json.loads((args.on / "manifest.json").read_text(encoding="utf-8"))
    args.pretended_end, args.day = on["end of the registered files"], on["day"]
    raw, day = raw_tables(args), pd.Timestamp(on["day"])
    if args.report and args.report.exists():
        raise Refused(f"{args.report} exists; nothing is overwritten")
    if raw.end == END:
        raise Refused("only a folder with a pretended end has registered rows to compare with")
    raw = replace(raw, more=read_more(json.loads((args.on / "more.json").read_text())))
    report = {}
    for name, table in TABLES.items():
        if not raw.more[name].files and "reason" in on["tables"].get(name, {}):
            report[name] = {"not compared": on["tables"][name]["reason"]}
            continue
        registered = pd.read_parquet(raw.path(name), filters=[("trade_date", ">", raw.end)] if table.when == "trade_date" else None)
        at = later.moments(registered[table.when])
        inside = (at > raw.end + (later.LATEST if table.when == "available_at" else pd.Timedelta(0))) & (at <= day + later.LATEST)
        if name == "master":
            inside |= (registered["delisting_date"] > raw.end) & (registered["delisting_date"] <= day)
        registered = registered[inside]
        if name == "master":
            registered = later.known_stocks(registered, day)
        if name == "industry":
            registered = registered.assign(end_date=registered["end_date"].where(registered["end_date"] <= day))
        ours = pd.concat([x for p in raw.more[name].files if len(x := pd.read_parquet(p))] or [registered.iloc[:0]], ignore_index=True)
        ours = ours[later.moments(ours[table.when]) <= day + later.LATEST]
        report[name] = later.compare(ours, registered, table.keys, [c for c in ORIGIN if c in registered and c not in table.keys])
    text = json.dumps(report, indent=1, ensure_ascii=False, default=str)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(text)
    return 0


def capture_of(rows: pd.DataFrame, before: pd.DataFrame, day: pd.Timestamp, names: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Certified panel rows of one session in the form of a closing capture, as the exchanges would have shown them.

    The previous close is the reference price after the day's distribution. A limit price is given only where the panel says that the close was at it. A stock that the panel
    lacks an explanation for is absent, as one is that the capture lost; an unknown risk warning stays empty.
    """
    rows = rows[~rows["delisting_writeoff"] & ~rows["gap_classification"].isin(["MISSING_UNEXPLAINED", "PROVIDER_HISTORY_TRUNCATED"]) & rows["symbol"].map(lambda s: later.identify(s).security_type).eq("A_share")].reset_index(drop=True)
    last = rows["symbol"].map(before.set_index("symbol")["close"])
    reference = half_up_cents(((last - rows["ca_cash_per_share"]) / (1.0 + rows["ca_share_ratio"])).to_numpy(float)) / 100
    at = f"{day.date()} 17:13:00"
    origin = {"source": "certified panel in the form of a capture", "source_endpoint": "hybrid_later_tables.py proof", "retrieved_at": at, "available_at": at, "quality_status": "OK"}
    traded = rows["gap_classification"].eq("TRADED")
    evidence = pd.DataFrame({"symbol": rows["symbol"], "trade_date": day, "security_name": rows["symbol"].map(names), "risk_warning": rows["st_status"].map({"TRUE": True, "FALSE": False}).astype(object),
                             "delisting_period": rows["buy_excluded_reason"].eq("delisting_period"), "trading_status": np.where(traded, "TRADED", "HALTED"), "prev_close": np.where(last.notna(), reference, rows["open"]),
                             "limit_up": rows["close"].where(rows["limit_up_status"].eq("TRUE")), "limit_down": rows["close"].where(rows["limit_down_status"].eq("TRUE")), "total_shares": np.nan, "float_shares": np.nan, **origin})
    bars = rows.loc[traded, [*BARS[:8]]].assign(after_hours_volume=0.0, after_hours_amount=0.0, **origin).reset_index(drop=True)
    return bars, evidence


def cmd_proof(args) -> int:
    """One session of the study by its own evening: a base that ends on the session before, the certified rows as a capture, ``day`` on both, and the comparison."""
    day = pd.Timestamp(args.day)
    raw = raw_tables(argparse.Namespace(**{**vars(args), "pretended_end": args.day}))
    previous = raw.sessions[raw.sessions < day][-1]
    place = args.out
    place.mkdir(parents=True)
    rows, before = (pd.read_parquet(raw.path("panel"), filters=[("trade_date", "==", d)]) for d in (day, previous))
    names = pd.read_parquet(raw.path("master"), columns=["symbol", "name"]).drop_duplicates("symbol").set_index("symbol")["name"]
    bars, evidence = capture_of(rows, before, day, names)
    shares = public(raw, "shares", day)
    for ours, theirs in (("total_shares", "total_shares"), ("float_shares", "listed_a_shares")):
        evidence[ours] = evidence["symbol"].map(later.shares_on(shares, day, theirs)).astype(float)
    (place / "capture").mkdir()
    bars.to_parquet(place / "capture/daily_bars.parquet", index=False)
    evidence.to_parquet(place / "capture/security_evidence.parquet", index=False)
    on = args.on or place / "base"
    if args.on is None:
        cmd_base(argparse.Namespace(**{**vars(args), "to": str(previous.date()), "pretended_end": str(previous.date()), "out": on}))
    cmd_day(argparse.Namespace(**{**vars(args), "on": on, "out": place / "day", "capture": place / "capture", "lists": raw.path("master"), "without": [*FLOWS, "intraday"]}))
    return cmd_against(argparse.Namespace(**{**vars(args), "on": place / "day", "report": place / "against.json"}))


def moves(pair: pd.DataFrame) -> dict[str, int]:
    """How often a state is another one in the second table."""
    out = {}
    for c in ("st_status", "buy_excluded_reason"):
        a, b = (pair[x].astype(object).where(pair[x].notna(), "none").astype(str) for x in (c, f"{c}_there"))
        out |= {f"{c}: {k}": int(n) for k, n in (a + " > " + b)[a != b].value_counts().items()}
    return out


def cmd_evenings(args) -> int:
    """Captures of real evenings against the forward panel: how many cells differ, in which columns, for which stocks. No price, no row and no figure of a day is written.

    The record of the access stays beside the report. It does not go into runtime/state/holdout_access_log.jsonl: that log counts evaluations of the blinded period, and one entry of these days there would
    block the registered first reading. Nothing is evaluated here: two sources of the same prices are compared, and no return and no score is computed.
    """
    import u0_eod_snapshot as captures

    if args.forward is None or not (args.allow_quarantined or "").strip():
        raise Refused("evenings needs --forward, the panel to compare with, and --allow-quarantined with the reason: it reads prices of a closed window")
    days = pd.DatetimeIndex(args.days)
    if args.report is None or args.report.exists():
        raise Refused("evenings needs --report, a new file: nothing is overwritten, and the record of the access goes beside it")
    for hit in (w for w in load_windows()[0] if days[0] <= w.end and days[-1] >= w.start):                  # a record, no guard: the reason was asked for above
        log_access(hit, args.allow_quarantined.strip(), days[0].date(), days[-1].date(), log_path=args.report.resolve().with_suffix(".access.jsonl"))
    about = json.loads((args.before / forward.MANIFEST_FILE).read_text())
    right = json.loads((args.forward / forward.MANIFEST_FILE).read_text())

    def panel(folder: Path, said: dict) -> pd.DataFrame:
        parts = (pd.read_parquet(folder / f) for f in (forward.MISSING_FILE, forward.DIFFERENCES_FILE))
        return forward.load_forward_panel(folder, accepted=forward.gaps(*parts, said))[0]

    u0 = args.data / "u0"
    mine, theirs = panel(args.before, about), panel(args.forward, right)
    used, newer = ({name: u0 / one["path"] for name, one in said["inputs"].items()} for said in (about, right))
    sessions = pd.DatetimeIndex(pd.read_parquet(u0 / "pit/trading_calendar.parquet").query("is_open")["trade_date"]).sort_values()
    join, last = map(pd.Timestamp, about["window"])
    factors = forward.continue_factors(*(pd.read_parquet(used[n]) for n in ("certified_factors", "adjust_factors")), join)[0]
    dividends = pd.concat([pd.read_parquet(used["certified_corporate_actions"]).query("ex_date <= @join"), pd.read_parquet(used["corporate_actions"]).query("ex_date > @join")], ignore_index=True)
    stocks = extend.stocks_since(last, days[-1], pd.read_parquet(newer["instruments"]))
    bars = as_bars(pl.scan_parquet(used["bars"])).filter(pl.col("trade_date") <= last)
    factors = with_notices(factors[factors["effective_date"] <= last], bars, join, last, list(factors))[0]
    rows, ex_days, published, again, lost, stored, report = mine[mine["trade_date"].eq(last)], later.no_ex_days(), pd.Series(dtype=float), later.nothing_open(), NO_ROWS_GONE, mine, {"read for": args.allow_quarantined, "before": str(args.before), "forward": str(args.forward)}
    vendor = Stored(newer["adjust_factors"].parent, Path())
    for day in days:
        begun = time.perf_counter()
        previous = sessions[sessions < day][-1]
        if rows["trade_date"].max() != previous:
            raise Refused(f"no rows of {previous.date()} to go on from")
        night, evidence = later.night_bars(*(f if n else align_to_tickflow(f, hours_counted(captures)) for n, f in enumerate(captures.load_published(day))), day, sessions[sessions > day][0] + TOO_LATE)
        ahead = pd.read_parquet(used["corporate_actions"]).query("ex_date > @previous and ex_date <= @day")
        before = later.Before(previous, rows, later.known_stocks(stocks[stocks["listing_date"] <= day], day), factors, pd.concat([dividends[dividends["ex_date"] <= previous], ahead], ignore_index=True), ex_days, published, again, lost)
        night = night.assign(serving_provider=later.PROVIDER, available_at=later.moments(night["available_at"]).dt.strftime("%Y-%m-%d %H:%M:%S"))
        made = tonight(before, bars, night, evidence, vendor, day, sessions, errata(args.data, last, day), vendor.now(day), lambda first, names: stored[stored["trade_date"].ge(first) & stored["symbol"].isin(names)], errata_days(args.data), recorded_gone(day))
        apart = [c for c in ORIGIN if c in theirs]
        said = later.compare(made["panel"], theirs[theirs["trade_date"].eq(day)], later.KEYS, apart)
        volume = made["panel"].merge(theirs[theirs["trade_date"].eq(day)], on=later.KEYS, suffixes=("", "_there"))
        off = (volume["volume"] - volume["volume_there"]).abs()
        money = (volume["amount"] - volume["amount_there"]).abs()
        report[str(day.date())] = {**said, "volume": {"differ": int(off.gt(0).sum()), "of them STAR": int((off.gt(0) & volume["symbol"].str.startswith("68")).sum()), "largest difference in shares": float(off.max())},
                                   "amount": {"differ": int(money.gt(0).sum()), "largest difference in yuan": float(money.max())},
                                   "ex-days": {k: v for k, v in made["said"]["ex-days"].items() if k != "the previous close is not the exchange's"}, "treated": {how: sorted(one["symbol"]) for how, one in made["ex_days"].groupby("treated")}, "open steps": {why: sorted(one["symbol"]) for why, one in made["open"].groupby("why")}, "checks": {k: v for k, v in made["said"]["checks"].items() if k != "differences"},
                                   "risk warning and exclusion, here > there": moves(volume), "stocks that differ from the exchange": sorted({x.split(" ")[0] + " " + x.split(" ")[1].rstrip(":") for x in made["said"]["checks"]["differences"]}), "seconds": round(time.perf_counter() - begun, 1)}
        rows, ex_days, published, factors, dividends = made["panel"], made["ex_days"], made["published"], made["now"].factors, made["now"].dividends
        again, lost = later.asked_again(ex_days, made["open"], [], [], day), all_gone(**{name: reading.lost for name, reading in made["readings"].items()})
        stored = together(later.without(stored, made["again"], later.KEYS)[0], made["again"], rows)
        bars = pl.concat([bars, as_bars(pl.from_pandas(made["bars"][BARS]))])
    text = json.dumps(report, indent=1, ensure_ascii=False, default=str)
    args.report.write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, run in (("base", cmd_base), ("day", cmd_day), ("monthly", cmd_monthly), ("against", cmd_against), ("proof", cmd_proof), ("evenings", cmd_evenings)):
        one = sub.add_parser(name)
        one.set_defaults(run=run)
        one.add_argument("--data", type=Path, default=DATA)
        one.add_argument("--flows", type=Path, help="folder of the registered flow tables")
        one.add_argument("--calendar", type=Path)
        one.add_argument("--workers", type=int, default=4)
        one.add_argument("--report", type=Path, help="against, evenings: a file for the counts")
        one.add_argument("--without", action="append", default=[], choices=[*FLOWS, "intraday"], help="a table whose source is not run; it stays where it was")
        for place, what in (("forward", "execution panel of u0_extend_panel.py"), ("shares", "later share-capital table"), ("industry", "later industry table"), ("reports", "folder of later reports and readings"),
                            ("lists", "dated list of all stocks"), ("delistings", "register of delistings"), ("present", "checkout with the commands for flow tables and minute bars"), ("flow-answers", "stored answers of the flow tables")):
            one.add_argument(f"--{place}", type=Path, help=f"{what}; default: the newest" if place != "present" else what)
        one.add_argument("--flows-from", help="base: first day of the flow answers that are built")
        one.add_argument("--flow-store", type=Path, help="day: folder of the evening answers")
        one.add_argument("--minutes", type=Path, help="day: folder of our own minute captures")
        one.add_argument("--allow-network", action="store_true")
        one.add_argument("--vendor", type=Path, help="day, proof: folder with stored factor and dividend pages instead of the vendor")
        one.add_argument("--capture", type=Path, help="day: folder with daily_bars and security_evidence instead of the published capture")
        if name in ("base", "day", "proof", "monthly"):
            one.add_argument("--out", type=Path, required=True)
        if name == "base":
            one.add_argument("--to", required=True)
            one.add_argument("--pretended-end")
        if name in ("day", "proof"):
            one.add_argument("--day", required=True)
        if name in ("day", "proof"):
            one.add_argument("--withhold", action="append", metavar="DAY", help="with --vendor: the stored factor pages show no step of this day, as on an evening on which the vendor is late")
        if name in ("day", "against", "proof"):
            one.add_argument("--on", type=Path, required=name != "proof")
        if name == "monthly":
            one.add_argument("--until", help="entries up to this day only; default: today. Up to the end of the study nobody has to have decided")
            one.add_argument("--only", choices=list(WHOLE))
        if name == "evenings":
            one.add_argument("--before", type=Path, required=True, help="forward panel that ends on the session before the first of --days")
            one.add_argument("--days", nargs="+", required=True)
            one.add_argument("--allow-quarantined", metavar="REASON", help="why prices of a closed window are read; it stands in the report")
    args = parser.parse_args(argv)
    _TOLD.clear()
    try:
        return args.run(args)
    except (Refused, tables.Refused, ValueError) as no:
        print(f"refused: {no}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
