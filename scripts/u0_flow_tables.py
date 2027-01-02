#!/usr/bin/env python3
"""Collect the dated capital-flow and trading-event tables (quantagent.data.ashare.flow_tables).

  fetch    store the vendor's answers, one file per session (margin) or month; continues where it stopped
  build    once every answer is there, write one table and its manifest to a new folder
  check    the data gates of ALPHA_C33 section 2 on a built folder: DIR/checks.json
  again    ask once more what --raw holds of a period (of margin twenty random sessions), store it under --out and count the
           rows that were added, removed or changed since: OUT/differences.json
  evening  one reading of what the evening of the session --day needs: the event tables of the last 60 sessions (70 days at least),
           margin of the session before and the one before that. Stored in OUT/<Beijing day of the reading>/, nothing overwritten.
           Call it at 22:00 in Beijing or later, again half an hour after it ended, and where Shanghai had no rows once more from
           07:30 the next morning: every call adds a reading and asks only for the tables that are not settled. The evening ends at
           09:15 of the next session: what is read later may fill a table, but settles nothing. Each call writes
           <day>_status_<time>.json, which says by the rules of ALPHA_C37 section 12 (supplements 1, 2 and 4) for each table whether
           what was read is complete, for each session whether the source had published it, what the readings were, and which
           rows are gone: three since the last whole evening and ten together pass, more wait for configs/hybrid_evening_corrections.json
  margin   once a month, when the evening of --day is settled: the margin numbers of the last 70 days before it once more, compared with
           what was judged under --out or is stored under --raw: OUT/<Beijing day>/<day>_whole_<time>.json. A session that is stored
           nowhere needs a second call half an hour later. Changed numbers go on with the next evening

For margin trading Shanghai's own files are fetched too: of the sessions the vendor lacks, and of 20 random others to compare.

  AI_quant_venv/bin/python3 scripts/u0_flow_tables.py fetch --allow-network --start 2012-01-01 --end 2025-08-29
  AI_quant_venv/bin/python3 scripts/u0_flow_tables.py build --start 2012-01-01 --end 2025-08-29 --out runtime/data/u0/flows/v1
  AI_quant_venv/bin/python3 scripts/u0_flow_tables.py check --start 2012-01-01 --end 2025-08-29 --out runtime/data/u0/flows/v1

  AI_quant_venv/bin/python3 scripts/u0_flow_tables.py evening --allow-network --day 2027-01-04 --out runtime/data/u0/flows/evenings
  AI_quant_venv/bin/python3 scripts/u0_flow_tables.py margin --allow-network --day 2027-01-04 --out runtime/data/u0/flows/evenings

Evening and margin ask every 3 seconds, and measure margin by runtime/data/u0/flows/_raw_present. Whatever the command: a page is waited for
75 seconds, and one without an answer is asked for again by itself after 5, 20 and 60. The fourth failure of one page, a refusal, and the
sixth failure altogether of an evening, or among the last 100 requests of another command, end the run. An evening asks first for the
tables of which it holds no whole answer yet, last for one that failed in two readings, and for no page that could end after the 24th minute.

Rows of a quarantined window are neither requested nor built, unless --allow-quarantined gives the reason. The reason is
written to access_log.jsonl in the folder that the command writes to, before the first row is read. It does not go to the
project's own log: that one counts evaluations of the blinded period, and nothing is evaluated here. Exit
codes: 2 refused, 4 incomplete, a gate that did not pass or an evening that wants another reading, 73 another run asks the vendor.
"""
from __future__ import annotations

import argparse
import collections
import fcntl
import gzip
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quantagent.backtest.quarantine import check_window, log_access, violation_message  # noqa: E402
from quantagent.data.ashare import flow_checks, http  # noqa: E402
from quantagent.data.ashare.calendar_notices import require_covers  # noqa: E402
from quantagent.data.ashare.datacenter import MAX_PAGE_BYTES, DatacenterError  # noqa: E402
from quantagent.data.ashare.flow_tables import (  # noqa: E402
    APART, EVENING_FROM, GONE_TOGETHER, JUDGED, LOOK_BACK, MAY_BE_GONE, NEXT_MORNING, PLACES, SHANGHAI_FILE, TABLES, TWICE, UNMEASURED, add_reading, apart, both_exchanges,
    china, days_outside, difference, evening_over, fetch, fill_gap, final_from, lacks, matched, named, normalise, not_recorded, recorded_gone, rows_by_day, shanghai_rows, still_gone,
    windows)
from quantagent.data.ashare.http import RETRY_TRANSIENT, HttpClient  # noqa: E402
from quantagent.data.manifest import build_manifest_for_frame, hash_file  # noqa: E402
from quantagent.factors.fields import panel_hashes, panel_rows  # noqa: E402

RAW = REPO / "runtime/data/u0/flows/_raw"


def main_checkout(repo: Path) -> Path:
    """The checkout that holds the data, when ``repo`` is a worktree of it."""
    mark = repo / ".git"
    return Path(mark.read_text(encoding="utf-8").partition("gitdir:")[2].strip()).parents[2] if mark.is_file() else repo


FLOWS = main_checkout(REPO) / "runtime/data/u0/flows"
#: what is stored since the study; evening and margin measure by it and never write to it
PRESENT = FLOWS / "_raw_present"
CALENDAR = FLOWS.parent / "pit/trading_calendar.parquet"
#: rows that are gone for good, as both reviews have written down; the same file in every branch
CORRECTIONS = REPO / "configs/hybrid_evening_corrections.json"
FIRST_BACK = 5                                   # sessions before the first evening of all: what is stored of them is asked for once more, and so handed on
NOT_FINAL = "not_final"                          # under the folder of fetch: answers that the rules do not take as final yet
NAMED = 20                                       # rows that a reason names; the status and check files hold all
#: sessions drawn at random whose rows are compared with the exchange's own
COMPARED, COMPARED_SEED = 20, 33
#: A host that refuses is left alone: so many questions in a row may be answered with something else than a whole table before the run ends.
MAX_FAILURES = 3
REFUSED = re.compile(r"HTTP (3\d\d|401|403|429|451|456|501|555)\b|a page of words|the answer is a ")      # answers that mean: go away, or: ask elsewhere
MOVED = re.compile(r"vendor declared|duplicate records")      # the table got or lost rows while its pages were read
PACE = 1.0                                       # seconds between two requests to the vendor
#: seconds that an answer is waited for. Measured on 2027-01-02, one page every 3 seconds: most came after 0.3 to 4 seconds, but at any depth some
#: after 8, 14, 24 and 25, and about one in thirteen after more than 30
PATIENCE = 75.0
AGAIN_AFTER = (5.0, 20.0, 60.0)                  # seconds before a page without an answer is asked for again: the fourth failure of one page ends the run
TOGETHER, AMONG = 6, 100                         # so does this number of pages without an answer: of an evening altogether, of fetch and margin, which ask hundreds, among the last 100 requests
LONGEST = 24 * 60.0                              # seconds after which the last answer of an evening's reading has to be there: slow answers alone could take an hour and a half
VENDOR = "datacenter-web.eastmoney.com"
NOT_ASKED = "not asked, the source failed before"                            # the evening's command reads these words
#: what the status says of a table whose question failed, by the words of the failure
NOT_READ = ((NOT_ASKED, NOT_ASKED), ("the last one: refused: ", "the source refused"), (": did not answer: ", "the source did not answer"), ("stopped: this reading has taken", "the time of this reading was over"))
PACE_OF_A_DAY, FAILURES_OF_A_DAY = 3.0, 2        # the same for evening and margin, when nothing else is said
SHANGHAI_PAUSE = 3.0                             # seconds between two files of the exchange
#: one process at a time asks the vendor, whatever folder it writes to and from whichever checkout it runs
HOST_LOCK = FLOWS / ".datacenter-web.eastmoney.com.lock"
#: how an access for collecting is marked: answers or inputs are stored, nothing is evaluated
INPUTS_ONLY = "input_collection_no_evaluation"
ACCESS = "access_log.jsonl"
OF_A_CHECK = "margin-whole"                      # in the names of the answers of a monthly check: they are no readings of an evening
MEASURED_FROM = 5                                # sessions before the 70 days of a check, of which the newest stored one measures the first
ASKED_AGAIN = 20                                 # sessions of margin that ``again`` asks for
AHEAD = pd.Timedelta(days=15)                    # notices that are public on an evening may be dated so much later: no row of them is used, only when it was entered


def store(path: Path, rows: list, table: str, **more: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} is there; an answer is never overwritten")
    partial = path.with_name(f".{path.name}.tmp")
    answer = {"report": TABLES[table].report, "columns": list(TABLES[table].columns), "retrieved_at": china_now().isoformat(), **more,
              "rows": [[row[name] for name in TABLES[table].columns] for row in rows]}
    partial.write_bytes(gzip.compress(json.dumps(answer, ensure_ascii=False, separators=(",", ":")).encode(), 6, mtime=0))
    os.replace(partial, path)


def stored(path: Path, table: str) -> dict:
    """An answer as it was stored: ``rows`` by the vendor's names, and ``retrieved_at``."""
    answer = json.loads(gzip.decompress(path.read_bytes()))
    if answer["report"] != TABLES[table].report or answer["columns"] != list(TABLES[table].columns):
        raise SystemExit(f"{path} answers another question than the program asks today")
    return {**answer, "rows": [dict(zip(answer["columns"], row)) for row in answer["rows"]]}


def write_down(path: Path, said: dict) -> None:
    """A status or check file: there as a whole or not at all, and never overwritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} is there; what was said is never overwritten")
    partial = path.with_name(f".{path.name}.tmp")
    partial.write_text(json.dumps(said, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(partial, path)


def read_down(path: Path) -> dict:
    try:
        said = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SystemExit(f"{path} is broken or empty ({exc}): look at it, move it away and ask again") from exc
    if not isinstance(said, dict) or not {"day", "complete"} <= set(said):
        raise SystemExit(f"{path} is no status or check file: look at it, move it away and ask again")
    return said


def answer_path(raw: Path, table: str, window: tuple[str, str]) -> Path:
    return raw / table / f"{'_'.join(dict.fromkeys(window))}.json.gz"


def shanghai_days(sessions: pd.DatetimeIndex, start: str, end: str) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
    """(sessions to fill from the exchange's own file, sessions to compare with it)"""
    inside = sessions[(sessions >= start) & (sessions <= end)]
    lacking = inside.isin(pd.DatetimeIndex(TABLES["margin"].gaps))
    others = inside[~lacking]
    drawn = np.random.default_rng(COMPARED_SEED).choice(len(others), min(COMPARED, len(others)), replace=False)
    return list(inside[lacking]), list(others[np.sort(drawn)])


def shanghai_path(raw: Path, day: pd.Timestamp) -> Path:
    return raw / "shanghai" / f"{day:%Y%m%d}.xls"


def fetch_shanghai(client: HttpClient, days: list[pd.Timestamp], raw: Path) -> int:
    for day in (day for day in days if not shanghai_path(raw, day).exists()):
        answer = client.get(SHANGHAI_FILE.format(day=f"{day:%Y%m%d}"), encoding="latin-1")          # lossless for bytes
        try:
            content = (answer.text or "").encode("latin-1") if answer.ok else b""
            rows = shanghai_rows(content)
        except DatacenterError as exc:
            print(f"Shanghai {day.date()}: {answer.error or exc}; stopped", flush=True)
            return 4
        path = shanghai_path(raw, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_name(f".{path.name}.tmp").write_bytes(content)
        os.replace(path.with_name(f".{path.name}.tmp"), path)
        print(f"Shanghai {day.date()}: {len(rows)} rows", flush=True)
        time.sleep(SHANGHAI_PAUSE)
    return 0


class Stopped(DatacenterError):
    """The vendor refused or did not answer: nothing more is asked in this run."""


class Vendor:
    """Asks a page again by itself when no answer came, and keeps those before it. Stops at a refusal, at the fourth failure of one page, at
    TOGETHER pages without an answer, and at ``most`` questions in a row that were answered with something else than a whole table.

    ``among``: of how many last requests the TOGETHER are counted, None: of all. ``longest``: seconds after which the last answer has to be there."""

    def __init__(self, pace: float = PACE, most: int = MAX_FAILURES, among: int | None = None, longest: float | None = None) -> None:
        http.HOST_MIN_INTERVAL[VENDOR] = pace
        self.most, self.among, self.longest = most, among, longest
        self.client = HttpClient(timeout=PATIENCE, max_attempts=1, follow_redirects=False, max_bytes=MAX_PAGE_BYTES)
        self.failures = self.requests = 0
        self.silent: list[int] = []                  # the numbers of the requests without an answer
        self.begun = time.monotonic()

    def _in_time(self, wait: float = 0.0) -> None:
        if self.longest is not None and time.monotonic() - self.begun + wait + PATIENCE > self.longest:
            raise Stopped(f"stopped: this reading has taken {(time.monotonic() - self.begun) / 60:.0f} minutes, and another page could end after the {self.longest / 60:.0f} that it may take")

    def get_json(self, url: str, params: dict, **how):
        for wait in (*AGAIN_AFTER, None):
            self._in_time()
            self.requests += 1
            answer = self.client.get_json(url, params=params, **how)
            half = (answer.error or "").startswith("json decode") and (answer.text or "").lstrip()[:1] in ("", "{")      # cut off, or nothing at all
            if (answer.error or "").startswith("json decode") and not half:
                answer.error = f"a page of words instead of data: {answer.error}"
            if answer.ok or REFUSED.search(answer.error or "") or not (half or answer.retry_class == RETRY_TRANSIENT):
                return answer
            self.silent.append(self.requests)
            what = f"{params['reportName']} {params['filter']} page {params['pageNumber']}: did not answer: {answer.retry_class} {answer.error}"
            if wait is None:
                raise Stopped(f"stopped after {len(AGAIN_AFTER) + 1} failures in a row, the last one: {what}")
            if sum(self.among is None or n > self.requests - self.among for n in self.silent) >= TOGETHER:
                raise Stopped(f"stopped after {TOGETHER} failures {f'among the last {self.among} requests' if self.among else 'altogether'}, the last one: {what}")
            print(f"{what}; this page is asked for again in {wait:.0f} seconds", flush=True)
            self._in_time(wait)
            time.sleep(wait)

    def ask(self, name: str, window: tuple[str, str], **how) -> list[dict]:
        moved = False
        while True:
            try:
                rows = fetch(self, TABLES[name], *window, **how)
            except Stopped as exc:
                print(f"{name} {window[0]}: {exc}", flush=True)
                raise
            except DatacenterError as exc:
                print(f"{name} {window[0]}: {exc}", flush=True)
                if refused := REFUSED.search(str(exc)):
                    print(f"REFUSED BY {VENDOR}: {refused[1] or 'words-instead-of-data'}", flush=True)       # one word: the commands that run this one read the line
                    raise Stopped(f"stopped after {self.failures + 1} failures in a row, the last one: refused: {exc}") from exc
                if MOVED.search(str(exc)) and not moved:
                    moved = True
                    continue
                self.failures += 1
                if self.failures >= self.most:
                    raise Stopped(f"stopped after {self.failures} failures in a row, the last one: {exc}") from exc
                raise                                    # an answer, but not a whole one: another run may ask again
            else:
                self.failures = 0
                return rows


def unsettled(raw: Path, d: str, rows: dict[str, int], began: pd.Timestamp, sessions: pd.DatetimeIndex) -> str:
    """Why a session of margin is not final yet: it has fewer rows than the newest one stored before it, and no reading from the fifth session
    after it on has confirmed the number. What fetch read and did not store lies under NOT_FINAL: that is what it is compared with."""
    here = sessions.get_loc(pd.Timestamp(d))
    before = next((day for day in (f"{x.date()}" for x in reversed(sessions[max(0, here - JUDGED):here])) if answer_path(raw, "margin", (day, day)).exists()), None)
    if before is None:
        return ""
    over, runs = evening_over(pd.Timestamp(d), sessions), []
    for path in sorted((raw / NOT_FINAL / "margin").glob(f"{d}_*.json.gz")):
        at = pd.Timestamp(stored(path, "margin")["began"])
        add_reading(runs, rows_of_session(path, d), at, at, over)
    add_reading(runs, rows, began, began, over)
    return "; ".join(lacks("margin", {"margin": {d: runs}}, pd.Timestamp(d), pd.Timestamp(d), sessions,
                           stood={before: rows_of_session(answer_path(raw, "margin", (before, before)), before)}).values())


def fetch_all(names: list[str], wanted: dict[str, list[tuple[str, str]]], raw: Path, shanghai: list[pd.Timestamp], vendor: Vendor,
              sessions: pd.DatetimeIndex | None = None) -> int:
    """``sessions``: where the answers are to be final ones; then a session of margin has to have as many rows as the rules ask."""
    lost = 0
    for name in names:
        missing = [w for w in wanted[name] if not answer_path(raw, name, w).exists()]
        print(f"{name}: {len(missing)} answers to fetch", flush=True)
        for done, window in enumerate(missing, 1):
            began = china_now()
            try:
                rows = vendor.ask(name, window)
            except Stopped as exc:
                print(exc, flush=True)
                return 4
            except DatacenterError:
                lost += 1
                continue
            if TABLES[name].by_session and not both_exchanges(counts := rows_by_day(TABLES[name], rows).get(window[0], dict.fromkeys(PLACES, 0))):
                print(f"{name} {window[0]}: {counts}, one exchange has no row: this is not the whole session and is not stored, ask again later", flush=True)
                lost += 1
                continue
            if TABLES[name].by_session and sessions is not None and (why := unsettled(raw, window[0], counts, began, sessions)):
                store(raw / NOT_FINAL / name / f"{window[0]}_{began:%Y-%m-%dT%H%M%S}.json.gz", rows, name, began=began.isoformat())
                print(f"{name} {window[0]}: {why}; not stored as final", flush=True)
                lost += 1
                continue
            store(answer_path(raw, name, window), rows, name)
            if done % 100 == 0 or done == len(missing):
                print(f"{name}: {done} of {len(missing)}, now {window[0]}, {len(rows)} rows", flush=True)
    if "margin" in names:
        lost += fetch_shanghai(vendor.client, shanghai, raw)
    return 4 if lost else 0


def again(names: list[str], start: str, end: str, raw: Path, out: Path, vendor: Vendor) -> int:
    """Asks what ``raw`` holds of the period once more and compares the two answers row by row."""
    wanted = {}
    for name in names:
        held = [tuple((path.name.removesuffix(".json.gz").split("_") * 2)[:2]) for path in sorted((raw / name).glob("*.json.gz"))]
        held = [window for window in held if window[0] >= start and window[1] <= end]
        if TABLES[name].by_session:
            held = [held[i] for i in np.sort(np.random.default_rng(COMPARED_SEED).choice(len(held), min(ASKED_AGAIN, len(held)), replace=False))]
        wanted[name] = held
    code = fetch_all(names, wanted, out, [], vendor)
    said = {name: difference(TABLES[name], [(stored(answer_path(raw, name, w), name), stored(answer_path(out, name, w), name))
                                            for w in wanted[name] if answer_path(out, name, w).exists()]) for name in names}
    (out / f"differences_{china_now():%Y-%m-%dT%H%M%S}.json").write_text(json.dumps(said, indent=1, ensure_ascii=False))
    for name, one in said.items():
        print(name, {key: value for key, value in one.items() if key != "examples"})
    return code


def china_now() -> pd.Timestamp:
    """Whole seconds: the program that reads the status file takes times written as 2027-01-07T22:31:00+08:00 and no others."""
    return pd.Timestamp.now(tz="Asia/Shanghai").floor("s")


class Reading(NamedTuple):
    path: Path
    window: tuple[str, str]
    began: pd.Timestamp
    ended: pd.Timestamp
    rows: list


def days_of(path: str) -> list[str]:
    """First and last day of what an answer of an evening was asked for, from its name; the first date of the name is the evening's."""
    return re.findall(r"\d{4}-\d\d-\d\d", path.rpartition("/")[2])[1:]


def written(path: Path, name: str) -> Reading:
    answer, window = stored(path, name), days_of(path.name)
    began, ended = (pd.Timestamp(answer[at]).tz_convert("Asia/Shanghai") for at in ("began", "retrieved_at"))
    return Reading(path, (window[0], window[-1]), began.floor("s"), ended.ceil("s"), answer["rows"])


def ask_and_store(vendor: Vendor, name: str, window: tuple[str, str], folder: Path, label: str, stamp: str, **how) -> Reading:
    began = china_now()
    path = folder / f"{label}_{'_'.join(dict.fromkeys(window))}_{stamp}.json.gz"
    store(path, vendor.ask(name, window, **how), name, began=began.isoformat())
    return written(path, name)


def first_day(sessions: pd.DatetimeIndex, day: pd.Timestamp) -> pd.Timestamp:
    """Since when the event tables are asked for: 70 days, and every session that the evening says something about."""
    return min(day - LOOK_BACK, sessions[max(0, sessions.get_loc(day) + 1 - JUDGED)])


def rows_of_session(path: Path, d: str) -> dict[str, int]:
    return rows_by_day(TABLES["margin"], stored(path, "margin")["rows"]).get(d, dict.fromkeys(PLACES, 0))


def margin_that_stood(out: Path, until: str) -> dict[str, Path]:
    """By session the newest answer of margin that was judged: of an evening whose margin was whole, or of a whole check."""
    stood, said = {}, [path for kind in ("status", "whole") for path in out.glob(f"*/*_{kind}_*.json") if path.name[:10] <= until]
    for path in sorted(said, key=lambda path: (path.parent.name, path.name[-11:])):
        one = read_down(path)
        margin = one["tables"]["margin"] if "tables" in one else {"complete": one["complete"], "files": [x["file"] for x in one["sessions"].values()]}
        if margin["complete"]:
            stood |= {days_of(name)[0]: out / name for name in margin["files"]}
    return stood


def corrections(day: pd.Timestamp) -> dict:
    try:
        return recorded_gone(json.loads(CORRECTIONS.read_text(encoding="utf-8")), day)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{CORRECTIONS}: {exc}") from exc


def asked_at(path: str | Path) -> tuple[str, str]:
    """When the call began that stored an answer, from its name: the day of the folder and the time."""
    path = Path(path)
    return path.parent.name, path.name[-14:-8]


class Gone:
    """Of one table the rows that were stored once and that the source did not show when it was last asked, whichever evening lost them.

    Known from the newest of the status and check files ``said``, and from the answers of evenings up to ``until`` that came after it. What
    was never read under ``out`` is held against the answers under ``raw``. ``rows``: by session of margin, for the other tables as a
    whole; ``after``: the same after each of those later answers."""

    def __init__(self, name: str, out: Path, raw: Path, said: list[dict], until: str) -> None:
        self.name, self.table, self.out, self.raw, self.until = name, TABLES[name], out, raw, until
        self.last, self.rows, self.after = {}, {}, {}
        for one in said:
            for path in one.get("last read", []):
                part = self._part(path)
                if part not in self.last or asked_at(path) > asked_at(self.last[part]):
                    self.last[part], self.rows[part] = path, [gone for gone in one["rows gone"] if part in ("", self._day(gone))]
        for path in sorted(out.glob(f"*/*_{name}_*.json.gz"), key=asked_at):
            own, part = path.relative_to(out).as_posix(), self._part(path.as_posix())
            if path.name[:10] <= until and (part not in self.last or asked_at(own) > asked_at(self.last[part])):
                one = written(path, name)
                self.read(own, one.rows, one.began)

    def _part(self, path: str) -> str:
        return days_of(path)[0] if self.table.by_session else ""

    def _day(self, gone: dict) -> str:
        return str(gone["content"][self.table.date])[:10]

    def _before(self, part: str) -> list[dict]:
        """The answer before. Of ``raw`` every row that an answer there has: two may cover the same days, and then a row is one row."""
        if part in self.last:
            return stored(self.out / self.last[part], self.name)["rows"]
        since = f"{(pd.Timestamp(self.until) - LOOK_BACK).date()}"
        paths = [answer_path(self.raw, self.name, (part, part))] if part else [
            path for path in sorted((self.raw / self.name).glob("*.json.gz")) if path.name.removesuffix(".json.gz")[-10:] >= since and path.name[:10] <= self.until]
        rows = []
        for answer in sorted((stored(path, self.name) for path in paths if path.exists()), key=lambda answer: pd.Timestamp(answer["retrieved_at"])):
            rows = answer["rows"] + matched(self.table, rows, answer["rows"])[0]
        return rows

    def read(self, path: str, rows: list[dict], began: pd.Timestamp) -> None:
        """Goes on with the next answer, which lies at ``path`` under ``out``."""
        part, first, last = self._part(path), min(days_of(path)), max(days_of(path))
        before = [row for row in self._before(part) if first <= str(row[self.table.date])[:10] <= last]
        gone = [one for one in self.rows.get(part, []) if self._day(one) >= first]
        self.rows[part] = self.after[path] = still_gone(self.table, before, gone, rows, began.isoformat())
        self.last[part] = path

    def _all(self) -> list[dict]:
        return sorted((one for part in self.rows.values() for one in part), key=lambda one: (self._day(one), one["row"]))

    def counted(self, recorded: dict, rows: list[dict] | None = None) -> list[dict]:
        """Those of the last 70 days before ``until`` of which no record says that the source corrected itself."""
        return not_recorded(self._recent(self._all() if rows is None else rows), recorded[self.name])

    def _recent(self, rows: list[dict]) -> list[dict]:
        since = f"{(pd.Timestamp(self.until) - LOOK_BACK).date()}"
        return [one for one in rows if since <= self._day(one) < self.until]

    def taken_out(self, recorded: dict) -> list[dict]:
        """The rows of the last 70 days that do not count, because both reviews have recorded that the source corrected itself."""
        counted, out = {id(one) for one in self.counted(recorded)}, {}
        for one in self._recent(self._all()):
            if id(one) not in counted:
                out.setdefault(tuple(sorted(one["key"].items())), {"table": self.name, "session": self._day(one), "key": one["key"], "rows": 0})["rows"] += 1
        return list(out.values())

    def too_many(self, recorded: dict, of_an_evening: bool = True) -> list[str]:
        """Why so many rows are gone that the table is not complete: those that no whole evening and no check has passed on, and all together."""
        counted = self.counted(recorded)
        fresh = [one for one in counted if "passed" not in one] if of_an_evening else []
        return [f"{len(rows)} rows {what}, more than {most}, until {CORRECTIONS.name} holds the record of both reviews: " + ", ".join(one["row"] for one in rows[:NAMED])
                + (f" and {len(rows) - NAMED} more" if len(rows) > NAMED else "")
                for rows, most, what in ((fresh, MAY_BE_GONE, "that were stored before are gone since the last whole evening"),
                                         (counted, GONE_TOGETHER, f"of the last {LOOK_BACK.days} days are gone together")) if len(rows) > most]

    def said(self, passed: str | None) -> dict:
        """What the next evening needs. ``passed``: the day whose whole evening takes the rows as gone; later evenings count them only together."""
        since = f"{(pd.Timestamp(self.until) - LOOK_BACK).date()}"
        return {"rows gone": [{**({"passed": passed} if passed else {}), **one} for one in self._all() if self._day(one) >= since], "last read": [path for part, path in sorted(self.last.items()) if not part or part >= since]}


class Evening:
    """What is known on the evening of ``day``, from the files under ``out`` alone: its own readings, the last status of the evenings
    before, and the last whole check of margin; and from the answers under ``raw`` how many rows margin had before the first evening.
    The same files always give the same answer."""

    def __init__(self, sessions: pd.DatetimeIndex, day: pd.Timestamp, out: Path, raw: Path) -> None:
        self.sessions, self.day, self.out, self.raw, self.here, self.over = sessions, day, out, raw, sessions.get_loc(day), evening_over(day, sessions)
        self.judged = sessions[max(0, self.here + 1 - JUDGED):self.here + 1]
        status = [path for path in out.glob("*/*_status_*.json") if path.name[:10] < f"{day.date()}"]
        status.sort(key=lambda path: (path.name[:10], path.parent.name, path.name), reverse=True)
        self.recorded, before = corrections(day), {name: [] for name in TABLES}
        self.held, self.readings = {}, {name: {} for name in TABLES}       # by table: the last evening whose reading was whole; the readings before tonight
        #: rows of the sessions of margin that may measure others: the newest under ``raw``, those judged before, those of the check
        older = [(f"{d.date()}", path) for d in reversed(sessions[(sessions >= first_day(sessions, day)) & (sessions < day)])
                 if (path := answer_path(raw, "margin", (f"{d.date()}",) * 2)).exists()][:FIRST_BACK + 1]
        self.stored = {d: rows_of_session(path, d) for d, path in older}
        self.stood = dict(self.stored)
        for path in status:
            said = read_down(path)
            if path == status[0]:
                before = {name: [table] for name, table in said["tables"].items()}
                self.stood |= {d: one["readings"][-1]["rows"] for d, one in said["tables"]["margin"]["sessions"].items() if one["published"]}
                self.readings = {name: {d: one["readings"] for d, one in table["sessions"].items() if d >= f"{self.judged[0].date()}"} for name, table in said["tables"].items()}
            self.held |= {name: {**table, "day": said["day"]} for name, table in said["tables"].items() if table["complete"] and name not in self.held}
            if len(self.held) == len(TABLES):
                break
        checks = [read_down(path) for path in sorted(out.glob("*/*_whole_*.json")) if path.name[:10] <= f"{day.date()}"]
        checks = [check for check in checks if pd.Timestamp(check["began"]) < china(day, EVENING_FROM)]      # a later one goes on with the next evening
        self.gone = {name: Gone(name, out, raw, before[name] + (checks if name == "margin" else []), f"{day.date()}") for name in TABLES}
        checks = [check for check in checks if check["complete"]]
        self.check = max(checks, key=lambda check: pd.Timestamp(check["began"]), default=None)
        #: its files go on until an evening with a whole reading has handed them on
        self.new_check = self.check is not None and self.held.get("margin", {}).get("checked whole") != self.check["began"]
        #: sessions of margin that lie further back than an evening reads, and that it therefore can only name
        self.out_of_reach: list[str] = []
        self.margin_days = self._margin_days()
        for d, one in (self.check["sessions"].items() if self.new_check else ()):
            self._add("margin", d, one["rows"], pd.Timestamp(self.check["began"]), pd.Timestamp(self.check["ended"]))
            self.stood[d] = one["rows"]
        self.tonight = {name: self._tonight(name) for name in TABLES}
        for name, found in self.tonight.items():
            for one in found:
                counts = rows_by_day(TABLES[name], one.rows)
                for d in (f"{d.date()}" for d in self.judged if one.window[0] <= f"{d.date()}" <= one.window[1]):
                    self._add(name, d, counts.get(d, dict.fromkeys(PLACES, 0)), one.began, one.ended)
        entries = [row["EITIME"] for one in self.tonight["holders"][-1:] for row in one.rows + self._ahead(one)]
        self.newest_entry = pd.to_datetime(pd.Series(entries, dtype="string").str[:19]).max() if entries else None

    def _add(self, name: str, d: str, rows: dict[str, int], began: pd.Timestamp, ended: pd.Timestamp) -> None:
        add_reading(self.readings[name].setdefault(d, []), rows, began, ended, evening_over(pd.Timestamp(d), self.sessions))

    def _margin_days(self) -> list[pd.Timestamp]:
        """The session before, whose numbers the evening takes, and the one before that; and all since the newest that was handed on, in the
        files of a whole evening or of a whole check. A session that an evening read without being whole was not handed on. Before the
        first whole evening: all since the newest that is stored, or since the first that an evening read, and what is stored of the last
        FIRST_BACK sessions: stored is not handed on."""
        handed = [days_of(path)[0] for path in self.held.get("margin", {}).get("files", [])] + (list(self.check["sessions"]) if self.check else [])
        recent = [d for d in sorted(self.stored) if pd.Timestamp(d) >= self.sessions[max(0, self.here - FIRST_BACK)]]
        since = [max(handed)] if handed else [*sorted(self.stored)[-1:], *recent[:1], *sorted(d for d, runs in self.readings["margin"].items() if runs)[:1]]
        days = self.sessions[(self.sessions >= min([self.sessions[self.here - 2], *map(pd.Timestamp, since)])) & (self.sessions < self.day)]
        days = [d for d in days if f"{d.date()}" not in TABLES["margin"].gaps]
        self.out_of_reach = [f"{d.date()}" for d in days if d < self.judged[0] and f"{d.date()}" not in handed and not answer_path(self.raw, "margin", (f"{d.date()}",) * 2).exists()]
        return [d for d in days if d >= self.judged[0]]

    def _tonight(self, name: str) -> list[Reading]:
        found = [written(path, name) for path in self.out.glob(f"*/{self.day.date()}_{name}_*.json.gz")]
        return sorted((one for one in found if one.began >= china(self.day, EVENING_FROM)), key=lambda one: one.began)

    def _paths_ahead(self, one: Reading) -> list[Path]:
        return list(one.path.parent.glob(f"{self.day.date()}_holders-ahead_*_{one.path.name[-14:]}"))

    def _ahead(self, one: Reading) -> list:
        return [row for path in self._paths_ahead(one) for row in written(path, "holders").rows]

    def answered(self, name: str) -> bool:
        """Whether this evening holds a whole answer of the table: of margin one of each session, of holders one with the days ahead."""
        found = self.tonight[name]
        if name == "margin":
            return {f"{d.date()}" for d in self.margin_days} <= {one.window[0] for one in found}
        return any(self._paths_ahead(one) for one in found) if name == "holders" else bool(found)

    def failures(self, name: str) -> int:
        """In how many readings of this evening a question of the table failed, since the last one that answered all of them."""
        n = 0
        for path in sorted(self.out.glob(f"*/{self.day.date()}_status_*.json")):
            said = read_down(path)
            if pd.Timestamp(said["retrieved_at"]) < china(self.day, EVENING_FROM):
                continue
            failed = said["tables"][name].get("failed", [])
            if any(not one.endswith(NOT_ASKED) for one in failed):
                n += 1
            elif not failed and list(path.parent.glob(f"{self.day.date()}_{name}_*_{path.stem[-6:]}.json.gz")):
                n = 0
        return n

    def turn(self, name: str) -> tuple[int, bool]:
        """The smallest is asked first: a table of which the evening holds no whole answer, and last of all one that failed in two readings."""
        n = self.failures(name)
        return n if n >= 2 else 0, self.answered(name)

    def margin_in_turn(self) -> list[pd.Timestamp]:
        """First what was read least often tonight, so that a slow evening comes round to every session; of these the last one, which is the one that counts."""
        read = collections.Counter(one.window[0] for one in self.tonight["margin"])
        return sorted(self.margin_days, key=lambda d: (read[f"{d.date()}"], d != self.sessions[self.here - 1]))

    def lacks(self, name: str, session: pd.Timestamp) -> dict[str, str]:
        return lacks(name, self.readings, session, self.day, self.sessions, self.newest_entry, self.stood)

    def fresh(self, name: str, one: Reading) -> list[str]:
        """The rows that were gone when ``one`` was read and that no whole evening passed on."""
        gone = self.gone[name]
        return sorted(x["row"] for x in gone.counted(self.recorded, gone.after.get(one.path.relative_to(self.out).as_posix(), [])) if "passed" not in x)

    def whole(self, name: str, found: list[Reading], held: list | None, until: str, last: pd.Timestamp) -> dict:
        """Whether the newest of ``found`` stands: rows that are gone since the last whole evening have to be gone in an earlier reading of
        tonight too, half an hour before. ``held``: the answers of that evening, which reach to the day ``until``. For days that nobody has stored, an earlier reading of tonight takes its place, half an hour before; of
        margin it has to have the same rows. A reading from after the evening and one from before its end do not stand for each other."""
        table, now = TABLES[name], found[-1]
        since = max(f"{(self.day - LOOK_BACK).date()}", now.window[0])
        first = next((one for one in reversed(found[:-1]) if now.began >= one.ended + APART and (one.began < self.over) == (now.began < self.over)), None)
        unread = [d for d in self.sessions if max(since, now.window[0]) <= f"{d.date()}" < f"{last.date()}" and (held is None or f"{d.date()}" > until)]

        def part(rows: list, old: bool) -> list:
            return [row for row in rows if str(row[table.date])[:10] >= since and (held is not None and str(row[table.date])[:10] <= until) is old]
        _, changed, came = matched(table, part(held or [], True), part(now.rows, True))
        lost = self.fresh(name, now)
        why = ""
        if unread and first is None:
            why = f"{len(unread)} sessions were not stored before, since {unread[0].date()}: a second reading, {APART.seconds // 60} minutes after this one, takes their place"
        elif first and (fell_out := matched(table, part(first.rows, False), part(now.rows, False))[0]):
            why = f"rows of the reading before are gone, e.g. {named(table, fell_out[0])}"
        elif first and table.by_session and matched(table, part(first.rows, False), part(now.rows, False))[2]:
            why = f"{since}: more rows than in the reading before"
        elif 0 < len(lost) <= MAY_BE_GONE and (first is None or lost != self.fresh(name, first)):
            why = f"{len(lost)} rows that were stored before are gone, and no second reading agrees yet: {', '.join(lost)}"
        return {"why not": why, "came": came, "began": first.began if first and unread else now.began,
                "changed": [{"row": named(table, old), **{column: [old[column], new[column]] for column in table.columns if old[column] != new[column]}} for old, new in changed]}

    def table(self, name: str, failed: list[str], now: pd.Timestamp) -> dict:
        """What the evening says of one table."""
        table, found, held = TABLES[name], self.tonight[name], self.held.get(name)
        last = self.sessions[self.here - 1] if table.by_session else self.day
        days = [d for d in self.judged if f"{d.date()}" in self.readings[name] or d in self.margin_days] if table.by_session else list(self.judged)
        parts, files, why = [], [], []
        if table.by_session:
            kept = {days_of(path)[0]: path for path in (held or {}).get("files", [])}
            if self.new_check:
                kept |= {d: one["file"] for d, one in self.check["sessions"].items()}
                files = [path for d, path in kept.items() if d in self.check["sessions"] and pd.Timestamp(d) not in self.margin_days]
            why += [f"{d.date()}: {'; '.join(dict.fromkeys(few.values()))}" for d in self.margin_days if f"{d.date()}" in self.readings[name] and (few := self.lacks(name, d))]
            if self.out_of_reach:
                why.append(f"{len(self.out_of_reach)} sessions since {self.out_of_reach[0]} lie further back than an evening reads, to {self.out_of_reach[-1]}: they are missing until fetch has stored them")
            for d in self.margin_days:
                mine, old = [one for one in found if one.window[0] == f"{d.date()}"], kept.get(f"{d.date()}")
                if mine:
                    parts.append(self.whole(name, mine, written(self.out / old, name).rows if old else None, f"{d.date()}", last))
                    files.append(mine[-1].path.relative_to(self.out).as_posix())
                else:
                    why.append(f"{d.date()} was not read")
        elif found:
            parts = [self.whole(name, found, [row for path in held["files"] for row in written(self.out / path, name).rows] if held else None, held["day"] if held else "", last)]
            files = [found[-1].path.relative_to(self.out).as_posix()]
        elif not failed:
            why.append(f"no reading began at {EVENING_FROM.components.hours}:00 or later")
        why += [one["why not"] for one in parts if one["why not"]] + self.gone[name].too_many(self.recorded)
        if failed and (why or not found):                                    # a table that is complete without this reading stays so
            why.insert(0, next((words for sign, words in NOT_READ if sign in failed[0]), f"no whole answer came: {failed[0]}"))
        late = bool(found) and found[-1].began >= self.over                  # it may fill the table, and says its own hour
        began = min((one["began"] for one in parts if not late or one["began"] >= self.over), default=now)
        run = (self.readings[name].get(f"{self.day.date()}") or [None])[-1]
        if name in TWICE and found and apart(run):
            began = pd.Timestamp(run["first began"])
        sessions = {f"{d.date()}": {"published": not (reasons := self.lacks(name, d)), "why": "; ".join(dict.fromkeys(reasons.values())),
                                    "readings": self.readings[name].get(f"{d.date()}", [])} for d in days}
        changed = [row for one in parts for row in one["changed"]]
        said = {"complete": not why, **({"why not": "; ".join(why)} if why else {}), "began": began.isoformat(), "from": min((days_of(path)[0] for path in files), default=None),
                "files": files, "gone": [one["row"] for one in self.gone[name].counted(self.recorded)], "gone but recorded": self.gone[name].taken_out(self.recorded),
                "changed": changed, "came": sum(one["came"] for one in parts), "sessions": sessions,
                **self.gone[name].said(None if why else f"{self.day.date()}"),
                **({"failed": failed} if failed else {}), **({"newest entry": None if self.newest_entry is None else self.newest_entry.tz_localize("Asia/Shanghai").isoformat()} if name == "holders" else {}),
                **({"checked whole": self.check["began"]} if table.by_session and self.check else {})}
        open_ = self.lacks(name, last)
        said["settled"] = said["complete"] and not open_ and not late
        if not said["settled"]:
            waits = said["complete"] and list(open_) == ["SH"] and now < china(self.day, NEXT_MORNING)
            then = china(self.day, NEXT_MORNING) if waits else max([now, *(one.ended for one in found)]) + APART
            said["ask again from"] = then.isoformat() if then < self.over else None      # None: nothing settles the day any more
        return said


def evening(names: list[str], sessions: pd.DatetimeIndex, day: pd.Timestamp, out: Path, raw: Path, vendor: Vendor) -> int:
    """Adds one reading of the tables that are not settled yet, those first of which this evening holds no whole answer, and says what is known then."""
    now = china_now()
    last, folder, stamp = f"{day.date()}", out / f"{now.date()}", f"{now:%H%M%S}"
    known, failed, begun, stopped = Evening(sessions, day, out, raw), {name: [] for name in TABLES}, time.monotonic(), False
    names = [name for name in sorted(names, key=known.turn) if not known.table(name, [], now)["settled"]]
    if names and (later := max((path.name for path in out.glob("*/*.json.gz")), default=""))[:10] > last:
        print(f"{last} is not asked for: {out} holds an answer of a later session, {later}, and rows that are gone since then would not be missed")
        return 2
    for name in names:
        since = f"{first_day(sessions, day).date()}"
        questions = [(name, (f"{d.date()}",) * 2) for d in known.margin_in_turn()] if name == "margin" else [(name, (since, last))]
        if name == "holders":
            questions.append(("holders-ahead", tuple(f"{(day + n).date()}" for n in (pd.Timedelta(days=1), AHEAD))))
        for label, window in questions:
            if stopped:
                failed[name].append(f"{window[0]}: {NOT_ASKED}")
                continue
            try:
                ask_and_store(vendor, name, window, folder, f"{last}_{label}", stamp)
            except DatacenterError as exc:
                stopped = isinstance(exc, Stopped)
                failed[name].append(f"{window[0]}: {exc}")
    known, now = Evening(sessions, day, out, raw), china_now()
    said = {name: known.table(name, failed[name], now) for name in TABLES}
    complete = all(one["settled"] for one in said.values())
    write_down(folder / f"{last}_status_{stamp}.json", {"day": last, "complete": complete, "retrieved_at": now.isoformat(), "requests": vendor.requests,
                                                        "without an answer": len(vendor.silent), "seconds": round(time.monotonic() - begun, 1), "tables": said})
    for name, one in said.items():
        missing = {d: what["why"] for d, what in one["sessions"].items() if not what["published"]}
        then = "settled" if one["settled"] else f"ask again from {one['ask again from']}" if one["ask again from"] else f"not settled, and the evening ends at {known.over:%Y-%m-%d %H:%M}"
        print(f"{name}: {then} {one.get('why not', '')} {missing or ''} {failed[name] or ''}", flush=True)
    print(f"{vendor.requests} requests, {time.monotonic() - begun:.0f} seconds")
    return 0 if complete else 4


def margin_whole(sessions: pd.DatetimeIndex, day: pd.Timestamp, out: Path, raw: Path, vendor: Vendor) -> int:
    """Every session of margin of the 70 days before ``day`` once more, compared with the newest answer that was judged under ``out`` or is stored under ``raw``.

    Changed numbers are named and go on with the next evening. Rows that are gone are read twice in a row; of all 70 days together ten may
    be gone, whichever evening or check lost them. More, or a session that could not be read, and it does not count as a check. Every session has to have as many
    rows as the rules ask, by the one before. A session that nobody has stored has to be read by two calls, half an hour apart, with the same rows."""
    now, recorded = china_now(), corrections(day)
    table, last, folder, stamp, begun = TABLES["margin"], f"{day.date()}", out / f"{now.date()}", f"{now:%H%M%S}", time.monotonic()
    judged = margin_that_stood(out, last)
    status = sorted((path for path in out.glob("*/*_status_*.json") if path.name[:10] <= last), key=lambda path: (path.name[:10], path.parent.name, path.name))
    ledger = Gone("margin", out, raw, [read_down(path)["tables"]["margin"] for path in status[-1:]] + [read_down(path) for path in out.glob("*/*_whole_*.json") if path.name[:10] <= last], last)

    def ask(d: str, stamp: str) -> Reading:
        one, before = ask_and_store(vendor, "margin", (d, d), folder, f"{last}_{OF_A_CHECK}", stamp), {id(x) for x in ledger.rows.get(d, [])}
        ledger.read(one.path.relative_to(out).as_posix(), one.rows, one.began)
        for lost in (x for x in ledger.rows[d] if id(x) not in before):
            lost["passed"] = last                    # no evening lost it: it counts among those together only
        return one

    def held(d: str) -> Path | None:
        return judged.get(d) or next((path for path in [answer_path(raw, "margin", (d, d))] if path.exists()), None)
    days = [f"{d.date()}" for d in sessions[(sessions >= day - LOOK_BACK) & (sessions < day)] if f"{d.date()}" not in table.gaps]
    before = next((d for d in (f"{d.date()}" for d in reversed(sessions[sessions < pd.Timestamp(days[0])][-MEASURED_FROM:])) if held(d)), None)
    stood, runs, said, broken, again_from, ended = {before: rows_of_session(held(before), before)} if before else {}, {}, {}, "", None, now
    for d in days:
        old, why = held(d), ""
        then = stored(old, "margin")["rows"] if old else []
        try:
            one = ask(d, stamp)
            if not old:                              # nobody has stored it: an earlier reading takes its place
                earlier = sorted((found for path in out.glob(f"*/*_margin*_{d}_*.json.gz") if (found := written(path, "margin")).ended + APART <= one.began), key=lambda found: found.began)
                if earlier:
                    first = earlier[-1]
                    old, then = first.path, first.rows
                else:
                    why, again_from = f"nothing is stored to compare it with: a second reading, {APART.seconds // 60} minutes after this one, takes its place", one.ended + APART
            gone, changed, came = matched(table, then, one.rows)
            if held(d) is None and old and (gone or came):
                why = f"{len(gone)} rows of the reading before are gone and {came} came"
                again_from = one.ended + APART
            elif gone:                               # read twice in a row: does the source say the same again?
                one = ask(d, f"{int(stamp) + 1:06d}")
                again, changed, came = matched(table, then, one.rows)
                if sorted(named(table, row) for row in again) != sorted(named(table, row) for row in gone):
                    why = "two readings lack other rows"
                gone = again
        except DatacenterError as exc:
            broken = f"{d}: {exc}"
            break
        ended, rows = one.ended, rows_by_day(table, one.rows).get(d, dict.fromkeys(PLACES, 0))
        for reading in [*(earlier if not held(d) else []), one]:      # of a session that was refused on its evenings: does it still have the same number?
            add_reading(runs.setdefault(d, []), rows_by_day(table, reading.rows).get(d, dict.fromkeys(PLACES, 0)), reading.began, reading.ended, evening_over(pd.Timestamp(d), sessions))
        if held(d):
            stood[d] = rows_by_day(table, then).get(d, dict.fromkeys(PLACES, 0))
        few = lacks("margin", {"margin": runs}, pd.Timestamp(d), day, sessions, stood=stood)
        why = "; ".join([*([why] if why else []), *dict.fromkeys(few.values())])
        said[d] = {"rows": rows, "file": one.path.relative_to(out).as_posix(), "compared with": str(old) if old else None, **({"why not": why} if why else {}),
                   "gone": [named(table, row) for row in gone], "came": came,
                   "changed": [{"row": named(table, a), **{c: [a[c], b[c]] for c in table.columns if a[c] != b[c]}} for a, b in changed]}
    gone, bad = len(ledger.counted(recorded)), {d: one["why not"] for d, one in said.items() if "why not" in one}
    why = "; ".join([*([broken] if broken else []), *(f"{d}: {what}" for d, what in list(bad.items())[:3]), *([f"and {len(bad) - 3} sessions more"] if len(bad) > 3 else []),
                     *ledger.too_many(recorded, of_an_evening=False)])
    write_down(folder / f"{last}_whole_{stamp}.json", {
        "day": last, "complete": not why, "why not": why, "began": now.isoformat(), "ended": ended.isoformat(), "requests": vendor.requests,
        "without an answer": len(vendor.silent), "seconds": round(time.monotonic() - begun, 1), **({"ask again from": again_from.isoformat()} if again_from else {}),
        "gone but recorded": ledger.taken_out(recorded), **ledger.said(None), "sessions": said})
    print(f"{len(said)} of {len(days)} sessions read, {sum(one['compared with'] is None for one in said.values())} of them with nothing to compare; rows gone {gone}, changed "
          f"{sum(len(one['changed']) for one in said.values())}, new {sum(one['came'] for one in said.values() if one['compared with'])}; {vendor.requests} requests, "
          f"{time.monotonic() - begun:.0f} seconds {why}{f'; ask again from {again_from}' if again_from else ''}")
    return 4 if why else 0


def build(name: str, paths: list[Path], sessions: pd.DatetimeIndex, start: str, end: str, raw: Path, out: Path, access: dict | None) -> None:
    table, parts = TABLES[name], []
    for path in paths:
        answer = stored(path, name)
        if not answer["rows"]:                             # every month and session asked for has some
            raise SystemExit(f"{path} is an answer without rows")
        window = (path.name.removesuffix(".json.gz").split("_") * 2)[:2]
        if other := days_outside(table, answer["rows"], *window):
            raise SystemExit(f"{path} holds rows of other days, e.g. {other[0]}")
        if pd.Timestamp(answer["retrieved_at"]) < final_from(table, window[1], sessions):
            raise SystemExit(f"{path} was given before its last day was over: fetch it again into another folder")
        parts.append(normalise(table, answer["rows"], sessions, answer["retrieved_at"]))
    frame = pd.concat(parts, ignore_index=True)
    filled = shanghai_days(sessions, start, end)[0] if name == "margin" else []
    for day in filled:
        path = shanghai_path(raw, day)
        own = shanghai_rows(path.read_bytes()).assign(retrieved_at=pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").isoformat())
        frame = pd.concat([frame, fill_gap(frame, day, own, sessions)], ignore_index=True)
    target = out / f"{name}.parquet"
    frame.to_parquet(target, index=False)
    day = frame[table.columns[table.date]]
    build_manifest_for_frame(
        dataset_name=f"flow_{name}", vendor="eastmoney", frame=frame, output_paths=[target], start_date=start, end_date=end,
        symbols=sorted(frame["symbol"].dropna().unique()),
        extra={"file_sha256": hash_file(target), "answers": len(paths),
               "first_row": f"{day.min().date()}", "last_row": f"{day.max().date()}",
               "unusable_rows": int(frame["quality_status"].ne("OK").sum()),
               "sessions_the_vendor_lacks": [f"{day.date()}" for day in filled],
               "vintage_note": "the vendor's rows of today; whether an old row was corrected later is not recorded",
               **({"quarantine_access": access} if access else {})}).write(out / f"{name}_manifest.json")
    print(f"{name}: {len(frame)} rows, {frame['symbol'].nunique()} stocks, {day.min().date()} to {day.max().date()} -> {target}")


def other_panel(paths: list[Path], start: str, end: str) -> pd.DataFrame:
    """Daily rows of days that the certified panels do not reach or that are quarantined, from the tables named on the command line."""
    rows = pd.concat([pd.read_parquet(path, columns=["symbol", "trade_date", "close", "amount"]) for path in paths], ignore_index=True)
    if rows.duplicated(["symbol", "trade_date"]).any():
        raise SystemExit("the tables of --panel hold a stock-day twice")
    return rows[rows["trade_date"].between(start, end) & rows["symbol"].str.fullmatch(flow_checks.A_SHARE).fillna(False)]


def check(out: Path, data: Path, raw: Path, sessions: pd.DatetimeIndex, start: str, end: str, panels: list[Path] | None = None,
          access: dict | None = None) -> int:
    panel = other_panel(panels, start, end) if panels else panel_rows(data, start, end, ["symbol", "trade_date", "close", "amount"])
    master = pd.read_parquet(data / "u0/security_master.parquet", columns=["symbol", "delisting_date"])
    delisted = set(master.loc[master["delisting_date"].notna(), "symbol"])
    margin = pd.read_parquet(out / "margin.parquet")
    files = {day: shanghai_rows(shanghai_path(raw, day).read_bytes()) for day in shanghai_days(sessions, start, end)[1]
             if shanghai_path(raw, day).exists()}
    found = {"margin complete": flow_checks.margin_complete(margin, sessions[(sessions >= start) & (sessions <= end)]),
             "margin same as the exchange": flow_checks.same_as_exchange(margin, files)}
    for name in ("block_trades", "unusual", "institutions", "holders"):
        table = pd.read_parquet(out / f"{name}.parquet")
        table = table[table["quality_status"].eq("OK") & table["symbol"].str.fullmatch(flow_checks.A_SHARE).fillna(False)]
        if name != "holders":
            found[f"{name} same prices"] = flow_checks.same_prices(table, panel)
        found[f"{name} delisted present"] = flow_checks.delisted_present(table, TABLES[name].columns[TABLES[name].date], panel, delisted)
    passed = all(gate["passed"] for gate in found.values())
    (out / "checks.json").write_text(json.dumps({"passed": passed, "tables": {p.stem: hash_file(p) for p in sorted(out.glob("*.parquet"))},
                                                 "panels": {str(path): hash_file(path) for path in panels} if panels else panel_hashes(data),
                                                 **({"quarantine_access": access} if access else {}), "gates": found}, indent=1, ensure_ascii=False))
    for name, gate in found.items():
        print("PASS " if gate["passed"] else "FAIL ", name, {k: v for k, v in gate.items() if k != "passed"})
    return 0 if passed else 4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["fetch", "build", "check", "again", "evening", "margin"])
    parser.add_argument("--table", action="append", choices=list(TABLES), help="default: all, the small ones first")
    parser.add_argument("--start", help="first day, for all but evening and margin")
    parser.add_argument("--end", help="last day, for all but evening and margin")
    parser.add_argument("--day", help="evening, margin: the session")
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--pace", type=float, help=f"seconds between two requests to the vendor, at least {PACE:.0f}; default: {PACE:.0f}, of evening and margin {PACE_OF_A_DAY:.0f}")
    parser.add_argument("--failures", type=int, choices=range(1, MAX_FAILURES + 1), help=f"questions in a row without a whole table that end the run; default: {MAX_FAILURES}, of evening and margin {FAILURES_OF_A_DAY}")
    parser.add_argument("--raw", type=Path, help=f"folder of the answers; default: {RAW.relative_to(REPO)}, never for days of a quarantined window; "
                        f"evening and margin measure by what it holds and do not write to it, default: {PRESENT}")
    parser.add_argument("--calendar", type=Path, default=CALENDAR)
    parser.add_argument("--out", type=Path, help="new folder for the built tables, or the folder for the answers of again, evening and margin")
    parser.add_argument("--data", type=Path, default=REPO / "runtime/data")
    parser.add_argument("--panel", type=Path, action="append", help="check: daily rows (symbol, trade_date, close, amount) instead of "
                        "the certified panels, which are never read inside a quarantined window; may be given again")
    parser.add_argument("--allow-quarantined", metavar="REASON", help="fetch or build days of a quarantined window "
                        f"(configs/quarantined_windows.json); needs a reason, kept in {ACCESS} beside what is written. Inputs only, nothing is evaluated")
    args = parser.parse_args()
    of_a_day = args.what in ("evening", "margin")
    args.pace = args.pace if args.pace is not None else PACE_OF_A_DAY if of_a_day else PACE
    args.failures = args.failures or (FAILURES_OF_A_DAY if of_a_day else MAX_FAILURES)
    if not args.pace >= PACE:
        parser.error(f"--pace is at least {PACE:.0f} second")
    if (args.day is None) == of_a_day or (not of_a_day and None in (args.start, args.end)):
        parser.error("evening and margin go with --day, the others with --start and --end")
    start, end = (f"{pd.Timestamp(day).date()}" for day in ((args.day, args.day) if args.day else (args.start, args.end)))
    names = args.table or [*(name for name in TABLES if name != "margin"), "margin"]
    sessions = require_covers(pd.read_parquet(args.calendar), pd.Timestamp(end) + pd.Timedelta(days=15))
    day = pd.Timestamp(end)
    if of_a_day:
        if day not in sessions:
            parser.error(f"{end} is no session")
        start, end = (f"{d.date()}" for d in ((first_day(sessions, day), day + AHEAD) if args.what == "evening" else (
            sessions[max(0, sessions.searchsorted(day - LOOK_BACK) - MEASURED_FROM)], sessions[sessions.get_loc(day) - 1])))
    hit, reason = check_window(start, end), (args.allow_quarantined or "").strip()
    if hit and not reason:
        parser.error(violation_message(start, end, hit))
    if hit and args.raw is None and not of_a_day:
        parser.error("days of a quarantined window need --raw: the default folder is the input of a registered study")
    args.raw = args.raw or (PRESENT if of_a_day else RAW)
    if of_a_day and not args.raw.is_dir():
        parser.error(f"--raw: there is no folder {args.raw}; {args.what} measures margin by the answers that are stored in it")
    if args.what in ("fetch", "again", "margin"):          # an answer that is stored is taken as final
        for name in ["margin"] if args.what == "margin" else names:
            last = max(windows(TABLES[name], sessions, start, end), default=(None, end))[1]
            if china_now() < (known := final_from(TABLES[name], last, sessions)):
                parser.error(f"{name}: {last} is not final before {known:%Y-%m-%d %H:%M} in Beijing; ask for an earlier --end")
    if args.what in ("fetch", "again", "evening", "margin") and not args.allow_network:
        parser.error("refusing to touch the network without --allow-network")
    if args.what in ("again", "evening", "margin") and args.out is None:
        parser.error(f"{args.what} needs --out, the folder for its answers")
    if args.what == "again" and args.out.exists():
        parser.error("again needs --out, a folder that does not exist yet: answers that are there would not be asked for again")
    if args.what == "check" and (args.out is None or not args.out.is_dir()):
        parser.error("check needs --out, the folder of the built tables")
    if args.what == "check" and hit and not args.panel:
        parser.error("check needs --panel for days of a quarantined window")
    if args.what == "build" and (args.out is None or args.out.exists()):
        parser.error("build needs --out, a folder that does not exist yet")

    def written_down(folder: Path) -> dict | None:
        """The access to a quarantined window, beside what the command writes."""
        return log_access(hit, reason, start, end, log_path=(folder / ACCESS).resolve(), trust_class=INPUTS_ONLY) if hit else None

    if args.what == "check":
        return check(args.out, args.data, args.raw, sessions, start, end, args.panel, written_down(args.out))
    if args.what == "build":
        paths = {name: [answer_path(args.raw, name, w) for w in sorted(windows(TABLES[name], sessions, start, end))]
                 for name in names}
        own = [shanghai_path(args.raw, day) for day in shanghai_days(sessions, start, end)[0] if "margin" in names]
        missing = [path for table in [*paths.values(), own] for path in table if not path.exists()]
        if missing:
            print(f"{len(missing)} answers are missing, e.g. {missing[0].parent.name}/{missing[0].name}; nothing is built")
            return 4
        args.out.mkdir(parents=True)
        access = written_down(args.out)
        for name in names:
            build(name, paths[name], sessions, start, end, args.raw, args.out, access)
        return 0
    target = args.raw if args.what == "fetch" else args.out
    target.mkdir(parents=True, exist_ok=True)
    HOST_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with HOST_LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another run is asking the vendor")
            return 73
        written_down(target)
        vendor = Vendor(args.pace, args.failures, **({"longest": LONGEST} if args.what == "evening" else {"among": AMONG}))
        if args.what == "evening":
            return evening(names, sessions, day, args.out, args.raw, vendor)
        if args.what == "margin":
            return margin_whole(sessions, day, args.out, args.raw, vendor)
        if args.what == "again":
            return again(names, start, end, args.raw, args.out, vendor)
        fill, compare = shanghai_days(sessions, start, end)
        return fetch_all(names, {name: windows(TABLES[name], sessions, start, end) for name in names}, args.raw, fill + compare, vendor, sessions)


if __name__ == "__main__":
    raise SystemExit(main())
