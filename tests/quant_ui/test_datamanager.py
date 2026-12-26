from __future__ import annotations

import asyncio
from datetime import date, datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import httpx
import pandas as pd
import polars as pl
import pytest

from quantagent.data.ashare.session_gaps import load_suspension_evidence, panel_integrity
from services.quant_api.app import create_app
from services.quant_api.services.governance import BLIND_START
from services.quant_api.services.jobs import JobManager, JobRecord, _parse_event_line
from services.quant_api.services.market_day import PANEL


def request(app, method: str, url: str, **kwargs):
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(run())


def coverage(settings, path: str):
    return request(create_app(settings), "GET", "/api/data/coverage", params={"path": path})


def write_calendar(settings, sessions: list[str]) -> None:
    path = settings.runtime_root / "data/u0/pit/trading_calendar.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"trade_date": sessions, "is_open": True}).with_columns(pl.col("trade_date").str.to_date()).write_parquet(path)


def test_coverage_finds_duplicates_gaps_and_days_the_exchange_was_closed(quant_ui_settings) -> None:
    write_calendar(quant_ui_settings, ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"])
    source = quant_ui_settings.runtime_root / "import_quarantine" / "bars.csv"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "symbol,trade_date,close\n"
        "000001,2026-01-03,10\n"  # a Saturday
        "000001,2026-01-05,10\n"
        "600519,2026-01-05,1500\n"
        "000001,2026-01-07,11\n"
        "000001,2026-01-07,11\n"
        "000001,not a date,11\n"
        ",2026-01-07,11\n",
        encoding="utf-8",
    )

    data = coverage(quant_ui_settings, "runtime/import_quarantine/bars.csv").json()["data"]

    assert (data["rows"], data["unreadableRows"], data["symbolCount"], data["lastDaySymbols"]) == (7, 2, 2, 1)
    assert (data["dateStart"], data["dateEnd"]) == ("2026-01-03", "2026-01-07")
    assert data["duplicateKeys"] == 1
    assert data["missingSessions"] == {"count": 1, "first": "2026-01-06", "latest": ["2026-01-06"]}
    assert data["closedDays"] == {"count": 1, "first": "2026-01-03", "latest": ["2026-01-03"]}
    # Two rows on the last day; one and two on the days before it.
    assert (data["lastDayRows"], data["typicalDayRows"]) == (2, 2)
    assert data["calendarIssue"] is None


def _records(settings, days: list[str], traded: dict[str, list[str]], *, halted: dict[str, tuple[str, str]], delisted: dict[str, str] = {}, folder: str = "") -> pd.DataFrame:
    """A daily panel with these days, the halts in one of the folders that hold any, and the delistings. The panel's rows."""
    bars = pd.DataFrame([(symbol, pd.Timestamp(day)) for symbol, seen in traded.items() for day in seen], columns=["symbol", "trade_date"])
    panel, pit = settings.runtime_root / PANEL, settings.runtime_root / "data/u0/pit"
    (pit / folder).mkdir(parents=True, exist_ok=True)
    panel.parent.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(panel)
    pd.DataFrame([(symbol, pd.Timestamp(first), pd.Timestamp(last), "重大事项", "dated") for symbol, (first, last) in halted.items()],
                 columns=["symbol", "effective_start", "effective_end", "suspension_reason", "evidence"]).to_parquet(pit / folder / "suspension_intervals.parquet")
    pd.DataFrame({"trade_date": pd.to_datetime(days)}).to_parquet(pit / folder / "covered_sessions.parquet")
    pd.DataFrame({"symbol": pd.Series(list(delisted), dtype=str), "effective_start": pd.to_datetime(list(delisted.values()))}).to_parquet(pit / "delisting_intervals.parquet")
    return bars


def test_the_missing_days_have_names_and_add_up_to_what_the_healthcheck_counts(quant_ui_settings) -> None:
    """"5 stocks miss 240 days, 1 stock stopped", and nowhere which ones."""
    ask = lambda: request(create_app(quant_ui_settings), "GET", "/api/data/unexplained-gaps")
    assert ask().status_code == 422  # no calendar: not "none is missing"
    days = ["2026-05-15", "2026-05-18", BLIND_START, "2026-05-20", "2026-05-21", "2026-05-22"]
    write_calendar(quant_ui_settings, days)
    traded = {"600001.SH": days, "600002.SH": days[:2] + days[4:], "600003.SH": days[:3], "600004.SH": days[:3], "600005.SH": days[:1] + days[2:]}
    bars = _records(quant_ui_settings, days, traded, halted={"600004.SH": (days[3], days[5])})

    said = ask().json()["data"]
    assert (said["since"], said["through"], said["sourcePath"]) == (BLIND_START, days[-1], f"runtime/{PANEL}")
    assert [(row["symbol"], row["stopped"], row["days"], row["first"], row["last"]) for row in said["stocks"]] == [
        ("600002.SH", False, 2, BLIND_START, "2026-05-20"),  # goes on afterwards
        ("600003.SH", True, 3, "2026-05-20", days[-1])]      # the halted one has a reason, and 05-18 lies before the window
    halts, covered = load_suspension_evidence([quant_ui_settings.runtime_root / "data/u0/pit"])
    counted = panel_integrity(bars, sessions=pd.to_datetime(days), suspension_intervals=halts, snapshot_dates=covered,
                              delisting_dates=None, start=BLIND_START, expected_universe=None)
    assert counted["interior_unexplained"] == sum(row["days"] for row in said["stocks"] if not row["stopped"])
    assert counted["trailing_unexplained_symbols"] == sum(row["stopped"] for row in said["stocks"])


@pytest.mark.parametrize("folder", ["suspension_exchange", "", "suspension_fresh"])
def test_a_halt_from_any_record_and_a_delisting_are_reasons_for_missing_days(quant_ui_settings, folder) -> None:
    days = [BLIND_START, "2026-05-20", "2026-05-21", "2026-05-22"]
    write_calendar(quant_ui_settings, days)
    _records(quant_ui_settings, days, {"600001.SH": days, "600004.SH": days[:1] + days[3:], "600005.SH": days[:1], "600006.SH": days[:1]}, folder=folder,
             halted={"600004.SH": (days[1], days[2])}, delisted={"600005.SH": days[1], "600006.SH": days[2]})
    said = request(create_app(quant_ui_settings), "GET", "/api/data/unexplained-gaps").json()["data"]["stocks"]
    assert [(row["symbol"], row["days"], row["last"]) for row in said] == [("600006.SH", 1, days[1])]  # the day before it left the market


def test_period_and_stocks_are_read_from_two_columns_and_anew_when_the_file_changes(quant_ui_settings) -> None:
    app, file = create_app(quant_ui_settings), quant_ui_settings.runtime_root / "data/panel.parquet"
    file.parent.mkdir(parents=True, exist_ok=True)

    def extent(frame: pl.DataFrame, path: str = "runtime/data/panel.parquet"):
        frame.write_parquet(file)
        answer = request(app, "GET", "/api/data/extent", params={"path": path})
        return answer.json()["data"] if answer.status_code == 200 else answer.json()["detail"]

    bars = pl.DataFrame({"symbol": ["b", "a", "a", None], "trade_date": [datetime(2026, 1, 6), datetime(2026, 1, 5), datetime(2026, 1, 6), datetime(2026, 1, 6)]})
    assert extent(bars) == {"rows": 4, "symbolCount": 2, "dateStart": "2026-01-05", "dateEnd": "2026-01-06"}
    longer = pl.concat([bars, pl.DataFrame({"symbol": ["c"], "trade_date": [datetime(2026, 1, 7)]})])
    assert extent(longer) == {"rows": 5, "symbolCount": 3, "dateStart": "2026-01-05", "dateEnd": "2026-01-07"}
    zoned = bars.with_columns(pl.col("trade_date").dt.replace_time_zone("Asia/Shanghai").dt.convert_time_zone("UTC"))
    assert extent(zoned)["dateStart"] == "2026-01-05"
    assert extent(bars.with_columns(pl.col("trade_date").dt.strftime("%Y%m%d")))["dateEnd"] == "2026-01-06"
    assert extent(bars.drop("trade_date")) == {"rows": 4, "symbolCount": 2, "dateStart": None, "dateEnd": None}
    assert "没有 symbol 列" in extent(bars.drop("symbol"))
    assert "没有这个 Parquet 文件" in extent(bars, "runtime/data/none.parquet")
    assert "盲测" in extent(bars, "runtime/paper/fresh_blind/daily/composite_forward.parquet")


def test_coverage_reads_the_shanghai_day_of_a_zoned_timestamp(quant_ui_settings) -> None:
    write_calendar(quant_ui_settings, ["2026-01-05", "2026-01-06"])
    path = quant_ui_settings.runtime_root / "data" / "zoned.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"symbol": ["000001.SZ"], "trade_date": [datetime(2026, 1, 6)]}).with_columns(
        pl.col("trade_date").dt.replace_time_zone("Asia/Shanghai")).write_parquet(path)

    data = coverage(quant_ui_settings, "runtime/data/zoned.parquet").json()["data"]

    assert data["dateEnd"] == "2026-01-06"


def test_a_csv_whose_codes_change_shape_is_still_read(quant_ui_settings) -> None:
    """The first hundred rows look like numbers; a guessed type fails on the rest."""
    path = quant_ui_settings.runtime_root / "codes.csv"
    rows = [f"{code:06d},20260105" for code in range(1, 151)] + ["600519.SH,20260105"]
    path.write_text("symbol,trade_date\n" + "\n".join(rows) + "\n", encoding="utf-8")

    data = coverage(quant_ui_settings, "runtime/codes.csv").json()["data"]

    assert (data["symbolCount"], data["unreadableRows"], data["dateEnd"]) == (151, 0, "2026-01-05")


def test_gaps_are_unknown_without_a_calendar_that_covers_the_file(quant_ui_settings) -> None:
    path = quant_ui_settings.runtime_root / "data" / "bars.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"symbol": ["a", "a"], "trade_date": [date(2026, 1, 5), date(2026, 1, 9)]}).write_parquet(path)

    without = coverage(quant_ui_settings, "runtime/data/bars.parquet").json()["data"]
    write_calendar(quant_ui_settings, ["2026-01-05", "2026-01-06"])
    expired = coverage(quant_ui_settings, "runtime/data/bars.parquet").json()["data"]

    assert without["missingSessions"] is None and "交易日历不可读" in without["calendarIssue"]
    assert expired["missingSessions"] is None and "2026-01-06" in expired["calendarIssue"]


@pytest.mark.parametrize(("path", "reason"), [
    ("outside.csv", "runtime"),
    ("runtime/missing.csv", "没有这个文件"),
    ("runtime/notes.txt", "只能检查 Parquet 和 CSV"),
    ("runtime/no_dates.csv", "没有 trade_date 列"),
    ("runtime/empty.csv", "读不出日期"),
    ("runtime/paper/fresh_blind/encrypted_performance/S1.parquet", "sealed"),
    ("runtime/paper/fresh_blind/daily/composite_forward.csv", "盲测"),
    ("runtime/archives/audits/old/composite_forward.csv", "盲测"),
])
def test_coverage_refuses_what_it_cannot_judge(quant_ui_settings, path, reason) -> None:
    files = {
        "outside.csv": "symbol,trade_date\na,2026-01-02\n", "runtime/notes.txt": "x", "runtime/no_dates.csv": "symbol\na\n",
        "runtime/empty.csv": "symbol,trade_date\n", "runtime/paper/fresh_blind/encrypted_performance/S1.parquet": "sealed",
        "runtime/paper/fresh_blind/daily/composite_forward.csv": "symbol,trade_date\na,2026-01-02\n",
        "runtime/archives/audits/old/composite_forward.csv": "symbol,trade_date\na,2026-01-02\n",
    }
    if path in files:
        target = quant_ui_settings.project_root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(files[path], encoding="utf-8")

    result = coverage(quant_ui_settings, path)

    assert result.status_code == 422
    assert reason in result.json()["detail"]


def test_coverage_refuses_more_rows_than_fit_in_memory(quant_ui_settings, monkeypatch) -> None:
    monkeypatch.setattr("services.quant_api.services.data_manager.MAX_ROWS", 1)
    path = quant_ui_settings.runtime_root / "two.parquet"
    pl.DataFrame({"symbol": ["a", "b"], "trade_date": [date(2026, 1, 5)] * 2}).write_parquet(path)

    assert "上限" in coverage(quant_ui_settings, "runtime/two.parquet").json()["detail"]


def test_reading_the_quarantine_creates_nothing(empty_quant_ui_settings) -> None:
    app = create_app(empty_quant_ui_settings)
    root = empty_quant_ui_settings.runtime_root / "import_quarantine"

    assert request(app, "GET", "/api/data/quarantine").json()["data"] == []
    assert not root.exists()
    root.mkdir()
    (root / "bars.csv").write_text("symbol\n", encoding="utf-8")
    (root / "readme.md").write_text("no data", encoding="utf-8")
    files = request(app, "GET", "/api/data/quarantine").json()["data"]
    assert [file["path"] for file in files] == ["runtime/import_quarantine/bars.csv"]


def test_quarantine_import_streams_deduplicates_and_writes_manifest(quant_ui_settings) -> None:
    source = quant_ui_settings.runtime_root / "import_quarantine" / "incoming.csv"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "symbol,trade_date,close\n"
        "000001.SZ,2026-01-02,10\n"
        "000001.SZ,2026-01-02,10\n"
        "600519.SH,2026-01-05,1500\n",
        encoding="utf-8",
    )
    output = quant_ui_settings.runtime_root / "data" / "imported" / "validated.parquet"
    env = {**os.environ, "QUANTAGENT_HOME": str(quant_ui_settings.runtime_root)}

    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[2] / "scripts" / "data_manager_transfer.py"),
            "--operation", "import",
            "--source", str(source),
            "--output", str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert completed.returncode == 0, completed.stderr
    assert len(__import__("pandas").read_parquet(output)) == 2
    manifest = json.loads(output.with_suffix(".parquet.manifest.json").read_text(encoding="utf-8"))
    assert manifest["duplicates_removed"] == 1
    assert manifest["rows_written"] == 2
    assert len(manifest["sha256"]) == 64


def transfer(settings, *arguments: str, returns: int = 0) -> str:
    script = Path(__file__).resolve().parents[2] / "scripts" / "data_manager_transfer.py"
    completed = subprocess.run([sys.executable, str(script), *arguments], check=False, capture_output=True, text=True,
                               env={**os.environ, "QUANTAGENT_HOME": str(settings.runtime_root)})
    assert completed.returncode == returns, completed.stderr
    return completed.stderr


@pytest.mark.parametrize("there", ["bars.parquet", "bars.parquet.manifest.json"])
def test_a_transfer_replaces_neither_a_file_nor_its_manifest(quant_ui_settings, there) -> None:
    source = quant_ui_settings.runtime_root / "source.csv"
    source.write_text("symbol,trade_date\na,2026-01-05\n", encoding="utf-8")
    folder = quant_ui_settings.runtime_root / "exports" / "today"
    folder.mkdir(parents=True)
    (folder / there).write_text("kept", encoding="utf-8")

    error = transfer(quant_ui_settings, "--operation=export", f"--source={source}", f"--output={folder / 'bars.parquet'}", returns=1)

    assert there in error
    assert [(path.name, path.read_text(encoding="utf-8")) for path in folder.iterdir()] == [(there, "kept")]


def test_a_cancelled_transfer_leaves_nothing_behind(quant_ui_settings) -> None:
    source = quant_ui_settings.runtime_root / "source.csv"
    days = "\n".join(f"a{index},2026-01-05" for index in range(3_000_000))
    source.write_text(f"symbol,trade_date\n{days}\n", encoding="utf-8")
    folder = quant_ui_settings.runtime_root / "exports" / "today"
    script = Path(__file__).resolve().parents[2] / "scripts" / "data_manager_transfer.py"
    running = subprocess.Popen(
        [sys.executable, str(script), "--operation=export", f"--source={source}", f"--output={folder / 'bars.parquet'}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env={**os.environ, "QUANTAGENT_HOME": str(quant_ui_settings.runtime_root)})
    deadline = time.monotonic() + 60
    while not (folder.is_dir() and list(folder.iterdir())) and running.poll() is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert running.poll() is None, "it finished before it could be cancelled"
    running.terminate()

    running.communicate(timeout=60)
    assert running.returncode == 143 and list(folder.iterdir()) == []


def test_a_transfer_leaves_other_results_alone_whatever_their_name(quant_ui_settings) -> None:
    source = quant_ui_settings.runtime_root / "source.csv"
    source.write_text("symbol,trade_date\na,2026-01-05\n", encoding="utf-8")
    folder = quant_ui_settings.runtime_root / "exports" / "today"
    for name in (".bars.partial.parquet", "bars.parquet"):
        transfer(quant_ui_settings, "--operation=export", f"--source={source}", f"--output={folder / name}")

    assert {path.name for path in folder.glob("*.parquet")} == {".bars.partial.parquet", "bars.parquet"}


def test_a_transfer_that_fails_leaves_nothing_behind(quant_ui_settings) -> None:
    source = quant_ui_settings.runtime_root / "source.csv"
    source.write_text("symbol,trade_date\na,2026-01-05\n", encoding="utf-8")
    folder = quant_ui_settings.runtime_root / "exports" / "today"

    transfer(quant_ui_settings, "--operation=export", f"--source={source}", f"--output={folder / 'bars.parquet'}",
             "--symbols=000001.SZ", returns=1)

    assert list(folder.iterdir()) == []


def test_an_export_started_from_the_page_can_be_deleted_with_its_files(quant_ui_settings, monkeypatch) -> None:
    """The whole way: the real script, its two files, the record of its end, and the deletion."""
    monkeypatch.setenv("QUANTAGENT_HOME", str(quant_ui_settings.runtime_root))
    (quant_ui_settings.project_root / "scripts").symlink_to(Path(__file__).resolve().parents[2] / "scripts")
    (quant_ui_settings.runtime_root / "source.csv").write_text("symbol,trade_date\n000001.SZ,2026-01-05\n", encoding="utf-8")
    manager = JobManager(quant_ui_settings)

    job = manager.submit("data", "data-manager-transfer", {
        "operation": "export", "source": "runtime/source.csv", "output": "runtime/exports/today/source.parquet", "symbols": "000001.SZ",
    })["id"]
    deadline = time.monotonic() + 60
    while not manager.get(job)["terminal"] and time.monotonic() < deadline:
        time.sleep(0.1)

    done = manager.get(job)
    assert (done["status"], done["canDeleteOutputs"]) == ("succeeded", True), manager.logs(job)
    files = [quant_ui_settings.project_root / path for path in done["outputPaths"]]
    assert [file.name for file in files if file.is_file()] == ["source.parquet.manifest.json", "source.parquet"]
    manager.purge(job, delete_outputs=True)
    assert not any(file.exists() for file in files)


def test_import_keeps_the_leading_zeros_of_a_stock_code(quant_ui_settings) -> None:
    source = quant_ui_settings.runtime_root / "import_quarantine" / "codes.csv"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("code,day,close\n000001,2026-01-05,10\n600519,2026-01-05,1500\n", encoding="utf-8")
    output = quant_ui_settings.runtime_root / "data" / "imported" / "codes.parquet"

    transfer(quant_ui_settings, "--operation", "import", "--source", str(source), "--output", str(output),
             "--symbol-column", "code", "--date-column", "day")

    assert pl.read_parquet(output)["code"].to_list() == ["000001", "600519"]


def test_export_filters_zoned_stamps_by_the_shanghai_day(quant_ui_settings) -> None:
    source = quant_ui_settings.runtime_root / "data" / "zoned.parquet"
    source.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"symbol": ["a", "b"], "trade_date": [datetime(2026, 1, 5), datetime(2026, 1, 6)]}).with_columns(
        pl.col("trade_date").dt.replace_time_zone("Asia/Shanghai")).write_parquet(source)
    output = quant_ui_settings.runtime_root / "exports" / "day.parquet"

    transfer(quant_ui_settings, "--operation", "export", "--source", str(source), "--output", str(output),
             "--start-date", "2026-01-05", "--end-date", "2026-01-05")

    assert pl.read_parquet(output)["symbol"].to_list() == ["a"]


def test_runtime_export_filters_symbols_dates_and_writes_manifest(quant_ui_settings) -> None:
    source = quant_ui_settings.runtime_root / "data" / "source.csv"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "symbol,trade_date,close\n"
        "000001.SZ,2026-01-02,10\n"
        "000001.SZ,2026-02-02,11\n"
        "600519.SH,2026-01-05,1500\n",
        encoding="utf-8",
    )
    output = quant_ui_settings.runtime_root / "exports" / "filtered.csv"
    env = {**os.environ, "QUANTAGENT_HOME": str(quant_ui_settings.runtime_root)}

    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[2] / "scripts" / "data_manager_transfer.py"),
            "--operation", "export",
            "--source", str(source),
            "--output", str(output),
            "--symbols", "000001.SZ",
            "--start-date", "2026-01-01",
            "--end-date", "2026-01-31",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert completed.returncode == 0, completed.stderr
    exported = __import__("pandas").read_csv(output)
    assert exported[["symbol", "trade_date"]].to_dict("records") == [
        {"symbol": "000001.SZ", "trade_date": "2026-01-02"}
    ]
    manifest = json.loads(output.with_suffix(".csv.manifest.json").read_text(encoding="utf-8"))
    assert manifest["operation"] == "export"
    assert manifest["filters"]["symbols"] == ["000001.SZ"]
    assert manifest["rows_written"] == 1


def test_a_recording_goes_to_one_fixed_place(quant_ui_settings) -> None:
    validated = JobManager(quant_ui_settings).validate("data", "record-tickflow-quotes", {
        "symbols": "000001.SZ,600519.SH", "loop_seconds": 30, "max_iterations": 120, "allow_network": True,
    })
    assert validated["outputPaths"] == ["runtime/data/v7/silver/tick_snapshots"]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ('{"progress": 0.42, "rows": 200}', 0.42),
        ('{"batch": 3, "total_batches": 10}', 0.3),
        ('{"iteration": 9, "total_iterations": 12}', 0.75),
        ("[7/20] 600519.SH persisted", 0.35),
    ],
)
def test_provider_progress_is_parsed_from_structured_and_legacy_output(line: str, expected: float) -> None:
    assert _parse_event_line(line)["progress"] == pytest.approx(expected)


def test_data_job_requires_allowlisted_command_and_explicit_universe(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    arbitrary = request(
        app,
        "POST",
        "/api/jobs/data",
        json={"commandId": "bash", "parameters": {}},
    )
    assert arbitrary.status_code == 422

    no_universe = request(
        app,
        "POST",
        "/api/jobs/data",
        json={
            "commandId": "build-akshare-market-panel-v7",
            "parameters": {
                "start_date": "2026-01-01",
                "end_date": "2026-01-31",
                "output_root": "runtime/data/imported/web",
                "output": "runtime/data/imported/web/market.parquet",
                "allow_network": True,
            },
        },
    )
    assert no_universe.status_code == 422
    assert "symbols" in no_universe.json()["detail"]


def test_akshare_download_must_name_its_own_root(quant_ui_settings) -> None:
    """Without one the command replaces the live panel's manifest."""
    parameters = {"symbols": "000001.SZ", "start_date": "2026-01-01", "end_date": "2026-01-31",
                  "output": "runtime/data/imported/web/bars.parquet", "allow_network": True}

    with pytest.raises(ValueError, match="output_root"):
        JobManager(quant_ui_settings).validate("data", "build-akshare-market-panel-v7", parameters)


def test_queued_job_can_be_cancelled_without_starting_a_process(quant_ui_settings) -> None:
    manager = JobManager(quant_ui_settings)
    manager._jobs["job_cancel"] = JobRecord(
        id="job_cancel",
        type="data",
        status="queued",
        commandId="build-akshare-market-panel-v7",
        createdAt="2026-07-22T00:00:00+00:00",
    )

    cancelled = manager.cancel("job_cancel")

    assert cancelled["status"] == "cancelled"
    assert cancelled["finishedAt"] is not None


def test_terminal_job_cannot_be_cancelled_again(quant_ui_settings) -> None:
    manager = JobManager(quant_ui_settings)
    manager._jobs["job_done"] = JobRecord(
        id="job_done",
        type="data",
        status="succeeded",
        commandId="build-akshare-market-panel-v7",
        createdAt="2026-07-22T00:00:00+00:00",
    )

    with pytest.raises(ValueError, match="already finished"):
        manager.cancel("job_done")
