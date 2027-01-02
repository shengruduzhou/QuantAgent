"""The program that lets the raw tables of the hybrid go on, on a market of a few made-up stocks."""
from __future__ import annotations

import gzip
import json
import sys
from contextlib import nullcontext, suppress
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest
import requests

pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hybrid_later_tables as program  # noqa: E402

from quantagent.data.ashare import flow_tables, notice_distributions  # noqa: E402
from quantagent.data.ashare.flow_tables import TABLES as FLOW_TABLES  # noqa: E402
from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.research.hybrid_evening_tables import TABLES, Refused, a_time, read_more  # noqa: E402

D = pd.Timestamp
SESSIONS = pd.bdate_range("2025-04-01", "2025-09-30")
OPEN, CHAIN, QUIET, HALT, NEW = "600001.SH", "600002.SH", "000001.SZ", "000002.SZ", "301609.SZ"
STOCKS = [OPEN, CHAIN, QUIET, HALT]
DAILY = {"SH": "600999.SH", "SZ": "000999.SZ"}          # have a row in the event tables on every session that is published, where the study always had one, unless a test wants none
LEAVES = "600009.SH"                      # delisted after the evenings
END, FIRST, SECOND, THIRD = (D(f"2025-06-0{n}") for n in (4, 5, 6, 9))
ORIGIN = {"source": "made up", "source_endpoint": "made up", "retrieved_at": "2025-07-01T00:00:00+00:00", "quality_status": "OK"}
T = {"s": "string", "t": "datetime64[ns]", "f": "float64", "b": "bool", "i": "int64"}


def typed(rows, **columns: str) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(columns)).astype({c: object if T[t] == "string" else T[t] for c, t in columns.items()})


def panel_rows(days, factor=1.0) -> pd.DataFrame:
    rows = pd.MultiIndex.from_product([STOCKS, days], names=["symbol", "trade_date"]).to_frame(index=False)
    return rows.assign(open=10.0, high=10.1, low=9.9, close=10.0, volume=1000.0, amount=10000.0, amount_measured=True, available_at=rows["trade_date"] + pd.Timedelta(hours=15), adjustment_method="none", adjust_factor=factor,
                       is_suspended=False, is_st=False, is_limit_up=False, is_limit_down=False, suspension_status="FALSE", st_status="FALSE", limit_up_status="FALSE", limit_down_status="FALSE", gap_classification="TRADED",
                       ca_cash_per_share=0.0, ca_share_ratio=0.0, ca_basis="", delisting_writeoff=False, serving_provider="tickflow", amount_source="tickflow", buy_excluded=False, buy_excluded_reason="")


def factor_rows(*rows) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["symbol", "effective_date", "hfq_factor"])
    return frame.assign(effective_date=pd.to_datetime(frame["effective_date"]), adjustment_method="hfq", **ORIGIN, available_at=frame["effective_date"])[["symbol", "effective_date", "hfq_factor", "adjustment_method", "source", "source_endpoint", "retrieved_at", "available_at", "quality_status"]]


def dividend_rows(*rows) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["symbol", "ex_date", "cash_dividend_per_share"])
    days = pd.to_datetime(frame["ex_date"])
    return frame.assign(ex_date=days, action_type="dividend", stock_dividend_ratio=0.0, rights_ratio=0.0, announce_date=days - pd.Timedelta(days=9), record_date=days - pd.Timedelta(days=1), **ORIGIN, available_at=(days - pd.Timedelta(days=9)).dt.strftime("%Y-%m-%d"))[
        ["symbol", "ex_date", "action_type", "cash_dividend_per_share", "stock_dividend_ratio", "rights_ratio", "announce_date", "record_date", "source", "source_endpoint", "retrieved_at", "available_at", "quality_status"]]


#: CHAIN pays 0.50 on FIRST, HALT pays 1.00 on FIRST while it is halted, QUIET pays two fen in a thousand on SECOND, which moves no price
VENDOR_FACTORS = factor_rows(*((s, "1900-01-01", 1.0) for s in (*STOCKS, LEAVES)), (CHAIN, "2025-06-05", 10 / 9.5), (HALT, "2025-06-05", 10 / 9.0), (QUIET, "2025-06-06", 10 / 9.998), (NEW, "2025-06-06", 1.0))
VENDOR_DIVIDENDS = dividend_rows((CHAIN, "2025-06-05", 0.5), (HALT, "2025-06-05", 1.0), (QUIET, "2025-06-06", 0.002))


def register_rows() -> pd.DataFrame:
    rows = pd.DataFrame({"symbol": [*STOCKS, "600009.SH", "900957.SH"]})                                     # one that leaves later, and a B share
    return rows.assign(code=rows["symbol"].str[:6], exchange=rows["symbol"].str[-2:].map({"SH": "SSE", "SZ": "SZSE"}), board=[program.later.identify(s).board for s in rows["symbol"]], security_type=np.where(rows["symbol"].eq("900957.SH"), "B_share", "A_share"), name=rows["symbol"], status="listed", listing_date=D("2010-01-04"), delisting_date=pd.NaT,
                       current_st=False, bse_legacy_code=False, total_shares=1e8, float_shares=1e8, tick_size=0.01, vendor_limit_up=11.0, vendor_limit_down=9.0, origin="x", source="x", available_at=D("2010-01-04"), source_timestamp="x", master_build="x")


def share_rows(*rows) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["symbol", "effective_date", "total_shares"])
    days = pd.to_datetime(frame["effective_date"])
    return frame.assign(effective_date=days, notice_date=days, listed_a_shares=frame["total_shares"], h_shares=0.0, b_shares=0.0, change_reason="", available_at=days, **ORIGIN)[
        ["symbol", "effective_date", "notice_date", "total_shares", "listed_a_shares", "h_shares", "b_shares", "change_reason", "available_at", "source", "source_endpoint", "retrieved_at", "quality_status"]]


def industry_rows(*rows) -> pd.DataFrame:
    frame = typed(rows, symbol="s", start_date="t", end_date="t")
    return frame.assign(industry="i", industry_code="110000", system="SW2021", inclusion_date=frame["start_date"], available_at=frame["start_date"], availability_basis="x", vendor_updated_at=frame["start_date"], **ORIGIN)[
        ["symbol", "industry", "industry_code", "system", "start_date", "end_date", "inclusion_date", "available_at", "availability_basis", "vendor_updated_at", "source", "source_endpoint", "retrieved_at", "quality_status"]]


def filing_rows(*rows) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["symbol", "report_period", "available_at"])
    return frame.assign(**{c: pd.to_datetime(frame[c]) for c in ("report_period", "available_at")}, announcementId=[f"n{i}" for i in range(len(frame))], revenue=1.0, **ORIGIN)


def put(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def lists_read(world) -> dict:
    """The list of the errata and the file that says when it was read, with their sha256: a manifest names both."""
    return {str(p): hash_file(p) for p in (world.data / "u0/second_source" / name for name in ("factor_errata.csv", "manifest.json"))}


def put_errata(data: Path, *found) -> None:
    """Ex-days that the vendor's pages lack: (stock, day, problem, step, cash)."""
    folder = data / "u0/second_source"
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(found, columns=["symbol", "ex_date", "problem", "step_notice", "our_cash"]).assign(our_new_shares=0.0, notice="http://static.example.invalid/finalpage/2025-05-28/1.PDF")
    frame.to_csv(folder / "factor_errata.csv", index=False)
    (folder / "manifest.json").write_text('{"retrieved_at": "2025-07-01T00:00:00+00:00"}')


@pytest.fixture()
def world(tmp_path):
    """A data folder whose registered files reach beyond END, as those of the study reach beyond a pretended end, and the later sources beside it."""
    data, days = tmp_path / "data", SESSIONS[SESSIONS <= SECOND]
    late = filing_rows((OPEN, "2025-03-31", "2025-04-30"), (QUIET, "2025-03-31", "2025-06-05"), (CHAIN, "2025-03-31", "2025-06-10"))
    events = pd.DataFrame({"symbol": OPEN, "trade_date": days, "available_at": days + pd.Timedelta(hours=21), **ORIGIN})
    panel = pd.concat([panel_rows(days), panel_rows(days).query("symbol == @OPEN").assign(symbol=LEAVES)], ignore_index=True)
    bars = panel[["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount"]].assign(**ORIGIN, available_at=panel["available_at"].astype(str), serving_provider="tickflow")
    bars = pd.concat([bars, bars[bars["symbol"].eq(OPEN)].assign(symbol="900957.SH")], ignore_index=True)
    frames = {"panel": panel, "bars": bars, "adjust_factors": VENDOR_FACTORS.iloc[:5], "dividends": dividend_rows((OPEN, "2025-04-10", 0.1)), "master": register_rows(),
              "measured_turnover": events.assign(amount=1.0, confirmed_by="minutes").iloc[:1], "shares": share_rows(*((s, "2020-01-01", 1e8) for s in (*STOCKS, LEAVES))), "industry": industry_rows(*((s, "2020-01-01", None) for s in STOCKS)),
              "reports": late, "readings": late, "holder_counts": late.assign(holders=5), "rests": late.assign(field="revenue", printed=1.0, value=2.0, how="x").iloc[:1],
              "block_trades": events.assign(rank_of_day=1.0), "unusual": events.assign(reason_code="1"), "institutions": events.assign(reason="1"), "margin": events.assign(loan_balance=1.0),
              "holders": events.rename(columns={"trade_date": "notice_date"}).assign(first_trade=pd.NaT, last_trade=pd.NaT, holder="h", direction="up", shares=1.0, vendor_entry=days + pd.Timedelta(hours=20)), "intraday": events.assign(twap=np.float32(1))}
    assert set(frames) == set(TABLES)
    for name, frame in frames.items():
        put(data / (f"u0/flows/v1/{Path(TABLES[name].file).name}" if TABLES[name].file.startswith("flows/") else TABLES[name].file), frame)
    put(data / "u0/pit/trading_calendar.parquet", pd.DataFrame({"trade_date": SESSIONS, "is_open": True}))
    (data / TABLES["reports"].file).with_name("announcements.manifest.json").write_text('{"end_date": "2025-06-30"}')
    (data / TABLES["holder_counts"].file).with_suffix(".manifest.json").write_text('{"end_date": "2025-06-29"}')
    put_errata(data)
    later = tmp_path / "later"
    put(later / "reports/periodic_reports.parquet", late), put(later / "reports/first_reported_values.parquet", late)
    (later / "reports/manifest.json").write_text('{"covered_to": "2025-06-30"}')
    put(later / "vendor/adjust_factors.parquet", VENDOR_FACTORS), put(later / "vendor/corporate_actions.parquet", VENDOR_DIVIDENDS)
    put(later / "shares.parquet", share_rows(*((s, "2020-01-01", 1e8) for s in (*STOCKS, LEAVES)), (OPEN, "2025-06-05", 2e8), (NEW, "2025-06-06", 3e8)))
    put(later / "industry.parquet", industry_rows(*((s, "2020-01-01", None) for s in STOCKS[1:]), (OPEN, "2020-01-01", "2025-06-04"), (OPEN, "2025-06-05", None), (NEW, "2025-06-06", None)))
    put(later / "lists.parquet", pd.DataFrame({"symbol": [*STOCKS, NEW], "name": "N", "listing_date": ["2010-01-04"] * 4 + ["2025-06-06"], "source": "list", "source_timestamp": "x"}))
    put(later / "delistings.parquet", pd.DataFrame({"symbol": ["600009.SH"], "effective_start": [D("2025-06-20")], "retrieved_at": ["2025-07-01T00:00:00+00:00"]}))
    return SimpleNamespace(data=data, later=later, out=tmp_path / "out")


def capture(folder: Path, day: pd.Timestamp, states: dict) -> Path:
    """A closing capture. ``states``: by stock (previous close, close, risk warning), a close of None for a halted one. The one that leaves later is halted, unless it is said to be nowhere."""
    at = f"{day.date()} 17:13:00"
    states = {s: one for s, one in ({**states, LEAVES: states.get(LEAVES, (10.0, None, False))}).items() if one}
    rows = pd.DataFrame([{"symbol": s, "prev_close": p, "close": c, "risk_warning": w} for s, (p, c, w) in states.items()]).assign(trade_date=day, available_at=at)
    rows["trading_status"] = np.where(rows["close"].notna(), "TRADED", "HALTED")
    evidence = rows.drop(columns="close").assign(security_name=rows["symbol"], delisting_period=False, limit_up=np.nan, limit_down=np.nan, total_shares=rows["symbol"].map({OPEN: 2e8, NEW: 3e8}).fillna(1e8), **ORIGIN).assign(available_at=at)
    evidence["float_shares"] = evidence["total_shares"]
    evidence["risk_warning"] = evidence["risk_warning"].astype(object)
    traded = rows[rows["close"].notna()]
    bars = traded[["symbol", "trade_date", "close"]].assign(open=traded["close"], high=traded["close"], low=traded["close"], volume=500.0, amount=500.0 * traded["close"], after_hours_volume=0.0, after_hours_amount=0.0, **ORIGIN).assign(available_at=at)
    put(folder / "daily_bars.parquet", bars), put(folder / "security_evidence.parquet", evidence)
    return folder


EVENINGS = {FIRST: {OPEN: (10.0, 10.2, False), CHAIN: (9.5, 9.6, False), QUIET: (10.0, 10.0, True), HALT: (9.0, None, False)},
            SECOND: {OPEN: (10.2, 10.3, False), CHAIN: (9.6, 9.6, False), QUIET: (10.0, 10.1, None), HALT: (9.0, 9.1, False), NEW: (8.0, 9.0, False)},
            THIRD: {OPEN: (10.3, 10.3, False), CHAIN: (9.6, 9.6, False), QUIET: (10.1, 10.1, False), HALT: (9.1, 9.1, False), NEW: (9.0, 9.0, False)}}


def args_of(world, command: str, **more):
    """What the command line gives, without the command line."""
    given = {"data": world.data, "flows": None, "calendar": None, "workers": 1, "report": None, "without": [], "forward": None, "present": None, "flow_answers": world.later, "flows_from": None, "flow_store": None, "minutes": None,
             "allow_network": False, "vendor": world.later / "vendor", "capture": None, "shares": world.later / "shares.parquet", "industry": world.later / "industry.parquet", "reports": world.later / "reports",
             "lists": world.later / "lists.parquet", "delistings": world.later / "delistings.parquet"}
    return SimpleNamespace(**given | more)


def start(world) -> Path:
    program.cmd_base(args_of(world, "base", to=str(END.date()), pretended_end=str(END.date()), out=world.out / "base"))
    return world.out / "base"


def evening(world, day: pd.Timestamp, on: Path, name: str | None = None, silent=(), states=None, withhold=(), **more) -> tuple[int, Path, dict]:
    out = world.out / (name or str(day.date()))
    vendor = program.Stored(world.later / "vendor", world.later / "shares.parquet", silent, pd.DatetimeIndex(withhold))
    place = capture(world.out / f"capture_{out.name}", day, states or EVENINGS[day])
    whole = world.later / "whole.parquet"                                         # the last whole reading of the share register is older than the evenings
    if not whole.exists():
        put(whole, share_rows(*((s, "2020-01-01", 1e8) for s in (*STOCKS, LEAVES))).assign(retrieved_at="2025-06-03T01:00:00+00:00"))
    code = program.cmd_day(args_of(world, "day", **{"day": str(day.date()), "on": on, "out": out, "capture": place, "shares": whole} | more), vendor)
    return code, out, json.loads((out / "manifest.json").read_text())


def rows(out: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(out / f"{name}.parquet").set_index("symbol")


# -- evenings ---------------------------------------------------------------------------------------------------

def test_evenings_follow_each_other(world):
    """Two evenings in a row: dividends are credited once, a new stock is there from its first session, and every file of the first evening is named again."""
    registered = {name: hash_file(p) for name, p in ((n, program.Raw(world.data, world.data / "u0/flows/v1", world.data, {}).path(n)) for n in TABLES) if p.exists()}
    _, first, said = evening(world, FIRST, start(world))
    assert said["the evening's program refuses"] is None and not len(pd.read_parquet(first / "ex_days.parquet"))
    panel = rows(first, "panel")
    assert panel.loc[CHAIN, ["ca_cash_per_share", "adjust_factor"]].tolist() == pytest.approx([0.5, 10 / 9.5]) and panel.loc[CHAIN, "ca_basis"]
    assert panel.loc[HALT, "ca_cash_per_share"] == 1.0 and panel.loc[HALT, "gap_classification"] == "SUSPENDED" and panel.loc[HALT, "close"] == 9.0                     # the last price, less what was paid
    assert panel.loc[QUIET, "st_status"] == "TRUE" and panel.loc[OPEN, "serving_provider"] == "tencent_eod_snapshot" and panel.loc[OPEN, "available_at"] == FIRST + pd.Timedelta("17:13:00")
    assert rows(first, "bars").index.tolist() == [OPEN, CHAIN, QUIET] and sorted(rows(first, "adjust_factors").index) == [HALT, CHAIN]
    assert rows(first, "shares").index.tolist() == [OPEN] and said["tables"]["shares"][ASKED] == 1 and said["number of shares still unknown"] == []
    assert {p: said["sources"].get(p) for p in lists_read(world)} == lists_read(world)
    assert rows(first, "industry").loc[OPEN, "start_date"] == FIRST and rows(first, "reports").index.tolist() == [QUIET]

    _, second, said = evening(world, SECOND, first)
    panel = rows(second, "panel")
    assert panel.loc[HALT, "ca_cash_per_share"] == 0.0 and not panel.loc[HALT, "ca_basis"] and panel.loc[HALT, "adjust_factor"] == pytest.approx(10 / 9.0)                # paid during the halt, not again
    assert panel.loc[QUIET, "adjust_factor"] == pytest.approx(10 / 9.998) and panel.loc[QUIET, "ca_cash_per_share"] == 0.002                                          # known by its announcement alone
    assert panel.loc[QUIET, "st_status"] == "UNKNOWN" and panel.loc[QUIET, "buy_excluded"]
    assert rows(second, "master").loc[NEW, "listing_date"] == SECOND and rows(second, "adjust_factors").loc[NEW, "hfq_factor"] == 1.0
    assert said["the evening's program refuses"] is None and not rows(second, "panel").loc[NEW, "buy_excluded"]
    more = json.loads((second / "more.json").read_text())
    assert [Path(f["path"]).parent.name for f in more["panel"]["files"]] == [str(FIRST.date()), str(SECOND.date())] and all(hash_file(Path(f["path"])) == f["sha256"] for one in more.values() for f in one["files"])
    assert len(more["master"]["files"]) == len(more["industry"]["files"]) == 1
    assert set(panel.index) == {*STOCKS, NEW, LEAVES} and panel.loc[LEAVES, "gap_classification"] == "SUSPENDED" and "no_row_while_listed" not in said["tables"]["panel"]["checks"]["missing"]                   # no B share
    _, third, said = evening(world, THIRD, second)
    more = json.loads((third / "more.json").read_text())
    assert said["the evening's program refuses"] is None and len(more["master"]["files"]) == len(more["industry"]["files"]) == 1 and len(more["panel"]["files"]) == 3
    assert rows(third, "master").index.tolist() == [NEW] and rows(third, "panel").loc[NEW, "ca_cash_per_share"] == 0
    assert registered == {name: hash_file(program.Raw(world.data, world.data / "u0/flows/v1", world.data, {}).path(name)) for name in registered}
    assert not [p for p in world.out.iterdir() if p.name.startswith(".")]


def ex_days(out: Path) -> pd.DataFrame:
    return pd.read_parquet(out / "ex_days.parquet").set_index("symbol")


def factors_of(out: Path, name: str) -> dict:
    """{day: factor} of one stock in all files that an evening hands on; a (stock, day) in two of them fails."""
    rows = pd.concat([pd.read_parquet(f["path"]) for f in json.loads((out / "more.json").read_text())["adjust_factors"]["files"]])
    assert not rows.duplicated(["symbol", "effective_date"]).any()
    return rows[rows["symbol"].eq(name)].set_index("effective_date")["hfq_factor"].to_dict()


def panel_of(out: Path, name: str) -> pd.DataFrame:
    rows = pd.concat([pd.read_parquet(f["path"]) for f in json.loads((out / "more.json").read_text())["panel"]["files"]])
    assert not rows.duplicated(["symbol", "trade_date"]).any()
    return rows[rows["symbol"].eq(name)].set_index("trade_date").sort_index()


def test_a_step_that_the_vendor_lacks_has_a_stand_in_until_the_vendor_has_it(world):
    """Rule (7): what the exchange says stands in on the evening of the ex-day; the vendor's own step takes its place in every table once it is there, and no file that an evening has named changes."""
    put(world.later / "vendor/adjust_factors.parquet", VENDOR_FACTORS.assign(hfq_factor=VENDOR_FACTORS["hfq_factor"].where(~(VENDOR_FACTORS["symbol"].eq(CHAIN) & VENDOR_FACTORS["hfq_factor"].ne(1.0)), 10 / 9.504)))
    base = start(world)
    code, first, said = evening(world, FIRST, base, withhold=["2025-06-05"])
    assert code == 4 and said["the evening's program refuses"] is None and not said["not read completely"]                         # only the flows are behind; the evening is complete: a stand-in is no gap
    row = ex_days(first).loc[CHAIN]
    assert list(ex_days(first).index) == [HALT, CHAIN] and row["treated"] == "stand-in" and row["ex_date"] == FIRST == row["first_seen"] and row["retrieved_at"] == "2025-06-06T00:00:00+08:00"
    assert row[["close_before", "reference_price", "step_exchange", "step_terms", "cash_per_share", "new_shares_per_share"]].tolist() == pytest.approx([10.0, 9.5, 10 / 9.5, 10 / 9.5, 0.5, 0.0])
    panel, factor = rows(first, "panel").loc[CHAIN], rows(first, "adjust_factors").loc[CHAIN]
    assert panel[["adjust_factor", "ca_cash_per_share"]].tolist() == pytest.approx([10 / 9.5, 0.5]) and not panel["buy_excluded"]
    assert factor[["source", "source_endpoint", "quality_status", "retrieved_at"]].tolist() == ["exchange previous close", "tencent_eod_snapshot", "STAND_IN", "2025-06-05T17:13:00+08:00"] and factor["hfq_factor"] == pytest.approx(10 / 9.5)

    _, silent, _ = evening(world, SECOND, first, name="still", withhold=["2025-06-05"])                                              # nothing new: the stand-in goes on
    assert ex_days(silent).loc[CHAIN, "treated"] == "stand-in" and ex_days(silent).loc[CHAIN, "first_seen"] == FIRST and factors_of(silent, CHAIN) == {FIRST: pytest.approx(10 / 9.5)}
    assert CHAIN not in rows(silent, "adjust_factors").index and panel_of(silent, CHAIN).loc[SECOND, "adjust_factor"] == pytest.approx(10 / 9.5)

    untouched = {p: hash_file(p) for p in first.iterdir()}
    code, second, said = evening(world, SECOND, first)
    assert not said["not read completely"] and ex_days(second).loc[CHAIN, "treated"] == "known since" and ex_days(second).loc[CHAIN, "reason"] == "the vendor has the step since 2025-06-06, before that: stand-in"
    assert factors_of(second, CHAIN) == {FIRST: pytest.approx(10 / 9.504)} and panel_of(second, CHAIN)["adjust_factor"].tolist() == pytest.approx([10 / 9.504] * 2)
    assert said["tables"]["panel"]["ex-days"]["rows of earlier evenings made again"] == {CHAIN: "2025-06-05", HALT: "2025-06-05"}
    assert untouched == {p: hash_file(p) for p in first.iterdir()} and set(said["files of earlier evenings that this one replaces"]) == {"panel", "adjust_factors"}
    _, third, said = evening(world, THIRD, second)
    assert ex_days(third).loc[CHAIN, "treated"] == "known since" and not (third / "adjust_factors.parquet").exists() and panel_of(third, CHAIN)["adjust_factor"].tolist() == pytest.approx([10 / 9.504] * 3)


def test_the_second_evening_on_the_stand_in_ends_where_the_vendor_would_have_led(world, monkeypatch):
    """With the vendor's step a day late, every table of the second evening is the one that it would have been in time."""
    made = program.evening_panel

    def watched(before, *more):
        assert not before.factors.duplicated(["symbol", "effective_date"]).any() and not before.dividends.duplicated(["symbol", "ex_date", "action_type"]).any()
        return made(before, *more)

    monkeypatch.setattr(program, "evening_panel", watched)
    base = start(world)
    for name, late in (("in time", []), ("late", ["2025-06-05"])):
        evening(world, FIRST, base, name=f"{name} 1", withhold=late)
        evening(world, SECOND, world.out / f"{name} 1", name=f"{name} 2")
    for name in ("panel", "adjust_factors", "dividends", "bars"):
        one, two = (pd.concat([pd.read_parquet(f["path"]) for f in json.loads((world.out / f"{when} 2/more.json").read_text())[name]["files"]]).sort_values(list(TABLES[name].keys)).reset_index(drop=True) for when in ("in time", "late"))
        pd.testing.assert_frame_equal(one, two)


@pytest.mark.parametrize("why, name, step", [("no distribution", OPEN, 10 / 8.0), ("the terms give another step", CHAIN, 10 / 8.0), ("is not complete", CHAIN, 10 / 9.5), ("no previous close", CHAIN, None)])
def test_an_ex_day_without_a_stand_in_keeps_the_stock_from_being_bought(world, why, name, step):
    """Not in the table of the evening, five per cent away from its terms, a table that was read too early, no previous close from the exchange: nothing stands in, the stock is not to be bought and named."""
    price = 10 / step if step else np.nan
    states = EVENINGS[FIRST] | {name: (price, 8.0 if price == 8.0 else 9.6, False)}
    vendor = program.Stored(world.later / "vendor", world.later / "shares.parquet", withheld=[FIRST])
    if why == "is not complete":
        vendor.now = lambda day: day + pd.Timedelta("21:59:00")
    place = capture(world.out / "c", FIRST, states)
    program.cmd_day(args_of(world, "day", day=str(FIRST.date()), on=start(world), out=world.out / "x", capture=place, shares=put(world.later / "whole.parquet", pd.read_parquet(world.later / "shares.parquet"))), vendor)
    row, panel = ex_days(world.out / "x").loc[name], rows(world.out / "x", "panel").loc[name]
    assert row["treated"] == "unresolved" and why in row["reason"] and name not in [k for p in (world.out / "x").glob("adjust_factors.parquet") for k in pd.read_parquet(p)["symbol"]]
    assert panel["buy_excluded"] and "adjustment_unknown" in panel["buy_excluded_reason"] and panel["adjust_factor"] == 1.0
    assert not rows(world.out / "x", "panel").loc[QUIET if name == CHAIN else CHAIN, "buy_excluded_reason"].count("adjustment_unknown")


def test_an_unresolved_ex_day_is_made_good_when_the_vendor_has_it(world):
    base = start(world)
    _, first, _ = evening(world, FIRST, base, silent=[CHAIN])                                                                      # neither a step nor a distribution
    assert ex_days(first).loc[CHAIN, "treated"] == "unresolved" and np.isnan(ex_days(first).loc[CHAIN, "cash_per_share"])
    _, second, said = evening(world, SECOND, first)
    panel = panel_of(second, CHAIN)
    assert panel["adjust_factor"].tolist() == pytest.approx([10 / 9.5] * 2) and panel["ca_cash_per_share"].tolist() == [0.5, 0.0] and not panel["buy_excluded"].any()
    assert ex_days(second).loc[CHAIN, "reason"] == "the vendor has the step since 2025-06-06, before that: unresolved"
    paid = pd.concat([pd.read_parquet(f["path"]) for f in json.loads((second / "more.json").read_text())["dividends"]["files"]])
    assert paid[paid["symbol"].eq(CHAIN)]["ex_date"].tolist() == [FIRST] and not paid.duplicated(["symbol", "ex_date", "action_type"]).any()


def sessions_after(world, states: dict, number: int, on: Path, **more) -> list[Path]:
    """Quiet evenings in a row after FIRST: nobody moves."""
    out = []
    for day in SESSIONS[SESSIONS > FIRST][:number]:
        evening(world, day, on, states={s: (c if c else p, c, False) for s, (p, c, _) in states.items()}, **more)
        on = world.out / str(day.date())
        out.append(on)
    return out


def test_after_five_sessions_a_stand_in_is_kept_and_named_and_a_move_without_one_is_none(world):
    states = {s: EVENINGS[FIRST][s] for s in (CHAIN, QUIET, HALT)} | {OPEN: (8.0, 8.1, False)}                                     # OPEN falls by a fifth on paper, and no table knows why
    _, first, _ = evening(world, FIRST, start(world), states=states, withhold=["2025-06-05", "2025-06-06"])
    evenings = [first, *sessions_after(world, states, 6, first, withhold=["2025-06-05", "2025-06-06"])]
    told = [ex_days(out)["treated"].to_dict() for out in evenings]
    assert [one[CHAIN] for one in told] == ["stand-in"] * 5 + ["stand-in after the fifth session"] * 2
    assert [one.get(OPEN) for one in told] == ["unresolved"] * 5 + [None] * 2                                                      # no longer among the days that are handed on, but still asked for
    assert [rows(out, "panel").loc[OPEN, "buy_excluded"] for out in evenings] == [True] * 5 + [False] * 2 and rows(evenings[-1], "panel").loc[OPEN, "adjust_factor"] == 1.0
    assert pd.read_parquet(evenings[-1] / "ex_days_remembered.parquet").set_index("symbol").loc[OPEN, "treated"] == "no change after the fifth session"
    vendor = pd.concat([VENDOR_FACTORS, factor_rows((OPEN, "2025-06-05", 1.25))], ignore_index=True)
    put(world.later / "vendor/adjust_factors.parquet", vendor)
    day = SESSIONS[SESSIONS > FIRST][6]
    _, last, _ = evening(world, day, evenings[-1], states={s: (c if c else p, c, False) for s, (p, c, _) in states.items()})
    assert ex_days(last).loc[[CHAIN, OPEN], "treated"].tolist() == ["known since"] * 2 and panel_of(last, OPEN)["adjust_factor"].tolist() == [1.25] * 8


def test_a_page_that_was_not_read_ends_no_waiting(world):
    """After the fifth session only a page that was read and shows nothing is an answer."""
    states = {s: EVENINGS[FIRST][s] for s in (CHAIN, QUIET, HALT)} | {OPEN: (8.0, 8.1, False)}
    _, first, _ = evening(world, FIRST, start(world), states=states)
    last = sessions_after(world, states, 4, first)[-1]
    vendor = Forgetful(world.later / "vendor", world.later / "shares.parquet")
    vendor.lacks = {"adjust_factors": [[(OPEN, None)]]}
    day = SESSIONS[SESSIONS > FIRST][4]
    place = capture(world.out / "c", day, {s: (c if c else p, c, False) for s, (p, c, _) in states.items()})
    assert program.cmd_day(args_of(world, "day", day=str(day.date()), on=last, out=world.out / "x", capture=place, shares=world.later / "whole.parquet"), vendor) == 4
    assert ex_days(world.out / "x").loc[OPEN, "treated"] == "unresolved" and rows(world.out / "x", "panel").loc[OPEN, "buy_excluded"]


def test_no_row_of_the_day_after_is_handed_on(world):
    """The register of shares and Shenwan's list, read later, already have what becomes public tomorrow."""
    shares, lists = (pd.read_parquet(world.later / f"{name}.parquet") for name in ("shares", "industry"))
    tomorrow = share_rows((OPEN, "2025-06-05", 2e8), (OPEN, "2025-06-06", 4e8)).assign(available_at=[FIRST, SECOND])
    put(world.later / "shares.parquet", pd.concat([shares[~shares["effective_date"].eq(FIRST)], tomorrow], ignore_index=True))
    put(world.later / "industry.parquet", pd.concat([lists, industry_rows((CHAIN, "2025-06-05", None), (QUIET, "2025-06-06", None)).assign(available_at=SECOND)], ignore_index=True))
    _, first, _ = evening(world, FIRST, start(world))
    assert held(first, "shares")["total_shares"].tolist() == [2e8] and (program.later.moments(held(first, "industry")["available_at"]) <= FIRST + program.later.LATEST).all() and set(held(first, "industry")["symbol"]) == {OPEN}
    put(world.later / "whole.parquet", pd.read_parquet(world.later / "shares.parquet").assign(retrieved_at="2025-07-01T01:00:00+00:00"))                       # a whole reading made since
    _, again, _ = evening(world, FIRST, world.out / "base", name="again")
    assert held(again, "shares")["total_shares"].tolist() == [2e8]


def test_a_second_distribution_is_not_the_first_one_dated_otherwise(world):
    """Two distributions of nearly the same size: a stand-in of the first that was kept says nothing of the second, whose own step comes from the vendor a day late."""
    days, quiet = SESSIONS[SESSIONS > FIRST], {OPEN: (10.0, 10.0, False), QUIET: (10.0, 10.0, False), HALT: (9.0, 9.0, False), CHAIN: (9.5, 9.5, False)}
    first_pages = VENDOR_FACTORS[~(VENDOR_FACTORS["symbol"].eq(CHAIN) & VENDOR_FACTORS["hfq_factor"].ne(1.0))]
    put(world.later / "vendor/adjust_factors.parquet", first_pages)
    _, on, _ = evening(world, FIRST, start(world), states=EVENINGS[FIRST] | {CHAIN: (9.5, 9.5, False)})
    for day in days[:7]:
        _, on, _ = evening(world, day, on, states=quiet)
    _, on, _ = evening(world, days[7], on, states=quiet | {CHAIN: (9.1, 9.1, False)})
    assert ex_days(on).loc[[CHAIN]].set_index("ex_date")["treated"].to_dict() == {FIRST: "stand-in after the fifth session", days[7]: "unresolved"}
    put(world.later / "vendor/corporate_actions.parquet", pd.concat([VENDOR_DIVIDENDS, dividend_rows((CHAIN, str(days[7].date()), 0.4))]))
    put(world.later / "vendor/adjust_factors.parquet", pd.concat([first_pages, factor_rows((CHAIN, str(days[7].date()), 9.5 / 9.1))]))
    _, on, _ = evening(world, days[8], on, states=quiet | {CHAIN: (9.1, 9.1, False)})
    assert factors_of(on, CHAIN) == {FIRST: pytest.approx(10 / 9.5), days[7]: pytest.approx(10 / 9.1)} and ex_days(on).loc[[CHAIN]].set_index("ex_date")["treated"].to_dict() == {FIRST: "stand-in after the fifth session", days[7]: "known since"}
    assert panel_of(on, CHAIN).loc[days[7]:, "adjust_factor"].tolist() == pytest.approx([10 / 9.1] * 2) and not panel_of(on, CHAIN).loc[days[8], "buy_excluded"]


@pytest.mark.parametrize("known", [True, False])
def test_an_ex_day_of_the_study_in_the_errata_settles_a_changed_page(world, known):
    """The study's own steps stay what they are; that the vendor has one more of them is no change once the errata name the day."""
    put_errata(world.data, *([(CHAIN, "2025-05-20", "step missing", 1.1, 1.0)] if known else []))
    later_page = VENDOR_FACTORS.assign(hfq_factor=VENDOR_FACTORS["hfq_factor"] * np.where(VENDOR_FACTORS["symbol"].eq(CHAIN) & VENDOR_FACTORS["effective_date"].eq(FIRST), 1.1, 1.0))
    put(world.later / "vendor/adjust_factors.parquet", pd.concat([later_page, factor_rows((CHAIN, "2025-05-20", 1.1))], ignore_index=True))
    _, first, _ = evening(world, FIRST, start(world))
    assert (CHAIN in ex_days(first).index) != known and bool(rows(first, "panel").loc[CHAIN, "buy_excluded"]) != known
    assert factors_of(first, CHAIN) == ({FIRST: pytest.approx(10 / 9.5)} if known else {})


def test_an_ex_day_that_only_the_errata_name_is_used(world, monkeypatch):
    """Nothing moved, nothing was announced and nothing is open: the stock is asked for because the errata name a day of it, and its rows since then are made again. A row without a step is none."""
    monkeypatch.setattr(program, "END", END)
    _, first, _ = evening(world, FIRST, start(world))
    put_errata(world.data, (OPEN, "2025-06-05", "step missing", 10 / 9.6, 0.4), (QUIET, "2025-06-05", "no price proves it", np.nan, 0.1))
    _, second, said = evening(world, SECOND, first)
    assert factors_of(second, OPEN) == {FIRST: pytest.approx(10 / 9.6)} and panel_of(second, OPEN)["adjust_factor"].tolist() == pytest.approx([10 / 9.6] * 2) and panel_of(second, OPEN)["ca_cash_per_share"].tolist() == [0.4, 0.0]
    assert said["tables"]["panel"]["ex-days"]["asked because"]["the errata name an ex-day"] == 1 and said["tables"]["panel"]["ex-days"]["rows of earlier evenings made again"] == {OPEN: "2025-06-05"}
    assert factors_of(second, QUIET) == {SECOND: pytest.approx(10 / 9.998)} and held(second, "dividends").query("symbol == @OPEN")["source"].tolist() == ["factor_errata.csv"]
    _, _, said = evening(world, THIRD, second)
    assert said["tables"]["panel"]["ex-days"]["asked because"]["the errata name an ex-day"] == 0


def vendor_says(world, step=10 / 9.5, paid=0.5) -> None:
    """The vendor's pages of CHAIN for the ex-day FIRST: the step (none: it shows none) and the cash (none: no row; 0: a row without terms)."""
    others = VENDOR_FACTORS[~(VENDOR_FACTORS["symbol"].eq(CHAIN) & VENDOR_FACTORS["effective_date"].eq(FIRST))]
    put(world.later / "vendor/adjust_factors.parquet", pd.concat([others, *([factor_rows((CHAIN, "2025-06-05", step))] if step else [])], ignore_index=True))
    rest = VENDOR_DIVIDENDS[VENDOR_DIVIDENDS["symbol"].ne(CHAIN)]
    put(world.later / "vendor/corporate_actions.parquet", pd.concat([rest, *([dividend_rows((CHAIN, "2025-06-05", paid))] if paid is not None else [])], ignore_index=True))


def asked_for(out: Path) -> dict:
    rows = pd.read_parquet(out / "asked_again.parquet")
    return {why: sorted(one["symbol"]) for why, one in rows.groupby("why")}


SIZE, NO_TERMS = "the vendor's step is not the exchange's", "a step without its terms"


NEAR, FAR = 1.08, 1.5          # two sizes of a step that the exchange has as 1.0526: 2.6 % away, which is used and named, and 42.5 %, which keeps the stock from being bought


def test_a_step_of_another_size_than_the_exchanges_is_named_and_asked_for_until_the_vendor_mends_it(world, capsys):
    """Vendor 1.08, exchange 1.0526: the step is used, as rule (7) says, and everybody can read it. When the vendor mends it, every row since the ex-day is the one that it would have been in time."""
    vendor_says(world, NEAR)
    base = start(world)
    _, first, said = evening(world, FIRST, base)
    told = [{"symbol": CHAIN, "ex_date": "2025-06-05", "vendor": 1.08, "exchange": 1.052632}]
    printed = json.loads((text := capsys.readouterr().out)[text.rindex("\n{"):])
    assert said["size disputed"] == printed["size disputed"] == told and printed["asked again on the next evening"][SIZE] == [f"{CHAIN} 2025-06-05"] and asked_for(first)[SIZE] == [CHAIN]
    more = json.loads((first / "more.json").read_text())
    assert more["adjust_factors"]["size disputed"] == told and more["shares"]["still different"] == [] and set(more["adjust_factors"]) == {"files", "fetched up to", "size disputed"}
    assert json.loads((base / "more.json").read_text())["adjust_factors"]["size disputed"] == [] == json.loads((base / "more.json").read_text())["shares"]["still different"]
    assert not len(ex_days(first)) and not rows(first, "panel").loc[CHAIN, "buy_excluded"] and rows(first, "panel").loc[CHAIN, "adjust_factor"] == NEAR
    _, second, said = evening(world, SECOND, first)
    assert said["size disputed"] == told and said["tables"]["panel"]["ex-days"]["asked because"][SIZE] == 1 and said["tables"]["panel"]["ex-days"]["replaced"] == {"steps": {}, "terms": {}} and not said["files of earlier evenings that this one replaces"].get("panel")
    vendor_says(world)
    _, third, said = evening(world, THIRD, second)
    assert said["tables"]["panel"]["ex-days"]["replaced"]["steps"] == {f"{CHAIN} 2025-06-05": {"was": 1.08, "now": 1.052632, "source was": "made up", "source now": "made up"}} and said["size disputed"] == [] and SIZE not in asked_for(third)
    on = base
    for day in (FIRST, SECOND, THIRD):
        _, on, _ = evening(world, day, on, name=f"in time {day.date()}")
    for name in ("panel", "adjust_factors", "dividends"):
        one, two = (held(out, name).sort_values(list(TABLES[name].keys)).reset_index(drop=True) for out in (on, third))
        pd.testing.assert_frame_equal(one, two)


def test_what_is_replaced_is_named_by_what_by_and_a_step_of_tonight_is_not():
    """A step that the files of earlier evenings had otherwise, had not, or had from somebody else."""
    was = factor_rows((CHAIN, "1900-01-01", 2.0), (CHAIN, "2025-06-03", 3.0), (CHAIN, "2025-06-04", 3.3), (OPEN, "1900-01-01", 1.0), (OPEN, "2025-06-04", 1.1))
    now = factor_rows((CHAIN, "1900-01-01", 2.0), (CHAIN, "2025-06-03", 2.4), (CHAIN, "2025-06-04", 2.64), (CHAIN, "2025-06-05", 5.28), (CHAIN, "2025-06-06", 6.0), (OPEN, "1900-01-01", 1.0), (OPEN, "2025-06-04", 1.1))
    now.loc[now["symbol"].eq(OPEN), "source"] = "factor_errata.csv"
    found = program.replaced_steps(was, now, {CHAIN: D("2025-06-03"), OPEN: END}, FIRST)
    assert found == {f"{CHAIN} 2025-06-03": {"was": 1.5, "now": 1.2, "source was": "made up", "source now": "made up"}, f"{CHAIN} 2025-06-05": {"was": None, "now": 2.0, "source was": None, "source now": "made up"},
                     f"{OPEN} 2025-06-04": {"was": 1.1, "now": 1.1, "source was": "made up", "source now": "factor_errata.csv"}}


def test_the_two_names_in_more_change_neither_the_verdict_nor_the_exit_code(world):
    """The reader of the evening's program knows both, and what it reads is what was written."""
    vendor_says(world, NEAR)
    shares = pd.read_parquet(world.later / "shares.parquet")
    put(world.later / "shares.parquet", shares[shares["symbol"].ne(OPEN)])
    _, first, said = evening(world, FIRST, start(world))
    assert said["the evening's program refuses"] is None and said["size disputed"] and said["number of shares still unknown"] == [OPEN]
    assert program.exit_code(said | {"behind": {}}) == 0
    read = program.read_more(json.loads((first / "more.json").read_text()))
    assert len(read["shares"].different) == 1 and read["adjust_factors"].disputed == ((CHAIN, FIRST, NEAR, 1.052632),)
    _, second, said = evening(world, SECOND, first)
    assert said["the evening's program refuses"] is None and json.loads((second / "more.json").read_text())["shares"]["still different"] == [{"symbol": OPEN, "total": [1e8, 2e8], "listed": [1e8, 2e8]}]


@pytest.mark.parametrize("wrong", [NEAR, FAR])
def test_a_wrong_step_that_the_vendor_takes_back_before_it_gives_the_right_one(world, wrong):
    """In between nobody knows, and the stock is not to be bought."""
    vendor_says(world, wrong)
    _, first, _ = evening(world, FIRST, start(world))
    vendor_says(world, None)
    _, second, said = evening(world, SECOND, first)
    assert rows(second, "panel").loc[CHAIN, "buy_excluded"] and "2025-06-05 is gone" in ex_days(second).loc[CHAIN, "reason"] and factors_of(second, CHAIN) == {FIRST: wrong} and bool(said["size disputed"]) == (wrong == NEAR)
    vendor_says(world)
    _, third, said = evening(world, THIRD, second)
    assert factors_of(third, CHAIN) == {FIRST: pytest.approx(10 / 9.5)} and not panel_of(third, CHAIN)["buy_excluded"].iloc[-1] and said["size disputed"] == [] and SIZE not in asked_for(third)


def test_a_step_that_comes_late_with_another_size_is_disputed_and_the_errata_settle_it(world, monkeypatch):
    monkeypatch.setattr(program, "END", END)
    vendor_says(world, None)
    _, first, _ = evening(world, FIRST, start(world))
    assert ex_days(first).loc[CHAIN, "treated"] == "stand-in" and asked_for(first) == {program.later.NO_STEP: [CHAIN]}
    vendor_says(world, NEAR)
    _, second, said = evening(world, SECOND, first)
    assert factors_of(second, CHAIN) == {FIRST: NEAR} and [x["symbol"] for x in said["size disputed"]] == [CHAIN] and ex_days(second).loc[CHAIN, "treated"] == "known since"
    assert said["tables"]["panel"]["ex-days"]["replaced"]["steps"][f"{CHAIN} 2025-06-05"] == {"was": 1.052632, "now": NEAR, "source was": "exchange previous close", "source now": "made up"}
    put_errata(world.data, (CHAIN, "2025-06-05", "step too large", 10 / 9.5, 0.5))
    _, third, said = evening(world, THIRD, second)
    assert factors_of(third, CHAIN) == {FIRST: pytest.approx(10 / 9.5)} and said["size disputed"] == [] and asked_for(third) == {}


def test_from_five_percent_on_a_step_of_another_size_keeps_a_stock_from_being_bought(world):
    """Measured on the two steps. The vendor's number is used in either case; only the nearer one stands among the disputed sizes, and the other among the ex-days that are not settled."""
    base = start(world)
    for apart, kept in ((0.0499, False), (-0.0499, False), (0.0501, True), (-0.0501, True)):
        vendor_says(world, 10 / 9.5 * (1 + apart))
        _, out, said = evening(world, FIRST, base, name=f"{apart}")
        assert bool(rows(out, "panel").loc[CHAIN, "buy_excluded"]) == kept == (CHAIN in ex_days(out).index) == (len(said["size disputed"]) == 0) and rows(out, "panel").loc[CHAIN, "adjust_factor"] == pytest.approx(10 / 9.5 * (1 + apart))
        assert json.loads((out / "more.json").read_text())["adjust_factors"]["size disputed"] == said["size disputed"] and said["asked again on the next evening"][SIZE] == [f"{CHAIN} 2025-06-05"] and program.later.NO_STEP not in asked_for(out)
    assert ex_days(out).loc[CHAIN, ["treated", "reason"]].tolist() == ["unresolved", "the vendor's step is 5.01% away from the exchange's"] and ex_days(out).loc[CHAIN, ["step_exchange", "close_before", "reference_price"]].tolist() == [pytest.approx(10 / 9.5), 10.0, 9.5]


@pytest.mark.parametrize("ends", ["the vendor mends it", "the errata settle it"])
def test_a_step_that_is_far_off_is_not_released_after_five_sessions(world, monkeypatch, ends):
    """It is asked for on every evening. The evening that reads the right number uses it at once, and then every row since the ex-day is the one that it would have been in time."""
    monkeypatch.setattr(program, "END", END)
    vendor_says(world, FAR)
    base = start(world)
    _, first, _ = evening(world, FIRST, base)
    quiet = {s: (c if c else p, c, False) for s, (p, c, _) in EVENINGS[FIRST].items()}
    evenings = [first, *sessions_after(world, quiet, 7, first)]
    said = [json.loads((out / "manifest.json").read_text()) for out in evenings]
    assert all(ex_days(out).loc[CHAIN, "treated"] == "unresolved" and panel_of(out, CHAIN)["buy_excluded"].iloc[-1] and factors_of(out, CHAIN) == {FIRST: FAR} for out in evenings)
    assert [one["tables"]["panel"]["ex-days"]["asked because"][SIZE] for one in said] == [0] + [1] * 7 and not any(one["size disputed"] for one in said)
    vendor_says(world) if ends == "the vendor mends it" else put_errata(world.data, (CHAIN, "2025-06-05", "step too large", 10 / 9.5, 0.5))
    last = SESSIONS[SESSIONS > FIRST][7]
    _, out, now = evening(world, last, evenings[-1], states=quiet)
    assert ex_days(out).loc[CHAIN, "treated"] == "known since" and not panel_of(out, CHAIN)["buy_excluded"].iloc[-1] and factors_of(out, CHAIN) == {FIRST: pytest.approx(10 / 9.5)} and SIZE not in asked_for(out)
    if ends == "the vendor mends it":
        _, on, _ = evening(world, FIRST, base, name="in time")
        for day in SESSIONS[SESSIONS > FIRST][:8]:
            _, on, _ = evening(world, day, on, name=f"in time {day.date()}", states=quiet)
        one, two = (held(o, "panel").sort_values(list(TABLES["panel"].keys)).reset_index(drop=True) for o in (on, out))
        since = [c for c in one if not c.startswith("buy_excluded")]                                                            # that the stock was not to be bought stays true of those evenings
        pd.testing.assert_frame_equal(one[since], two[since])


def test_a_stand_in_stays_while_the_vendor_has_a_step_that_is_far_off(world):
    """The exchange's own step is in use; the vendor then shows one that is 42 % larger. The stock is unresolved, also after five sessions, until the vendor comes nearer than 5 %."""
    vendor_says(world, None)
    _, first, _ = evening(world, FIRST, start(world))
    vendor_says(world, FAR)
    quiet = {s: (c if c else p, c, False) for s, (p, c, _) in EVENINGS[FIRST].items()}
    evenings = sessions_after(world, quiet, 7, first)
    for out in evenings:
        assert factors_of(out, CHAIN) == {FIRST: pytest.approx(10 / 9.5)} and held(out, "adjust_factors").query("symbol == @CHAIN")["source"].tolist() == ["exchange previous close"] and panel_of(out, CHAIN)["buy_excluded"].iloc[-1]
        assert ex_days(out).loc[CHAIN, ["treated", "reason"]].tolist() == ["unresolved", "the vendor's step is 42.50% away from the exchange's, and the stand-in stays"] and asked_for(out) == {SIZE: [CHAIN]}
    last = SESSIONS[SESSIONS > FIRST][7]
    vendor_says(world, NEAR)
    _, out, said = evening(world, last, evenings[-1], states=quiet)
    assert factors_of(out, CHAIN) == {FIRST: NEAR} and ex_days(out).loc[CHAIN, "treated"] == "known since" and len(said["size disputed"]) == 1 and not panel_of(out, CHAIN)["buy_excluded"].iloc[-1]


@pytest.mark.parametrize("apart, used", [(0.0049, True), (-0.0049, True), (0.0051, False), (-0.0051, False), (0.02, False)])
@pytest.mark.parametrize("wrong", [NEAR, FAR])
def test_a_later_number_near_the_exchanges_is_used_and_any_other_is_a_change(world, wrong, apart, used):
    """Within half a percent: used on the evening that reads it. Farther off: an earlier step that has changed, and the stock is unresolved with what was stored."""
    vendor_says(world, wrong)
    _, first, _ = evening(world, FIRST, start(world))
    vendor_says(world, 10 / 9.5 * (1 + apart))
    _, second, said = evening(world, SECOND, first)
    assert factors_of(second, CHAIN) == {FIRST: pytest.approx(10 / 9.5 * (1 + apart) if used else wrong)} and bool(panel_of(second, CHAIN)["buy_excluded"].iloc[-1]) != used
    if not used:
        assert ex_days(second).loc[CHAIN, "treated"] == "unresolved" and "2025-06-05 has another size" in ex_days(second).loc[CHAIN, "reason"]
    vendor_says(world)
    _, third, said = evening(world, THIRD, second)
    assert factors_of(third, CHAIN) == {FIRST: pytest.approx(10 / 9.5)} and not panel_of(third, CHAIN)["buy_excluded"].iloc[-1] and said["size disputed"] == []


@pytest.mark.parametrize("at_first", [None, 0.0])
def test_a_step_without_its_row_in_the_dividend_table_is_asked_for_and_the_row_comes_late(world, at_first):
    """The price is right on the first evening; the table of distributions gets its row on the evening on which the vendor has it, and then every table is the one that it would have been in time."""
    vendor_says(world, paid=at_first)
    base = start(world)
    _, first, said = evening(world, FIRST, base)
    assert asked_for(first) == {NO_TERMS: [CHAIN]} and rows(first, "panel").loc[CHAIN, ["ca_cash_per_share", "ca_basis"]].tolist() == [pytest.approx(0.5), "factor_value_equivalent"] and said["size disputed"] == []
    vendor_says(world)
    _, second, said = evening(world, SECOND, first)
    was = [] if at_first is None else [[0.0, 0.0, 0.0]]
    assert said["tables"]["panel"]["ex-days"]["replaced"] == {"steps": {}, "terms": {f"{CHAIN} 2025-06-05": {"was": was, "now": [[0.5, 0.0, 0.0]]}}} and asked_for(second) == {}
    assert said["tables"]["panel"]["ex-days"]["rows of earlier evenings made again"] == {CHAIN: "2025-06-05"} and panel_of(second, CHAIN)["ca_basis"].tolist() == ["corporate_action", ""]
    on = base
    for day in (FIRST, SECOND):
        _, on, _ = evening(world, day, on, name=f"in time {day.date()}")
    for name in ("panel", "adjust_factors", "dividends"):
        pd.testing.assert_frame_equal(*(held(out, name).sort_values(list(TABLES[name].keys)).reset_index(drop=True) for out in (on, second)))


def test_terms_that_do_not_come_are_asked_for_as_long_as_a_step_and_then_named(world, monkeypatch, capsys):
    """Beijing: the vendor has the day and never the terms. Nobody asks after five sessions; the list, the manifest and what is printed go on to name it, until terms come or the errata settle it."""
    vendor_says(world, paid=0.0)
    _, first, _ = evening(world, FIRST, start(world))
    quiet = {s: (c if c else p, c, False) for s, (p, c, _) in EVENINGS[FIRST].items()}
    evenings = [first, *sessions_after(world, quiet, 6, first)]
    said = [json.loads((out / "manifest.json").read_text()) for out in evenings]
    assert [NO_TERMS in one["asked again on the next evening"] for one in said] == [True] * 5 + [False] * 2 and [one["tables"]["panel"]["ex-days"]["asked because"][NO_TERMS] for one in said] == [0, 1, 1, 1, 1, 1, 0]
    assert all(asked_for(out)[NO_TERMS] == [CHAIN] and one["steps without terms"] == [f"{CHAIN} 2025-06-05"] for out, one in zip(evenings, said))
    assert json.loads((text := capsys.readouterr().out)[text.rindex("\n{"):])["steps without terms"] == [f"{CHAIN} 2025-06-05"]
    last, moved = SESSIONS[SESSIONS > FIRST][6], quiet | {CHAIN: (quiet[CHAIN][0] - 0.5, quiet[CHAIN][0] - 0.5, False)}
    put_errata(world.data, (CHAIN, "2025-06-05", "x", 10 / 9.5, 0.5))
    _, settled, one = evening(world, last, evenings[-1], name="settled", states=moved)
    assert f"{CHAIN} 2025-06-05" not in one["steps without terms"]
    put_errata(world.data)
    vendor_says(world)
    _, come, one = evening(world, last, evenings[-1], name="come", states=moved)
    assert f"{CHAIN} 2025-06-05" not in one["steps without terms"] and held(come, "dividends").query("symbol == @CHAIN")["cash_dividend_per_share"].tolist() == [0.5]


def paid_in(world, *parts) -> None:
    """What the vendor's page says CHAIN pays on FIRST: (cash, new shares) for each row."""
    rest = VENDOR_DIVIDENDS[VENDOR_DIVIDENDS["symbol"].ne(CHAIN)]
    put(world.later / "vendor/corporate_actions.parquet", pd.concat([rest, *(dividend_rows((CHAIN, "2025-06-05", cash)).assign(stock_dividend_ratio=new) for cash, new in parts)], ignore_index=True))


@pytest.mark.parametrize("before, after", [([(0.5, 0.0)], [(0.5, 0.0), (0.0, 0.1)]), ([(0.3, 0.0)], [(0.3, 0.0), (0.2, 0.0)]), ([(0.5, 0.0), (0.0, 0.1)], [(0.5, 0.0)]), ([(0.5, 0.0), (0.0, 0.1)], [(0.0, 0.1), (0.5, 0.0)]), ([(0.5, 0.0)], [(0.25, 0.0), (0.25, 0.1)]), ([(0.5, 0.0)], [])],
                         ids=["a row more", "the same kind twice", "a row less", "another order", "one row in two", "no row any more"])
def test_the_terms_of_an_open_ex_day_count_as_a_whole(world, before, after):
    """All rows that the vendor has for the day, or none: on every evening while the size of the step stays open, and a day whose rows are gone is named."""
    vendor_says(world, NEAR)
    paid_in(world, *before)
    _, on, _ = evening(world, FIRST, start(world))
    paid_in(world, *after)
    quiet = {s: (c if c else p, c, False) for s, (p, c, _) in EVENINGS[FIRST].items()}
    told = []
    for out in sessions_after(world, quiet, 3, on):
        said = json.loads((out / "manifest.json").read_text())["tables"]
        assert sorted(map(tuple, held(out, "dividends").query("symbol == @CHAIN")[["cash_dividend_per_share", "stock_dividend_ratio"]].to_numpy().tolist())) == sorted(after)
        told.append((said["panel"]["ex-days"]["replaced"]["terms"], said["dividends"].get("the source no longer has")))
    same = sorted(before) == sorted(after)
    changed = {} if same else {f"{CHAIN} 2025-06-05": {"was": [[c, n, 0.0] for c, n in before], "now": [[c, n, 0.0] for c, n in after]}}
    assert told == [(changed, None if after else [f"{CHAIN} 2025-06-05"]), ({}, None), ({}, None)]
    row = held(out, "panel").query("symbol == @CHAIN and trade_date == @FIRST").iloc[0]
    assert len(held(out, "panel").query("symbol == @CHAIN and trade_date == @FIRST")) == 1 and row["ca_basis"] == "factor_value_equivalent"


def test_a_row_that_stands_twice_on_a_page_counts_once(world):
    """The evening's program refuses a table with two rows of which every number is the same, and so no later evening could stand on this one. The step says what was paid; the day is named."""
    paid_in(world, (0.25, 0.0), (0.25, 0.0))
    _, first, said = evening(world, FIRST, start(world))
    one = said["tables"]["dividends"]
    assert said["the evening's program refuses"] is None and one["the same row twice"] == [f"{CHAIN} 2025-06-05"] and held(first, "dividends").query("symbol == @CHAIN")["cash_dividend_per_share"].tolist() == [0.25]
    assert [x for x in said["tables"]["panel"][program.OTHER_TERMS] if CHAIN in str(x)] and rows(first, "panel").loc[CHAIN, "ca_basis"] == "factor_value_equivalent"
    _, _, said = evening(world, SECOND, first)
    assert said["the evening's program refuses"] is None and "the same row twice" not in said["tables"]["dividends"]


def test_rows_that_are_gone_from_a_page_that_was_not_read_stay(world):
    vendor_says(world, NEAR)
    _, first, _ = evening(world, FIRST, start(world))
    vendor = Forgetful(world.later / "vendor", world.later / "shares.parquet")
    vendor.lacks = {"dividends": [[(CHAIN, "2025-06-05")], []]}                                                        # the second reading has it again
    place = capture(world.out / "c", SECOND, EVENINGS[SECOND])
    for name, lacks in (("again", [[(CHAIN, "2025-06-05")], []]), ("unread", [[(CHAIN, None)]]), ("another unread", [[(CHAIN, "2025-06-05"), (QUIET, None)]] * 2)):
        vendor.lacks = {"dividends": lacks}
        program.cmd_day(args_of(world, "day", day=str(SECOND.date()), on=first, out=world.out / name, capture=place, shares=world.later / "whole.parquet"), vendor)
        assert held(world.out / name, "dividends").query("symbol == @CHAIN")["cash_dividend_per_share"].tolist() == [0.5]


def test_terms_that_do_not_give_the_step_are_named(world):
    """The step is right and the cash is not: the panel credits the step, the table keeps what the vendor says, and the manifest names the day."""
    vendor_says(world, paid=0.1)
    _, out, said = evening(world, FIRST, start(world))
    assert said["tables"]["panel"]["the vendor's terms do not give its step"] == [f"{CHAIN} 2025-06-05"] and said["size disputed"] == said["steps without terms"] == []
    assert rows(out, "panel").loc[CHAIN, ["ca_cash_per_share", "ca_basis"]].tolist() == [pytest.approx(0.5), "factor_value_equivalent"] and held(out, "dividends").query("symbol == @CHAIN")["cash_dividend_per_share"].tolist() == [0.1]
    for n, paid in enumerate((0.5, 0.0, None)):                                                                                     # the right ones, and none
        vendor_says(world, paid=paid)
        assert evening(world, FIRST, world.out / "base", name=f"other {n}")[2]["tables"]["panel"]["the vendor's terms do not give its step"] == []


def test_a_step_of_another_size_is_only_named_after_five_sessions(world):
    """Nobody is asked for it any more; the list, its file and more.json go on to name it, until a page that is read for another reason has the right one."""
    vendor_says(world, NEAR)
    _, first, _ = evening(world, FIRST, start(world))
    quiet = {s: (c if c else p, c, False) for s, (p, c, _) in EVENINGS[FIRST].items()}
    evenings = [first, *sessions_after(world, quiet, 6, first)]
    said = [json.loads((out / "manifest.json").read_text()) for out in evenings]
    assert [one["tables"]["panel"]["ex-days"]["asked because"][SIZE] for one in said] == [0, 1, 1, 1, 1, 1, 0]
    assert [SIZE in one["asked again on the next evening"] for one in said] == [True] * 5 + [False] * 2
    assert all(asked_for(out)[SIZE] == [CHAIN] for out in evenings) and all([x["symbol"] for x in one["size disputed"]] == [CHAIN] for one in said)
    assert json.loads((evenings[-1] / "more.json").read_text())["adjust_factors"]["size disputed"] == said[0]["size disputed"]
    vendor_says(world)
    last = SESSIONS[SESSIONS > FIRST][6]
    moved = quiet | {CHAIN: (quiet[CHAIN][0] - 0.5, quiet[CHAIN][0] - 0.5, False)}
    _, out, now = evening(world, last, evenings[-1], states=moved)
    assert now["size disputed"] == [] and factors_of(out, CHAIN)[FIRST] == pytest.approx(10 / 9.5)


def test_what_is_open_stays_open_while_the_page_is_not_read_and_ends_with_the_stock(world):
    vendor_says(world, NEAR, paid=None)
    _, first, _ = evening(world, FIRST, start(world))
    vendor = Forgetful(world.later / "vendor", world.later / "shares.parquet")
    vendor.lacks = {"adjust_factors": [[(CHAIN, None)]], "dividends": [[(CHAIN, None)]]}
    place = capture(world.out / "c", SECOND, EVENINGS[SECOND])
    assert program.cmd_day(args_of(world, "day", day=str(SECOND.date()), on=first, out=world.out / "x", capture=place, shares=world.later / "whole.parquet"), vendor) == 4
    assert {SIZE, NO_TERMS} <= set(asked_for(world.out / "x")) and CHAIN in asked_for(world.out / "x")[SIZE]
    _, second, _ = evening(world, SECOND, first, name="without it", states={s: v for s, v in EVENINGS[SECOND].items() if s != CHAIN})                     # the capture lacks it, and so does the second source
    assert asked_for(second)[SIZE] == [CHAIN]
    put(world.later / "delistings.parquet", pd.DataFrame({"symbol": [CHAIN], "effective_start": [THIRD], "retrieved_at": ["2025-07-01T00:00:00+00:00"]}))
    _, third, _ = evening(world, THIRD, second, states={s: v for s, v in EVENINGS[THIRD].items() if s != CHAIN})
    assert CHAIN not in sum(asked_for(third).values(), [])


def test_an_ex_day_during_a_halt_is_met_once(world):
    """The exchange goes on giving the lowered price while the stock does not trade: that is no second distribution, neither on the next evening nor on the day it trades again."""
    states = EVENINGS[FIRST]
    _, first, _ = evening(world, FIRST, start(world), withhold=["2025-06-05"])
    still = EVENINGS[SECOND] | {HALT: (9.0, None, False)}
    _, second, _ = evening(world, SECOND, first, states=still, withhold=["2025-06-05"])
    _, third, _ = evening(world, THIRD, second, states=EVENINGS[THIRD] | {HALT: (9.0, 9.1, False)}, withhold=["2025-06-05"])
    for out in (first, second, third):
        assert pd.read_parquet(out / "ex_days.parquet").query("symbol == @HALT")["ex_date"].tolist() == [FIRST]
    assert panel_of(third, HALT)["adjust_factor"].tolist() == pytest.approx([10 / 9.0] * 3) and panel_of(third, HALT)["ca_cash_per_share"].tolist() == [1.0, 0.0, 0.0] and states[HALT][1] is None


ASKED = "asked, because the capture has another number"


def held(out: Path, name: str) -> pd.DataFrame:
    """Every row that an evening hands on of one table."""
    files = json.loads((out / "more.json").read_text())[name]["files"]
    return pd.concat([pd.read_parquet(f["path"]) for f in files], ignore_index=True) if files else pd.DataFrame(columns=["symbol"])


def test_the_filings_answer_for_no_later_day_than_they_were_read_for(world):
    """The announcements were read up to the third, the shareholder counts up to the fourth: an evening after them does not move their times."""
    (world.later / "reports/manifest.json").write_text('{"covered_to": "2025-06-03"}')
    (world.data / TABLES["reports"].file).with_name("announcements.manifest.json").write_text('{"end_date": "2025-06-04"}')
    base = start(world)
    _, first, said = evening(world, FIRST, base)
    _, second, said = evening(world, SECOND, first)
    at, before = (json.loads((out / "more.json").read_text()) for out in (second, base))
    assert {n: at[n]["fetched up to"] for n in ("reports", "readings", "holder_counts", "rests")} == {n: before[n]["fetched up to"] for n in ("reports", "readings", "holder_counts", "rests")} == dict.fromkeys(("reports", "readings", "holder_counts", "rests"), "2025-06-05T00:00:00+08:00")
    assert {"reports", "readings", "holder_counts"} <= set(said["behind"])
    (world.later / "reports/manifest.json").write_text('{"covered_to": "2025-06-05"}')
    _, again, _ = evening(world, SECOND, first, name="again")
    assert json.loads((again / "more.json").read_text())["reports"]["fetched up to"] == "2025-06-06T00:00:00+08:00"


@pytest.mark.parametrize("why", ["the question fails", "the source has it a day late", "its notice comes a day late"])
def test_a_number_of_shares_is_asked_for_until_the_source_has_it(world, monkeypatch, why):
    """A change that the source does not give on its day comes on the evening on which it does, and until then the stock is named for the program that scores."""
    whole, base = pd.read_parquet(world.later / "shares.parquet"), start(world)
    new = whole["symbol"].eq(OPEN) & whole["effective_date"].eq(FIRST)
    if why == "its notice comes a day late":
        put(world.later / "shares.parquet", whole.assign(**{c: whole[c].mask(new, SECOND) for c in ("notice_date", "available_at")}))
    elif why == "the source has it a day late":
        put(world.later / "shares.parquet", whole[~new])
    with monkeypatch.context() as patch:
        if why == "the question fails":
            patch.setattr(program.Stored, "shares", lambda self, symbols: (_ for _ in ()).throw(program.DatacenterError("page 1: TRANSIENT timeout")))
        _, first, said = evening(world, FIRST, base)
    assert said["number of shares still unknown"] == [OPEN] and json.loads((first / "more.json").read_text())["shares"]["still different"] == [{"symbol": OPEN, "total": [1e8, 2e8], "listed": [1e8, 2e8]}] and not len(held(first, "shares"))
    if why == "the source has it a day late":
        put(world.later / "shares.parquet", whole)
    _, second, said = evening(world, SECOND, first)
    assert said["tables"]["shares"][ASKED] == 2 and said["number of shares still unknown"] == [] and sorted(held(second, "shares")["symbol"]) == [NEW, OPEN] and not said["not read completely"]


def test_a_difference_in_shares_is_asked_about_every_evening(world):
    states = {s: v for s, v in EVENINGS[FIRST].items()}
    put(world.later / "shares.parquet", share_rows(*((s, "2020-01-01", 1e8) for s in STOCKS)))                 # the vendor does not know of the new shares
    _, first, said = evening(world, FIRST, start(world), states=states)
    assert said["tables"]["shares"][ASKED] == 1 and list(said["tables"]["shares"]["still different"]) == [OPEN]
    _, _, said = evening(world, SECOND, first)
    assert said["tables"]["shares"][ASKED] == 2 and list(said["tables"]["shares"]["still different"]) == said["number of shares still unknown"] == [NEW, OPEN]


def test_a_number_of_shares_that_was_wrong_is_asked_for_while_the_capture_says_nothing(world):
    whole = pd.read_parquet(world.later / "shares.parquet")
    put(world.later / "shares.parquet", whole[whole["symbol"].ne(OPEN) | whole["effective_date"].ne(FIRST)])
    _, first, _ = evening(world, FIRST, start(world))
    assert asked_for(first) == {program.later.OTHER_SHARES: [OPEN]}
    place = capture(world.out / "c", SECOND, EVENINGS[SECOND])
    evidence = pd.read_parquet(place / "security_evidence.parquet")
    put(place / "security_evidence.parquet", evidence.assign(**{c: evidence[c].mask(evidence["symbol"].eq(OPEN)) for c in ("total_shares", "float_shares")}))
    for name, has_it in (("still nothing", False), ("has it", True)):
        put(world.later / "shares.parquet", whole if has_it else whole[whole["symbol"].ne(OPEN) | whole["effective_date"].ne(FIRST)])
        program.cmd_day(args_of(world, "day", day=str(SECOND.date()), on=first, out=world.out / name, capture=place, shares=world.later / "whole.parquet"), program.Stored(world.later / "vendor", world.later / "shares.parquet"))
        said = json.loads((world.out / name / "manifest.json").read_text())
        assert said["tables"]["shares"]["asked, because it had one before"] == [OPEN] and said["number of shares still unknown"] == ([] if has_it else [OPEN]) and (OPEN in set(held(world.out / name, "shares")["symbol"])) == has_it


def test_an_evening_in_january_on_which_a_thousand_stocks_have_another_number_of_shares(world, monkeypatch, capsys):
    """The locked shares of executives are set anew. Fifty stocks a question, all of them handed on with both numbers, and what is printed stays short."""
    names = [f"{600100 + n}.SH" for n in range(1100)]
    world.out.mkdir(exist_ok=True)
    put(world.data / TABLES["shares"].file, share_rows(*((s, "2020-01-01", 1e8) for s in names)))
    whole = put(world.later / "whole.parquet", share_rows(*((s, "2020-01-01", 1e8) for s in names)).assign(retrieved_at="2025-06-03T01:00:00+00:00"))
    folder, src = folder_of(world)
    base = json.loads((start(world) / "more.json").read_text())
    folder.raw = program.replace(folder.raw, more=program.read_more(base))
    evidence = pd.DataFrame({"symbol": names, "total_shares": 1e8, "float_shares": [9e7 + n for n in range(1100)]})
    evidence.loc[0, "total_shares"] = np.nan                                                                                       # a stock of which the capture says half
    asked = []
    monkeypatch.setattr(program, "fetch_rows", lambda client, report, fields, where, sort, empty_ok: asked.append(where) or [])
    monkeypatch.setattr(program.share_capital, "normalise", lambda found, read: pd.DataFrame(columns=program.share_capital.COLUMNS))
    program.evening_shares(folder, program.replace(src, shares=whole), [], evidence, FIRST, program.Network(), [], program.NO_ROWS_GONE, set(), names)
    still = sorted(folder.said["shares"]["still different"])
    said = program.add_again(folder, program.later.asked_again(program.later.no_ex_days(), program.later.nothing_open(), still, [], FIRST), FIRST)
    handed = folder.more["shares"]["still different"]
    assert len(asked) == 22 and still == names and [x["symbol"] for x in handed] == names[1:] and handed[1] == {"symbol": names[2], "total": [1e8, 1e8], "listed": [1e8, 9e7 + 2]}
    assert said["asked again on the next evening"][program.later.OTHER_SHARES] == names and len(json.dumps(program.shortly(said | {"number of shares still unknown": still}), indent=1)) < 2000
    assert program.shortly(names[:40]) == names[:40] and program.shortly(names) == {"how many": 1100, "the first of them": names[:20]}


class Forgetful(program.Stored):
    """Stored pages without some rows. ``lacks``: for each reading of a page kind the (stock, day) that it does not have; the last one goes on."""
    lacks: dict = {}

    def pages(self, kind, symbols):
        frame, none = super().pages(kind, symbols)
        turns = self.lacks.get(kind, [[]])
        gone = turns.pop(0) if len(turns) > 1 else turns[0]
        when = "effective_date" if kind == "adjust_factors" else "ex_date"
        for s, day in gone:
            frame, none = (frame, none | {s: "not read: HTTP 502"}) if day is None else (frame[~(frame["symbol"].eq(s) & frame[when].eq(D(day)))], none)
            frame = frame[frame["symbol"].ne(s)] if day is None else frame
        return frame, none


NONE_GONE = program.NO_ROWS_GONE, {name: set() for name in program.OWN_TABLES}


@pytest.mark.parametrize("first, second, complete, gone", [
    ([], [], True, []), ([(CHAIN, "2025-06-05")], [], True, []), ([(CHAIN, "2025-06-05")], [(CHAIN, "2025-06-05")], True, ["600002.SH 2025-06-05"]),
    ([(CHAIN, "2025-06-05")], [(CHAIN, None)], False, ["600002.SH 2025-06-05"]), ([(CHAIN, None)], [], False, []), ([(CHAIN, "2025-06-05"), (HALT, "2025-06-05")], [(CHAIN, "2025-06-05")], False, ["600002.SH 2025-06-05"])])
def test_a_table_is_complete_only_when_what_was_stored_is_still_there(world, first, second, complete, gone):
    """A row of the last weeks that the vendor no longer has is asked for again: missing twice it counts as gone and is named; a page that failed, or two readings that differ, and the table stays where it was."""
    day = SECOND
    vendor = Forgetful(world.later / "vendor", world.later / "shares.parquet")
    vendor.lacks = {"dividends": [first, second]}
    reading, none = program.whole_pages(vendor, "dividends", [CHAIN, HALT, QUIET], VENDOR_DIVIDENDS[VENDOR_DIVIDENDS["ex_date"] <= FIRST], "ex_date", day, *NONE_GONE)
    assert (not reading.why, list(reading.gone)) == (complete, gone)
    assert len(reading.frame) == 3 - len(gone) or not complete
    assert vendor.asked["stored corporate_actions"] == 3 + len({s for s, d in first if d})
    far = D("2025-08-20")
    assert program.whole_pages(vendor, "dividends", [CHAIN], VENDOR_DIVIDENDS, "ex_date", far, *NONE_GONE)[0].gone == ()                                       # older than 70 days


def test_an_evening_with_an_unread_page_does_not_count(world):
    vendor = Forgetful(world.later / "vendor", world.later / "shares.parquet")
    vendor.lacks = {"adjust_factors": [[(CHAIN, None)]]}
    base, place = start(world), capture(world.out / "c", FIRST, EVENINGS[FIRST])
    assert program.cmd_day(args_of(world, "day", day=str(FIRST.date()), on=base, out=world.out / "x", capture=place), vendor) == 4
    said, more = (json.loads((world.out / "x" / f"{name}.json").read_text()) for name in ("manifest", "more"))
    assert "1 pages were not read, ['600002.SH']" in said["not read completely"]["adjust_factors"] and more["adjust_factors"]["fetched up to"] == "2025-06-05T00:00:00+08:00"
    assert "adjust_factors: fetched only up to 2025-06-05 00:00:00" in said["the evening's program refuses"] and more["dividends"]["fetched up to"] == "2025-06-06T00:00:00+08:00"
    with pytest.raises(Refused, match="does not reach its own day"):
        evening(world, SECOND, world.out / "x")


def test_nothing_stands_in_while_the_dividend_table_was_not_read(world):
    """Rule (7) asks for the whole dividend table of the evening: with one page unread no ex-day has a stand-in, also not one whose own terms were announced before."""
    vendor = Forgetful(world.later / "vendor", world.later / "shares.parquet", withheld=pd.DatetimeIndex(["2025-06-05"]))
    vendor.lacks = {"dividends": [[(HALT, None)]]}
    place = capture(world.out / "c", FIRST, EVENINGS[FIRST])
    assert program.cmd_day(args_of(world, "day", day=str(FIRST.date()), on=start(world), out=world.out / "x", capture=place), vendor) == 4
    assert ex_days(world.out / "x")["treated"].to_dict() == {HALT: "unresolved", CHAIN: "unresolved"} and "is not complete" in ex_days(world.out / "x").loc[CHAIN, "reason"]


def test_the_register_of_delistings_is_read_on_the_day_of_the_evening(world):
    """Who left on the day before has to be known. Without that the evening is refused before anybody is asked, and the command that helps is named."""
    base, register = start(world), pd.read_parquet(world.later / "delistings.parquet")
    put(world.later / "delistings.parquet", register.assign(retrieved_at="2025-06-04T15:59:59+00:00"))                       # a second before midnight in China
    with pytest.raises(Refused, match="last read at 2025-06-04T23:59:59.*not on 2025-06-05; read it first: scripts/u0_pit_intervals.py delistings --allow-network$"):
        evening(world, FIRST, base)
    put(world.later / "delistings.parquet", register.assign(retrieved_at="2025-06-04T21:08:00+00:00"))                       # the morning of the fifth
    _, first, said = evening(world, FIRST, base)
    assert said["the evening's program refuses"] is None and json.loads((first / "more.json").read_text())["master"]["fetched up to"] == "2025-06-05T17:13:00+08:00"
    assert said["tables"]["master"]["delistings_read"] == "2025-06-05T05:08:00+08:00"


def test_an_evening_made_days_later_is_marked(world):
    base, place = start(world), capture(world.out / "c", FIRST, EVENINGS[FIRST])
    vendor = program.Stored(world.later / "vendor", world.later / "shares.parquet")
    for name, asked_at, marked in (("in time", "2025-06-06 09:14:59", None), ("late", "2025-06-06 09:15:00", "asked at 2025-06-06T09:15:00+08:00: the folder only carries the evenings after it")):
        vendor.now = lambda day: D(asked_at)
        assert program.cmd_day(args_of(world, "day", day=str(FIRST.date()), on=base, out=world.out / name, capture=place), vendor) == 4
        assert json.loads((world.out / name / "manifest.json").read_text())["too late for a list of its own"] == marked


@pytest.mark.parametrize("what, said", [("the evening's program refuses", "x"), ("behind", {"margin": "x"}), ("not read completely", {"shares": "x"}), ("too late for a list of its own", "asked at x")])
def test_an_evening_that_lacks_something_ends_with_four(what, said):
    whole = {"the evening's program refuses": None, "behind": {}, "not read completely": {}, "too late for a list of its own": None}
    assert program.exit_code(whole) == 0 and program.exit_code(whole | {what: said}) == 4


def test_what_the_capture_doubts_is_named(world):
    place = capture(world.out / "c", FIRST, EVENINGS[FIRST])
    for file, name in (("daily_bars.parquet", OPEN), ("security_evidence.parquet", HALT)):
        frame = pd.read_parquet(place / file)
        put(place / file, frame.assign(quality_status=np.where(frame["symbol"].eq(name), "SUSPECT", "OK")))
    program.cmd_day(args_of(world, "day", day=str(FIRST.date()), on=start(world), out=world.out / "x", capture=place), program.Stored(world.later / "vendor", world.later / "shares.parquet"))
    assert json.loads((world.out / "x/manifest.json").read_text())["tables"]["bars"]["suspect"] == {"in the bars": [OPEN], "close outside low and high": [], "close outside the limits of the day": [], "in the evidence": [HALT]}


def test_a_close_that_no_trade_of_the_day_can_have_made_is_named_and_so_is_a_stock_without_a_number_of_shares(world, capsys):
    """A close of 102 after 10 that the capture did not mark. Half a fen is rounding; a stock without published limits or a halted one is no case."""
    place = capture(world.out / "c", FIRST, EVENINGS[FIRST])
    bars, evidence = (pd.read_parquet(place / f"{name}.parquet").set_index("symbol") for name in ("daily_bars", "security_evidence"))
    bars.loc[OPEN, "close"] = 102.0
    bars.loc[QUIET, ["high", "close"]] = [10.0, 10.004]
    evidence = evidence.assign(limit_up=[11.0, np.nan, 10.0, 9.9, 11.0], limit_down=[9.0, 9.7, 9.0, 8.1, 9.0]).assign(total_shares=[2e8, 1e8, np.nan, 1e8, 1e8], float_shares=[2e8, np.nan, np.nan, 1e8, 1e8])                                                # the second closed at 9.60
    put(place / "daily_bars.parquet", bars.reset_index()), put(place / "security_evidence.parquet", evidence.reset_index())
    program.cmd_day(args_of(world, "day", day=str(FIRST.date()), on=start(world), out=world.out / "x", capture=place), program.Stored(world.later / "vendor", world.later / "shares.parquet"))
    said = json.loads((world.out / "x/manifest.json").read_text())
    assert evidence.index.tolist() == [OPEN, CHAIN, QUIET, HALT, LEAVES] and said["suspect"] == {"in the bars": [], "close outside low and high": [OPEN], "close outside the limits of the day": [OPEN, CHAIN], "in the evidence": []} == said["tables"]["bars"]["suspect"]
    assert said["no number of shares in the capture"] == [QUIET, CHAIN] and rows(world.out / "x", "bars").loc[OPEN, "close"] == 102.0
    printed = json.loads((text := capsys.readouterr().out)[text.index("{"):])
    assert printed["suspect"] == said["suspect"] and printed["no number of shares in the capture"] == [QUIET, CHAIN]


def test_a_close_may_lie_half_a_fen_outside_and_no_more():
    near = {"half a fen above": 10.105, "more above": 10.106, "half a fen below": 9.895, "more below": 9.894}
    bars = pd.DataFrame({"symbol": list(near), "close": list(near.values()), "low": 9.9, "high": 10.1, "quality_status": "OK"})
    evidence = pd.DataFrame({"symbol": list(near), "limit_up": 10.1, "limit_down": 9.9, "quality_status": "OK"})
    assert program.suspect(bars, evidence) == {"in the bars": [], "in the evidence": []} | dict.fromkeys(("close outside low and high", "close outside the limits of the day"), ["more above", "more below"])


def test_a_number_of_shares_stays_open_when_the_source_has_only_rows_that_are_stored(world):
    """The source has a row of the stock, with a third number. On the next evening the capture says nothing, and the source the same: nothing is settled."""
    whole = pd.read_parquet(world.later / "shares.parquet")
    put(world.later / "shares.parquet", whole.assign(total_shares=whole["total_shares"].mask(whole["symbol"].eq(OPEN) & whole["effective_date"].eq(FIRST), 1.5e8)))
    _, first, said = evening(world, FIRST, start(world))
    assert said["number of shares still unknown"] == [OPEN] and held(first, "shares").query("symbol == @OPEN")["total_shares"].tolist() == [1.5e8]
    place = capture(world.out / "c", SECOND, EVENINGS[SECOND])
    evidence = pd.read_parquet(place / "security_evidence.parquet")
    put(place / "security_evidence.parquet", evidence.assign(**{c: evidence[c].mask(evidence["symbol"].eq(OPEN)) for c in ("total_shares", "float_shares")}))
    program.cmd_day(args_of(world, "day", day=str(SECOND.date()), on=first, out=world.out / "x", capture=place, shares=world.later / "whole.parquet"), program.Stored(world.later / "vendor", world.later / "shares.parquet"))
    assert json.loads((world.out / "x/manifest.json").read_text())["number of shares still unknown"] == [OPEN] and OPEN in asked_for(world.out / "x")[program.later.OTHER_SHARES]


# -- rows that a source no longer shows ------------------------------------------------------------------------

def corrections(tmp_path, monkeypatch, *entries, **other) -> None:
    monkeypatch.setattr(program, "CORRECTIONS", put_json(tmp_path / "corrections.json", {"note": "x", "rows gone": list(entries)} | other))


def entry(**other) -> dict:
    return {"table": "dividends", "key": {"symbol": CHAIN, "ex_date": "2025-06-05"}, "reason": "the company called it off", "reviews": ["a 1", "b 2"], "recorded": "2025-06-08", "from": "2025-06-09"} | other


def test_the_file_of_the_corrections_is_the_one_of_the_form():
    """The same bytes in every branch, until the first row is recorded."""
    assert program.recorded_gone(THIRD) == dict.fromkeys(program.OWN_TABLES, set())
    assert hash_file(program.CORRECTIONS) == "2bbe8c906a543a7f3ead138a4f6da1207508600fc2c5629853ebb106034d2326" or json.loads(program.CORRECTIONS.read_text(encoding="utf-8"))["rows gone"]


@pytest.mark.parametrize("given, day, counted_no_more", [
    (entry(), THIRD, {"dividends": {f"{CHAIN} 2025-06-05"}}), (entry(), SECOND, {}), (entry(table="adjust_factors", key={"symbol": CHAIN, "effective_date": "2025-06-05"}), THIRD, {"adjust_factors": {f"{CHAIN} 2025-06-05"}}),
    (entry(table="industry", key={"symbol": CHAIN, "start_date": "2025-06-05"}), THIRD, {"industry": {"600002 2025-06-05"}}), (entry(table="block_trades", key={"symbol": CHAIN, "trade_date": "2025-06-05", "rank_of_day": "1"}), THIRD, {})])
def test_a_recorded_row_counts_no_more_from_its_evening_on(tmp_path, monkeypatch, given, day, counted_no_more):
    corrections(tmp_path, monkeypatch, given)
    assert {name: rows for name, rows in program.recorded_gone(day).items() if rows} == counted_no_more


#: what both programs that read the file refuse, whatever the table; the first is what both take
SHARED = [{}, {"table": "panel"}, {"recorded": "2025-06-09"}, {"recorded": "2025-06-10"}, {"recorded": None}, {"recorded": "8 June"}, {"recorded": "2025-06-31"}, {"reviews": ["a 1", "a 1"]}, {"reviews": ["a 1", " A  1"]}, {"reviews": ["a 1", "b 2", " "]}, {"reviews": ["a 1", 2]}]


@pytest.mark.parametrize("table, key", [("dividends", {"symbol": CHAIN, "ex_date": "2025-06-05"}), ("shares", {"symbol": CHAIN, "effective_date": "2025-06-05"}), ("block_trades", {"symbol": CHAIN, "trade_date": "2025-06-05", "rank_of_day": "1"})])
@pytest.mark.parametrize("other", SHARED)
def test_both_readers_of_the_corrections_take_and_refuse_the_same(tmp_path, monkeypatch, table, key, other):
    """The other one is ``flow_tables.recorded_gone``, in every branch that has it."""
    one = entry(**{"table": table, "key": key} | other)
    corrections(tmp_path, monkeypatch, one)
    for read in (lambda: program.recorded_gone(THIRD), *([lambda: flow_tables.recorded_gone({"note": "x", "rows gone": [one]}, THIRD)] if hasattr(flow_tables, "recorded_gone") else [])):
        with pytest.raises((Refused, ValueError), match="an entry of another form") if other else nullcontext():
            read()


@pytest.mark.parametrize("bad", [{"table": "dividend"}, {"key": {"symbol": CHAIN}}, {"key": {"symbol": CHAIN, "ex_date": "2025/06/05"}}, {"key": {"symbol": "600002", "ex_date": "2025-06-05"}}, {"key": {"symbol": CHAIN, "ex_date": 20250605}}, {"key": {"symbol": CHAIN, "trade_date": "2025-06-05"}},
                                 {"key": {}, "table": "margin"}, {"reason": " "}, {"reviews": ["a 1"]}, {"reviews": "a 1, b 2"}, {"from": "2025-06-09T22:00:00+08:00"}, {"commit": "x"}, *SHARED[1:]])
def test_an_entry_of_another_form_stops_the_program(world, tmp_path, monkeypatch, bad):
    base = start(world)
    corrections(tmp_path, monkeypatch, entry(), entry(**bad))
    with pytest.raises(Refused, match="an entry of another form"):
        evening(world, FIRST, base)
    without = [{k: v for k, v in entry().items() if k != name} for name in entry()]
    for entries, other in (*(([one], {}) for one in without), ([], {"rows gone": {}}), ([], {"more": 1})):
        corrections(tmp_path, monkeypatch, *entries, **other)
        with pytest.raises(Refused, match="form"):
            program.recorded_gone(FIRST)


def gone_rows(out: Path) -> dict:
    said = json.loads((out / "manifest.json").read_text())["rows gone"]
    frame = pd.read_parquet(out / "rows_gone.parquet")
    assert {(name, x["row"], x["since"]) for name, rows in said.items() for x in rows} == {(t, n, str(s.date())) for t, n, s in zip(frame["table"], frame["name"], frame["since"])}
    return {name: {x["row"]: x["since"] for x in rows} for name, rows in said.items()}


def test_the_chain_carries_which_rows_are_gone_and_since_when(world, tmp_path, monkeypatch):
    """The stock is asked every evening for it, also when nothing else is the matter with it; the row comes back, or both reviews write down that it does not."""
    quiet = {s: (c if c else p, c, False) for s, (p, c, _) in EVENINGS[FIRST].items()}
    _, first, _ = evening(world, FIRST, start(world))
    assert gone_rows(first) == {}
    (world.later / "vendor/whole.parquet").write_bytes((world.later / "vendor/corporate_actions.parquet").read_bytes())
    moved = quiet | {CHAIN: (quiet[CHAIN][0] - 0.5, quiet[CHAIN][0] - 0.5, False)}                                                      # CHAIN is read on the second evening for another reason, and its row of the fifth is gone
    vendor_says(world, paid=None)
    _, second, said = evening(world, SECOND, first, states=moved)
    assert gone_rows(second) == {"dividends": {f"{CHAIN} 2025-06-05": "2025-06-06"}} and said["tables"]["dividends"]["the source no longer has"] == [f"{CHAIN} 2025-06-05"] and not said["not read completely"]
    after = moved | {CHAIN: (moved[CHAIN][1], moved[CHAIN][1], False)}
    _, third, said = evening(world, THIRD, second, states=after)
    assert gone_rows(third) == {"dividends": {f"{CHAIN} 2025-06-05": "2025-06-06"}} and "the source no longer has" not in said["tables"]["dividends"] and said["tables"]["panel"]["ex-days"]["asked because"]["rows of it were gone"] == 1
    corrections(tmp_path, monkeypatch, entry())
    assert gone_rows(evening(world, THIRD, second, name="recorded", states=after)[1]) == {}
    corrections(tmp_path, monkeypatch, entry(**{"from": "2025-06-10"}))
    assert gone_rows(evening(world, THIRD, second, name="recorded for later", states=after)[1]) == gone_rows(third)
    (world.later / "vendor/corporate_actions.parquet").write_bytes((world.later / "vendor/whole.parquet").read_bytes())
    assert gone_rows(evening(world, THIRD, second, name="back", states=after)[1]) == {}
    _, without, _ = evening(world, THIRD, second, name="nobody asks", states={s: v for s, v in after.items() if s != CHAIN})
    assert gone_rows(without) == gone_rows(second)


@pytest.mark.parametrize("number, complete", [(8, True), (9, False)])
def test_more_than_ten_rows_together_make_a_table_incomplete_until_it_is_written_down(world, tmp_path, monkeypatch, number, complete):
    """Eight or nine that earlier evenings lost, and two tonight: on the evening after, when nobody lost anything, the table is as incomplete as before."""
    _, first, _ = evening(world, FIRST, start(world))
    strangers = pd.DataFrame({"name": [f"00010{n}.SZ 2025-06-0{2 + n % 3}" for n in range(number)], "day": D("2025-06-03"), "since": [D(f"2025-05-{20 + n // 3}") for n in range(number)], "table": "dividends"})
    strangers.to_parquet(first / "rows_gone.parquet", index=False)
    manifest = json.loads((first / "manifest.json").read_text())
    put_json(first / "manifest.json", manifest | {"files": manifest["files"] | {"rows_gone.parquet": hash_file(first / "rows_gone.parquet")}})
    put(world.later / "vendor/corporate_actions.parquet", VENDOR_DIVIDENDS[VENDOR_DIVIDENDS["ex_date"].ne(FIRST)])
    states = EVENINGS[SECOND] | {CHAIN: (9.0, 9.0, False), HALT: (8.0, 8.0, False)}
    _, second, said = evening(world, SECOND, first, states=states)
    told = f"{number + 2} rows of the last 70 days are gone together"
    assert said["not read completely"].get("dividends") == (None if complete else told) and len(gone_rows(second)["dividends"]) == number + 2
    assert (said["the evening's program refuses"] is None) == complete and said["the next evening can stand on it"]
    after = {s: (c, c, False) for s, (_, c, _) in states.items()}
    _, _, said = evening(world, THIRD, second, states=after)
    assert said["not read completely"].get("dividends") == (None if complete else told) and (said["the evening's program refuses"] is None) == complete
    corrections(tmp_path, monkeypatch, entry())
    _, _, said = evening(world, THIRD, second, name="recorded", states=after)
    assert "dividends" not in said["not read completely"] and said["the evening's program refuses"] is None


def test_an_evening_with_an_unread_page_is_none_to_stand_on(world):
    """Rows that are gone stop a list and not the chain: they are written down from the next evening on. A page that nobody has read leaves out what it would have said."""
    _, first, _ = evening(world, FIRST, start(world))
    for name, lacks, goes_on in (("gone", [[(CHAIN, "2025-06-05")], []], True), ("unread", [[(CHAIN, None)]], False)):                                      # two readings that differ: one evening without a list
        vendor = Forgetful(world.later / "vendor", world.later / "shares.parquet")
        vendor.lacks = {"dividends": [[(CHAIN, "2025-06-05"), (HALT, "2025-06-05")], [(CHAIN, "2025-06-05")]]} if name == "gone" else {"dividends": lacks}
        place = capture(world.out / f"c {name}", SECOND, EVENINGS[SECOND] | {CHAIN: (9.0, 9.0, False), HALT: (8.0, 8.0, False)})
        assert program.cmd_day(args_of(world, "day", day=str(SECOND.date()), on=first, out=world.out / name, capture=place, shares=world.later / "whole.parquet"), vendor) == 4
        said = json.loads((world.out / name / "manifest.json").read_text())
        assert "dividends: fetched only up to" in said["the evening's program refuses"] and said["the next evening can stand on it"] == goes_on


def test_the_rows_that_a_monthly_reading_lost_count_with_those_of_the_evenings(world):
    """Both read one register. The evening asks for the stock again, and ten are ten together."""
    place = world.data / "u0/hybrid_evening/monthly/2025-06-01"
    put(place / "shares/share_capital.parquet", share_rows(*((s, "2020-01-01", 1e8) for s in STOCKS)).assign(retrieved_at="2025-06-03T01:00:00+00:00"))
    put_json(place / "manifest.json", {"tables": {"shares": {"rows gone": [{"row": f"{QUIET} 2025-06-02", "day": "2025-06-02", "since": "2025-06-01"}]}}})
    shares = place / "shares/share_capital.parquet"
    base = start(world)
    _, first, said = evening(world, FIRST, base, shares=shares)
    assert gone_rows(first) == {"shares": {f"{QUIET} 2025-06-02": "2025-06-01"}} and not said["not read completely"]
    put(world.later / "shares.parquet", pd.concat([pd.read_parquet(world.later / "shares.parquet"), share_rows((QUIET, "2025-06-02", 1e8))]))
    assert gone_rows(evening(world, FIRST, base, name="back", shares=shares)[1]) == {}


# -- what the capture lacks --------------------------------------------------------------------------------------

def test_a_stock_that_the_second_source_was_not_asked_for_is_a_gap(world, monkeypatch):
    monkeypatch.setattr(program.Stored, "bars", lambda self, symbols, day: (pd.DataFrame(), dict.fromkeys(symbols, "not read: another program has the quota of the source")))
    code, _, said = evening(world, FIRST, start(world), states={s: v for s, v in EVENINGS[FIRST].items() if s != QUIET})
    assert code == 4 and said["not read completely"]["bars"] == f"1 stocks that the capture lacks, ['{QUIET}']: not read: another program has the quota of the source"


def test_every_stock_whose_page_was_not_read_is_named(world):
    names = [OPEN, HALT, CHAIN, QUIET]
    nobody = SimpleNamespace(pages=lambda kind, symbols: (pd.DataFrame(), dict.fromkeys(symbols, "not read: HTTP 502")))
    reading, _ = program.whole_pages(nobody, "adjust_factors", names, VENDOR_FACTORS, "effective_date", FIRST, *NONE_GONE)
    assert reading.why == f"4 pages were not read, {sorted(names)}"


@pytest.mark.parametrize("kind, when, gone", [("dividends", "ex_date", []), ("adjust_factors", "effective_date", ["600002.SH 2025-06-05"])])
def test_only_a_distribution_may_change_its_day_before_it(kind, when, gone):
    """A distribution that was read before its ex-day and has another one now, which lay ahead then too, is not a lost row of the page: it is not asked for twice. A step of the factors that moves is one."""
    def page(day: str) -> pd.DataFrame:
        return pd.DataFrame({"symbol": [CHAIN], when: [D(day)], "number": 0.5, **ORIGIN, "retrieved_at": "2025-06-03T01:00:00+00:00"})

    asked = []
    vendor = SimpleNamespace(pages=lambda _, symbols: asked.append(list(symbols)) or (page("2025-06-06"), {}))
    reading, _ = program.whole_pages(vendor, kind, [CHAIN], page("2025-06-05"), when, SECOND, *NONE_GONE)
    assert list(reading.gone) == gone and not reading.why and asked == [[CHAIN]] * (1 + len(gone))


def test_shares_that_cannot_be_asked_for_are_named_and_the_evening_goes_on(world, monkeypatch):
    def fails(self, symbols):
        raise program.DatacenterError("page 1: TRANSIENT timeout")

    monkeypatch.setattr(program.Stored, "shares", fails)
    code, first, said = evening(world, FIRST, start(world))
    assert code == 4 and said["not read completely"] == {"shares": f"{OPEN} not read: page 1: TRANSIENT timeout"} and said["the evening's program refuses"] is None
    assert list(said["tables"]["shares"]["still different"]) == [OPEN] and not (first / "shares.parquet").exists()


# -- listing days, and the dividends that belong to them --------------------------------------------------------

APART = "the first bar on another session than the listing day of the list"


def placeholder(world, *stocks: str, day=D("1970-01-01")) -> None:
    """The registered file was made before these were listed."""
    path = world.data / "u0/security_master.parquet"
    known = pd.read_parquet(path)
    put(path, pd.concat([known[~known["symbol"].isin(stocks)], *(known.iloc[:1].assign(symbol=s, code=s[:6], exchange="SZSE", name="before", listing_date=day) for s in stocks)], ignore_index=True))


@pytest.mark.parametrize("day_in_the_list, listed, apart", [("2025-06-06", SECOND, []), (None, SECOND, []), ("2025-06-05", FIRST, [{"symbol": NEW, "listed": "2025-06-05", "first bar": "2025-06-06"}])])
def test_a_stock_with_a_placeholder_in_the_register_gets_its_listing_day_and_its_dividend_is_known(world, day_in_the_list, listed, apart):
    placeholder(world, NEW)
    lists = pd.read_parquet(world.later / "lists.parquet")
    put(world.later / "lists.parquet", lists.assign(listing_date=lists["listing_date"].mask(lists["symbol"].eq(NEW), day_in_the_list)))
    put(world.later / "vendor/corporate_actions.parquet", pd.concat([VENDOR_DIVIDENDS, dividend_rows((NEW, "2025-06-09", 0.5))], ignore_index=True))
    put(world.later / "vendor/adjust_factors.parquet", pd.concat([VENDOR_FACTORS, factor_rows((NEW, "2025-06-09", 9.0 / 8.5))], ignore_index=True))
    _, first, _ = evening(world, FIRST, start(world))
    assert NEW not in set(rows(first, "master").index) if (first / "master.parquet").exists() else True                       # no bar yet
    _, second, said = evening(world, SECOND, first)
    row = rows(second, "master").loc[NEW]
    assert row["listing_date"] == row["available_at"] == listed and pd.isna(row["total_shares"]) and said["tables"]["master"][APART] == apart
    if apart:                                                                                      # on the evening after, this world of six stocks lacks too many rows on that day
        return
    _, third, said = evening(world, THIRD, second, states=EVENINGS[THIRD] | {NEW: (8.5, 8.6, False)})
    assert rows(third, "master").loc[NEW, "listing_date"] == listed and rows(third, "panel").loc[NEW, ["ca_cash_per_share", "ca_basis"]].tolist() == [0.5, "corporate_action"] and said["the evening's program refuses"] is None


def list_says(world, day) -> None:
    lists = pd.read_parquet(world.later / "lists.parquet")
    put(world.later / "lists.parquet", lists.assign(listing_date=lists["listing_date"].mask(lists["symbol"].eq(NEW), day)))


NOW = "a listing day from the first bar for which the list now has another"


@pytest.mark.parametrize("day, taken", [("2025-06-09", True), ("2025-06-05", True), ("2011-01-04", False)])
@pytest.mark.parametrize("registered", [True, False])
def test_a_listing_day_from_the_first_bar_gives_way_to_that_of_the_list(world, registered, day, taken):
    """The evening goes on whatever the list says, and its manifest names the change, once."""
    if registered:
        placeholder(world, NEW)
    list_says(world, None)
    _, first, _ = evening(world, FIRST, start(world))
    _, second, said = evening(world, SECOND, first)
    assert said["tables"]["master"]["listed on the day of their first bar"] == [NEW] and said["tables"]["master"][NOW] == [] and rows(second, "master").loc[NEW, "listing_date"] == SECOND
    states = EVENINGS[THIRD] | {NEW: (9.0, 9.1, False)}
    _, silent, said = evening(world, THIRD, second, name="still no day", states=states)
    assert said["tables"]["master"]["listed on the day of their first bar"] == said["tables"]["master"][NOW] == [] and rows(silent, "master").loc[NEW, "listing_date"] == SECOND
    list_says(world, day)
    _, third, said = evening(world, THIRD, second, states=states)
    row = rows(third, "master").loc[NEW]
    assert said["tables"]["master"][NOW] == [{"symbol": NEW, "first bar": str(SECOND.date()), "the list": day, "taken": taken}]
    assert row["listing_date"] == row["available_at"] == (D(day) if taken else SECOND) and said["tables"]["master"]["listed before the end and not in the registered file"] == []
    assert list(pd.read_parquet(third / "master.parquet")["symbol"]).count(NEW) == 1


def test_behind_an_older_folder_the_first_bar_counts_and_not_tonight(world):
    """A folder that an earlier version made has bars of the stock and no listing day."""
    placeholder(world, NEW)
    lists = pd.read_parquet(world.later / "lists.parquet")
    put(world.later / "lists.parquet", lists.assign(listing_date=lists["listing_date"].mask(lists["symbol"].eq(NEW))))
    path = put(world.out / "bars.parquet", panel_rows([FIRST, SECOND]).query("symbol == @OPEN").assign(symbol=NEW))
    raw = program.raw_tables(args_of(world, "base", to=str(THIRD.date()), pretended_end=str(END.date())))
    raw = replace(raw, more={"bars": program.tables.Later({path: hash_file(path)}, SECOND + pd.Timedelta("18:00:00"))})
    src = SimpleNamespace(lists=world.later / "lists.parquet", delistings=world.later / "delistings.parquet")
    for captured in ([NEW], [OPEN]):                                                                     # also when it is halted tonight and the capture does not name it
        _, made, unsure = program.evening_master(raw, src, pd.DataFrame({"symbol": captured, "security_name": "N"}), THIRD, SECOND)
        assert made.set_index("symbol")["listing_date"].to_dict() == {NEW: FIRST} and unsure["listed on the day of their first bar"] == [NEW]


@pytest.mark.parametrize("registered, in_the_list, refused", [(False, False, True), (False, True, False), (True, False, False), (True, True, False)])
def test_a_base_refuses_a_stock_with_a_bar_that_nobody_can_date(world, registered, in_the_list, refused):
    if registered:
        placeholder(world, NEW)
    if not in_the_list:
        lists = pd.read_parquet(world.later / "lists.parquet")
        put(world.later / "lists.parquet", lists[lists["symbol"].ne(NEW)])
    folder, src = folder_of(world)
    with pytest.raises(Refused, match=f"with a bar and without a listing day .*: {NEW}") if refused else nullcontext():
        program.base_master(add_bars(folder), src, SECOND)
        assert rows(folder.at, "master")["listing_date"].to_dict() == {NEW: SECOND} and folder.said["master"]["bars without a stock"] == []


def test_a_base_refuses_a_stock_of_the_study_whose_day_is_gone(world):
    placeholder(world, OPEN)
    folder, src = folder_of(world)
    with pytest.raises(Refused, match=f"without a listing day .*: {OPEN}"):
        program.base_master(add_bars(folder), src, SECOND)


def entering(world, panel: list[tuple], records: list[tuple]) -> program.Raw:
    """Later tables with these rows of (stock, session, dividend entered) and these records."""
    world.out.mkdir(exist_ok=True)
    frame = panel_rows([FIRST]).iloc[:1]
    made = pd.concat([frame.assign(symbol=s, trade_date=D(day), ca_cash_per_share=cash or 0.0, ca_basis="corporate_action" if cash is not None else "") for s, day, cash in panel], ignore_index=True)
    files = {"panel": put(world.out / "p.parquet", made)} | ({"dividends": put(world.out / "d.parquet", dividend_rows(*records))} if records else {})
    raw = program.raw_tables(args_of(world, "base", to=str(SECOND.date()), pretended_end=str(END.date())))
    return replace(raw, more={name: program.tables.Later({p: hash_file(p)}, THIRD + pd.Timedelta("22:00:00")) for name, p in files.items()})


F, G, H = "2025-06-05", "2025-06-06", "2025-06-09"                                                     # a Thursday, a Friday and a Monday


@pytest.mark.parametrize("panel, records, other", [
    ([(CHAIN, F, 0.5)], [(CHAIN, F, 0.5)], None), ([(CHAIN, F, 0.5)], [], f"{CHAIN} {F}: 0.5 in the panel, 0 in the table"), ([(CHAIN, F, 0.5)], [(CHAIN, F, 0.4)], f"{CHAIN} {F}: 0.5 in the panel, 0.4 in the table"),
    ([(CHAIN, F, 0.5)], [(QUIET, F, 0.5)], f"{CHAIN} {F}: 0.5 in the panel, 0 in the table"),
    ([(CHAIN, F, 0.5)], [(CHAIN, F, 0.3), (CHAIN, F, 0.2)], None), ([(CHAIN, F, 0.5)], [(CHAIN, F, 0.5 + 9e-10)], None), ([(CHAIN, F, 0.5)], [(CHAIN, F, 0.5 + 2e-9)], f"{CHAIN} {F}"),
    ([(CHAIN, F, None), (CHAIN, H, 0.5)], [(CHAIN, G, 0.5)], None), ([(CHAIN, F, None), (CHAIN, H, 0.5)], [(CHAIN, "2025-06-08", 0.3), (CHAIN, G, 0.2)], None),                       # records of days without a row
    ([(CHAIN, F, None), (CHAIN, H, 0.5)], [(CHAIN, H, 0.5), (CHAIN, F, 0.1)], None), ([(CHAIN, F, 0.5)], [(CHAIN, F, 0.5), (CHAIN, G, 0.1)], None),                                   # each to its own row, or to one that is still to come
    ([(CHAIN, F, 0.5)], [(CHAIN, F, 0.5), (CHAIN, "2025-06-04", 0.1)], None),                                                                                                    # the last row of the study has that one
    ([(CHAIN, F, None)], [(CHAIN, F, 0.5)], None),                                                                                                                                # not entered: the builder counts that by itself
    ([("920001.BJ", F, 0.5)], [], None)])
def test_the_dividends_of_the_panel_are_those_of_the_table(world, panel, records, other):
    with pytest.raises(Refused, match=f"another dividend .*: {other}") if other else nullcontext():
        program.same_dividends(entering(world, panel, records), THIRD)


@pytest.mark.parametrize("listed, belongs", [("2025-06-06", True), ("2025-06-09", False), (None, False)])
def test_a_record_from_before_the_listing_belongs_to_no_row(world, listed, belongs):
    raw = entering(world, [(NEW, H, 0.5)], [(NEW, G, 0.5)])
    if listed:
        place = put(world.out / "m.parquet", register_rows().iloc[:1].assign(symbol=NEW, listing_date=D(listed)))
        raw = replace(raw, more={**raw.more, "master": program.tables.Later({place: hash_file(place)}, THIRD)})
    with nullcontext() if belongs else pytest.raises(Refused, match=f"{NEW} {H}: 0.5 in the panel, 0 in the table"):
        program.same_dividends(raw, THIRD)


def test_a_written_off_row_is_none(world):
    raw = entering(world, [(CHAIN, F, 0.5)], [])
    path, = raw.more["panel"].files
    put(path, pd.read_parquet(path).assign(delisting_writeoff=True))
    program.same_dividends(raw, THIRD)


def test_an_evening_and_a_base_make_the_comparison_before_anything_is_handed_on(world, monkeypatch):
    base = start(world)
    made = program.tonight
    with monkeypatch.context() as patch:
        patch.setattr(program, "tonight", lambda *a: (one := made(*a)) | {"dividends": one["dividends"].assign(cash_dividend_per_share=lambda f: f["cash_dividend_per_share"].where(f["symbol"].ne(CHAIN), 0.4))})
        with pytest.raises(Refused, match=f"another dividend than the table has.*: {CHAIN} 2025-06-05: 0.5 in the panel, 0.4 in the table"):
            evening(world, FIRST, base)
    assert not (world.out / str(FIRST.date())).exists()
    monkeypatch.setattr(program, "base_prices", lambda folder, src, to: folder.add("panel", panel_rows([FIRST, SECOND]).assign(ca_cash_per_share=0.5, ca_basis="corporate_action"), to) or FIRST)
    for name in ("base_histories", "base_rests", "base_turnovers", "base_master"):
        monkeypatch.setattr(program, name, lambda folder, *a: None)
    with pytest.raises(Refused, match="another dividend than the table has"):
        program.cmd_base(args_of(world, "base", to=str(SECOND.date()), pretended_end=str(END.date()), out=world.out / "late", forward=world.out))
    assert not (world.out / "late").exists()


# -- what a stock lacks though the source has it ----------------------------------------------------------------

RECEIPTS = "689009.SH"


@pytest.fixture
def lists(world, monkeypatch):
    """Shenwan's raw list beside the table that the evenings take: rows of (code, inclusion, code of the industry, last edit)."""
    def put_list(*rows) -> Path:
        place = world.later / "_raw" / program.industry_sw.FILES["history"]
        place.parent.mkdir(exist_ok=True)
        place.write_text(json.dumps(rows))
        return place

    monkeypatch.setattr(program.industry_sw, "parse_history", lambda content: pd.DataFrame(json.loads(content), columns=["code", "inclusion", "industry_code", "updated"]).astype({"inclusion": "datetime64[ns]", "updated": "datetime64[ns]"}))
    return put_list


def without_industry(world, *stocks: str) -> None:
    """Neither table has an industry of these; of the others each has one."""
    for path in (world.later / "industry.parquet", world.data / "u0/pit/industry_sw/industry_sw.parquet"):
        frame = pd.concat([pd.read_parquet(path), industry_rows((LEAVES, "2020-01-01", None))], ignore_index=True)
        put(path, frame[~frame["symbol"].isin(stocks)])


def without_shares(world, *stocks: str) -> None:
    for path in (world.later / "shares.parquet", world.data / "u0/pit/share_capital/share_capital.parquet"):
        frame = pd.read_parquet(path)
        put(path, frame[~frame["symbol"].isin(stocks)])
    put(world.later / "whole.parquet", share_rows(*((s, "2020-01-01", 1e8) for s in (*STOCKS, LEAVES) if s not in stocks)).assign(retrieved_at="2025-06-03T01:00:00+00:00"))


@pytest.mark.parametrize("row, there", [
    (("600002", "2020-01-01", "110000", "2020-01-01"), True), (("600002", "2020-01-01", "999999", "2020-01-01"), True),                         # nobody can name the industry: the source has it all the same
    (("600002", "2025-06-01", "110000", "2025-06-05 00:00:00"), True), (("600002", "2025-06-01", "110000", "2025-06-05 16:00:00"), False),      # written at 16:00: the study uses it from the next day on
    (("600002", "2025-04-01", "110000", "2025-09-01"), True), (("600002", "2025-05-20", "110000", "2025-09-01"), False),                        # edited long after: 31 days after the inclusion
    (("600001", "2020-01-01", "110000", "2020-01-01"), False)])
def test_an_industry_that_shenwans_raw_list_has_and_our_table_does_not(world, lists, row, there):
    without_industry(world, CHAIN)
    place = lists(row)
    _, _, said = evening(world, FIRST, start(world))
    assert said[program.LACKING] == {"industry": [CHAIN] if there else [], "shares": []}
    rests = said[f"what '{program.LACKING}' rests on"]["industry"]
    assert rests.startswith("1 stocks have no industry on the evening") and str(place) in rests and "2025" in rests and said["sources"][str(place)] == hash_file(place)


def test_an_industry_counts_as_the_evening_reads_it(world, lists):
    """Who has one is never named, whatever the list says; an interval that has ended, one that begins tomorrow and one that is not public yet are none; no other exchange and no stock that the capture does not have."""
    lists(*((s[:6], "2020-01-01", "110000", "2020-01-01") for s in (*STOCKS, LEAVES, "301999.SZ")))
    path = world.later / "industry.parquet"
    without_industry(world, CHAIN, QUIET, HALT, OPEN)
    put(path, pd.concat([pd.read_parquet(path), industry_rows((CHAIN, "2025-06-05", "2025-06-05"), (QUIET, "2025-06-05", None), (HALT, "2025-06-05", None), (OPEN, "2025-06-06", None)).assign(available_at=[FIRST, SECOND, FIRST, FIRST + pd.Timedelta("16:00:00")])], ignore_index=True))
    _, first, said = evening(world, FIRST, start(world))
    assert said[program.LACKING]["industry"] == [QUIET, OPEN]
    _, _, said = evening(world, SECOND, first)
    assert said[program.LACKING]["industry"] == [CHAIN]                                                  # its interval held for the first evening and ended with it


def test_both_lists_are_sorted_and_without_beijing(world, lists, monkeypatch):
    names = [f"{600100 + 7 * n}.SH" for n in range(40)]
    given = {*names, "920001.BJ", "920002.BJ"}
    lists(*((s[:6], "2020-01-01", "110000", "2020-01-01") for s in given))
    raw = program.raw_tables(args_of(world, "base", to=str(SECOND.date()), pretended_end=str(END.date())))
    assert program.industries_lacking(raw, world.later / "industry.parquet", given, END)[0] == names
    (world.later / "_raw" / program.industry_sw.FILES["history"]).unlink()
    assert program.industries_lacking(raw, world.later / "industry.parquet", given, END)[0] == names

    folder, _ = folder_of(world)
    folder.raw = replace(raw, more=read_more(json.loads((start(world) / "more.json").read_text())))
    whole = put(world.later / "whole.parquet", share_rows((OPEN, "2020-01-01", 1e8)))
    evidence = pd.DataFrame({"symbol": sorted(given), "total_shares": np.nan, "float_shares": np.nan})
    read = share_rows(*((s, "2020-01-01", 1e8) for s in given))
    for why, frame in (("", read), ("4 rows of the last 70 days are gone since 2025-06-05", share_rows((OPEN, "2020-01-01", 1e8)))):            # an answer that does not count is none, though it came
        monkeypatch.setattr(program, "some_shares", lambda *a: program.later.Reading(frame, why, lost=program.NO_ROWS_GONE.drop(columns="table")))
        _, lacks, words = program.evening_shares(folder, SimpleNamespace(shares=whole), [], evidence, FIRST, program.Network(), [], program.NO_ROWS_GONE, set(), given)
        assert lacks == names and ("gave no answer" in words) == bool(why)


def test_the_share_register_is_asked_from_the_first_day_of_last_year_on(monkeypatch):
    asked, first = [], pd.Timestamp(pd.Timestamp.now().year - 1, 1, 1)
    monkeypatch.setattr(program, "fetch_rows", lambda client, report, fields, where, sort, empty_ok: asked.append(where) or [])
    monkeypatch.setattr(program.share_capital, "normalise", lambda found, read: pd.DataFrame(columns=program.share_capital.COLUMNS))
    vendor = program.Network()
    vendor.shares([OPEN])
    assert vendor.shares_since() == first and f"(END_DATE>='{first.date()}')" in asked[0]


def test_without_the_raw_list_every_stock_without_an_industry_counts(world):
    without_industry(world, CHAIN, QUIET)
    _, _, said = evening(world, FIRST, start(world))
    assert said[program.LACKING]["industry"] == [QUIET, CHAIN] and "there is no raw list of Shenwan" in said[f"what '{program.LACKING}' rests on"]["industry"]


def no_numbers(place: Path, *stocks: str) -> None:
    """The capture has no number of shares for these either."""
    evidence = pd.read_parquet(place / "security_evidence.parquet")
    evidence.loc[evidence["symbol"].isin(stocks), ["total_shares", "float_shares"]] = np.nan
    put(place / "security_evidence.parquet", evidence)


@pytest.mark.parametrize("capture_has_one", [True, False])
@pytest.mark.parametrize("answer, lacks", [("none", []), ("only the total", []), ("only the total, before the study's end", [CHAIN]), ("not public yet", []), ("not read", [CHAIN]), ("before the study's end", [CHAIN]), ("tonight", [])])
def test_a_number_of_shares_that_is_missing_altogether(world, monkeypatch, answer, lacks, capture_has_one):
    """It is asked for, whether the capture has one or not. Only what the source has, or what it could not be asked for, is lacking."""
    without_shares(world, CHAIN), without_industry(world)
    base, asked = start(world), []
    given = {"none": share_rows((OPEN, "2025-06-05", 2e8)), "not public yet": share_rows((CHAIN, "2025-06-05", 1e8)).assign(available_at=SECOND), "before the study's end": share_rows((CHAIN, "2020-01-01", 1e8)), "tonight": share_rows((CHAIN, "2025-06-05", 1e8))}
    given |= {"only the total": given["tonight"].assign(listed_a_shares=np.nan), "only the total, before the study's end": given["before the study's end"].assign(listed_a_shares=np.nan)}

    def shares(self, symbols):
        asked.append(list(symbols))
        if answer == "not read":
            raise program.DatacenterError("page 1: TRANSIENT timeout")
        return given[answer]

    monkeypatch.setattr(program.Stored, "shares", shares)
    made = capture
    monkeypatch.setattr(sys.modules[__name__], "capture", lambda folder, day, states: (made(folder, day, states), None if capture_has_one else no_numbers(folder, CHAIN))[0])
    _, _, said = evening(world, FIRST, base)
    assert all(CHAIN in one for one in asked) and asked and said[program.LACKING] == {"industry": [], "shares": lacks}
    assert said["tables"]["shares"]["asked, because the table lacks one of the two numbers"] == ([] if capture_has_one else [CHAIN])
    words = said[f"what '{program.LACKING}' rests on"]["shares"]
    assert ("gave no answer" in words) == (answer == "not read") and words.startswith("0 stocks" if answer == "tonight" else "1 stocks") and "2025-06-03T09:00:00" in words


@pytest.mark.parametrize("column", ["total_shares", "listed_a_shares"])
@pytest.mark.parametrize("source_has_it", [True, False])
def test_either_of_the_two_numbers_counts(world, monkeypatch, column, source_has_it):
    """One of the two is missing in the table: the other one helps neither the table nor the source."""
    without_shares(world, CHAIN)
    for path in (world.later / "whole.parquet", world.data / "u0/pit/share_capital/share_capital.parquet"):
        put(path, pd.concat([pd.read_parquet(path), share_rows((CHAIN, "2019-01-01", 1e8)).assign(**{column: np.nan})], ignore_index=True))
    answer = share_rows((CHAIN, "2020-01-01", 1e8))                                       # from before the study's end, so that the table does not take it
    monkeypatch.setattr(program.Stored, "shares", lambda self, symbols: answer if source_has_it else answer.assign(**{column: np.nan}))
    _, _, said = evening(world, FIRST, start(world))
    assert said[program.LACKING]["shares"] == ([CHAIN] if source_has_it else [])


@pytest.mark.parametrize("since, lacks", [("2024-01-01", [CHAIN]), ("2019-01-01", [])])
def test_an_entry_older_than_the_question_is_looked_up_in_the_last_whole_reading(world, monkeypatch, since, lacks):
    """Entries that were asked for and that the answer of tonight does not have are not there, whatever a reading some weeks ago had."""
    without_shares(world, CHAIN)
    put(world.later / "whole.parquet", pd.concat([pd.read_parquet(world.later / "whole.parquet"), share_rows((CHAIN, "2020-01-01", 1e8))], ignore_index=True).assign(retrieved_at="2025-06-03T01:00:00+00:00"))
    monkeypatch.setattr(program.Vendor, "shares_since", lambda self: D(since))
    _, _, said = evening(world, FIRST, start(world))
    assert said[program.LACKING]["shares"] == lacks


@pytest.mark.parametrize("fails", [True, False])
def test_the_receipts_are_never_in_the_list_for_shares(world, monkeypatch, fails):
    without_shares(world, CHAIN)
    def shares(self, symbols):
        if fails:
            raise program.DatacenterError("page 1: TRANSIENT timeout")
        return share_rows((RECEIPTS, "2020-01-01", 1e8), (CHAIN, "2020-01-01", 1e8))

    base = start(world)
    monkeypatch.setattr(program.Stored, "shares", shares)
    raw = replace(program.raw_tables(args_of(world, "day")), more=read_more(json.loads((base / "more.json").read_text())))
    folder = program.Folder(world.out / "work", raw)
    folder.at.mkdir()
    folder.more = json.loads((base / "more.json").read_text())
    evidence = pd.DataFrame({"symbol": [CHAIN, RECEIPTS, "920001.BJ"], "total_shares": np.nan, "float_shares": np.nan})
    src = SimpleNamespace(shares=world.later / "whole.parquet")
    _, lacks, words = program.evening_shares(folder, src, [], evidence, FIRST, program.Stored(world.later / "vendor", world.later / "shares.parquet"), [], program.NO_ROWS_GONE, [], set(evidence["symbol"]))
    assert lacks == [CHAIN] and words.endswith("Never in the list: 689009.SH")


def test_an_evening_stands_on_the_session_before_and_on_untouched_files(world):
    base = start(world)
    with pytest.raises(Refused, match="not the session before 2025-06-06"):
        evening(world, SECOND, base)
    with pytest.raises(Refused, match="not the session before 2025-06-07"):
        evening(world, D("2025-06-07"), base, states=EVENINGS[FIRST])
    _, first, _ = evening(world, FIRST, base)
    with pytest.raises(Refused, match="nothing is overwritten"):
        evening(world, FIRST, base)
    with pytest.raises(Refused, match="asks its vendors"):
        program.cmd_day(args_of(world, "day", day=str(SECOND.date()), on=first, out=world.out / "none", vendor=None))
    for name in ("ex_days_remembered.parquet", "published_during_a_halt.parquet", "asked_again.parquet", "rows_gone.parquet"):                                                             # what only the next evening reads
        whole = (first / name).read_bytes()
        pd.read_parquet(first / name).iloc[:0].assign(more=1).to_parquet(first / name, index=False)
        with pytest.raises(Refused, match=f"{name} is not the file that"):
            evening(world, SECOND, first)
        (first / name).write_bytes(whole)
    frame = pd.read_parquet(first / "panel.parquet")
    frame.assign(close=1.0).to_parquet(first / "panel.parquet", index=False)
    with pytest.raises(Refused, match="not the files that"):
        evening(world, SECOND, first)
    assert not (world.out / str(SECOND.date())).exists()


def test_a_folder_that_does_not_reach_its_day_carries_no_evening(world):
    _, first, said = evening(world, FIRST, start(world))
    (first / "manifest.json").write_text(json.dumps(said | {"the evening's program refuses": "shares: fetched only up to 2025-06-04", "the next evening can stand on it": False}))
    with pytest.raises(Refused, match="does not reach its own day"):
        evening(world, SECOND, first)


def test_a_capture_made_too_late_or_with_an_unknown_old_stock_is_refused(world):
    base = start(world)
    vendor = program.Stored(world.later / "vendor", world.later / "shares.parquet")
    place = capture(world.out / "late", FIRST, EVENINGS[FIRST])
    frame = pd.read_parquet(place / "daily_bars.parquet")
    frame.assign(available_at="2025-06-06 09:16:00").to_parquet(place / "daily_bars.parquet")
    with pytest.raises(ValueError, match="not made between 15:30 and 2025-06-06 09:15"):
        program.cmd_day(args_of(world, "day", day=str(FIRST.date()), on=base, out=world.out / "x", capture=place), vendor)
    put(world.later / "lists.parquet", pd.DataFrame({"symbol": ["600888.SH"], "name": "N", "listing_date": ["1999-01-04"], "source": "list", "source_timestamp": "x"}))
    with pytest.raises(Refused, match="no table knows, listed long ago.*600888"):
        evening(world, FIRST, base, name="old", states=EVENINGS[FIRST] | {"600888.SH": (5.0, 5.0, False)})
    assert not (world.out / "x").exists() and not (world.out / "old").exists()


def test_nothing_after_the_study_is_made_before_the_owner_has_decided(world, tmp_path, monkeypatch):
    undecided = put_json(tmp_path / "undecided.json", {"decision": None})
    monkeypatch.setattr(program, "DECISION", undecided)
    with pytest.raises(Refused, match="owner has not decided"):
        program.cmd_base(args_of(world, "base", to="2025-09-01", pretended_end=None, out=world.out / "real"))
    with pytest.raises(Refused, match="days of the study only"):
        program.cmd_base(args_of(world, "base", to="2025-09-01", pretended_end="2025-06-04", out=world.out / "real"))
    with pytest.raises(Refused, match="days of the study only"):
        program.cmd_base(args_of(world, "base", to="2025-09-02", pretended_end="2025-09-01", out=world.out / "real"))
    base = start(world)
    said = json.loads((base / "manifest.json").read_text()) | {"end of the registered files": "2025-08-29", "day": "2025-08-29"}
    put_json(base / "manifest.json", said)
    with pytest.raises(Refused, match="owner has not decided"):
        program.cmd_day(args_of(world, "day", day="2025-09-01", on=base, out=world.out / "real"))
    assert not (world.out / "real").exists()
    assert program.reason(SimpleNamespace(decision={}), D("2025-08-29")) == []
    assert program.reason(SimpleNamespace(decision={"decided_on": "2027-01-03", "up_to": "2027-12-31"}), D("2025-09-01"))[0] == "--allow-quarantined"


def put_json(path: Path, said: dict) -> Path:
    path.write_text(json.dumps(said))
    return path


def test_what_is_made_can_be_held_against_the_registered_rows(world):
    _, first, _ = evening(world, FIRST, start(world))
    report = world.out / "against.json"
    program.cmd_against(args_of(world, "against", on=first, report=report))
    said = json.loads(report.read_text())
    assert said["reports"] == {"ours": 1, "registered": 1, "equal": 1, "different": 0, "missing": 0, "additional": 0, "by column": {}, "names": {}}
    assert said["adjust_factors"]["additional"] == 2 and said["panel"]["ours"] == said["panel"]["registered"] == 5 and said["panel"]["by column"]["ca_cash_per_share"] == 2
    assert said["block_trades"] == {"not compared": "no --present: nobody made it"}


def test_captures_are_held_against_the_forward_panel_and_only_counts_are_kept(world, monkeypatch):
    place, u0 = forward_panel(world, join=FIRST), world.data / "u0"
    right = json.loads((place / program.forward.MANIFEST_FILE).read_text())
    right["inputs"]["instruments"] = {"path": "security_master.parquet"}
    put_json(place / program.forward.MANIFEST_FILE, right)
    earlier = world.out / "earlier"
    bars = pd.read_parquet(u0 / "panel/daily_bars_raw.parquet")
    put(u0 / "later/bars.parquet", bars[bars["trade_date"] <= END])
    put(earlier / program.forward.PANEL_FILE, panel_rows([END])), put(earlier / program.forward.MISSING_FILE, pd.DataFrame()), put(earlier / program.forward.DIFFERENCES_FILE, pd.DataFrame())
    put_json(earlier / program.forward.MANIFEST_FILE, right | {"window": ["2025-05-30", str(END.date())]})
    monkeypatch.setattr(program.forward, "gaps", lambda *a: {})
    monkeypatch.setattr(program.forward, "load_forward_panel", lambda folder, accepted: (pd.read_parquet(folder / program.forward.PANEL_FILE), None))
    monkeypatch.setattr(program.extend, "stocks_since", lambda last, day, listed: pd.concat([register_rows().query("security_type == 'A_share'"), register_rows().iloc[:1].assign(symbol=NEW, listing_date=SECOND)]))

    def published(day):
        folder = capture(world.out / f"published_{day.date()}", day, EVENINGS[day])
        return tuple(pd.read_parquet(folder / name) for name in ("daily_bars.parquet", "security_evidence.parquet"))

    monkeypatch.setitem(sys.modules, "u0_eod_snapshot", SimpleNamespace(load_published=published, _ledger=lambda: ([{"passed": True, "convention": {"STAR": "a"}}], 0)))
    monkeypatch.setattr(program, "align_to_tickflow", lambda frame, hours: frame)
    given = args_of(world, "evenings", before=earlier, forward=place, days=[str(FIRST.date()), str(SECOND.date())], report=world.out / "counts.json", allow_quarantined="prices only")
    windows = [program.replace(program.load_windows()[0][0], start=D(a), end=D(b)) for a, b in (("2025-06-06", "2025-06-30"), ("2025-06-07", "2025-06-30"))]                      # as if the second day were a closed one
    monkeypatch.setattr(program, "load_windows", lambda: (windows, None))
    assert program.cmd_evenings(given) == 0
    record, = (json.loads(line) for line in (world.out / "counts.access.jsonl").read_text().splitlines())                                       # beside the report, not in the register of the repository
    assert record["reason"] == "prices only" and record["requested_window"] == ["2025-06-05", "2025-06-06"]
    with pytest.raises(Refused, match="a new file"):
        program.cmd_evenings(given)
    given.report = world.out / "other.json"
    said = json.loads((world.out / "counts.json").read_text())
    assert not any("the previous close is not the exchange's" in said[d]["ex-days"] for d in ("2025-06-05", "2025-06-06")) and "published" not in {word for d in said if d[:2] == "20" for word in json.dumps(said[d]["ex-days"]).split()}          # no price of a closed day
    assert said["read for"] == "prices only" and said["2025-06-05"]["volume"]["differ"] == 4
    assert said["2025-06-05"]["ex-days"]["asked because"]["the previous close moved"] == 2 and said["2025-06-06"]["additional"] == 2
    assert said["2025-06-06"]["by column"]["st_status"] == 1 and said["2025-06-06"]["risk warning and exclusion, here > there"] == {"st_status: UNKNOWN > FALSE": 1, "buy_excluded_reason: st_unknown > ": 1}
    assert said["2025-06-05"]["treated"] == {} and sorted(said["2025-06-06"]["treated"]) == []
    for bad in ({"allow_quarantined": " "}, {"forward": None}):
        with pytest.raises(Refused, match="evenings needs"):
            program.cmd_evenings(SimpleNamespace(**vars(given) | bad))
    with pytest.raises(Refused, match="no rows of 2025-06-05"):
        program.cmd_evenings(SimpleNamespace(**vars(given) | {"days": [str(SECOND.date())]}))


# -- where a price comes from -------------------------------------------------------------------------------------

def test_a_stock_that_the_capture_lacks_has_its_bar_from_the_second_source(world):
    """The first source that has a stock gives all of its bar; the second is asked only for the stocks that are listed and that the capture does not know, and a halted one is not missing."""
    second = panel_rows([FIRST]).assign(open=7.0, high=7.2, low=6.9, close=7.1, volume=300.0, amount=2130.0, **ORIGIN).assign(retrieved_at="2025-06-05T14:20:00+00:00")
    put(world.later / "vendor/second_bars.parquet", second[["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount", "source", "source_endpoint", "retrieved_at", "quality_status"]])
    _, first, said = evening(world, FIRST, start(world), states={s: v for s, v in EVENINGS[FIRST].items() if s != QUIET} | {LEAVES: None})
    bars, sources = rows(first, "bars"), said["tables"]["bars"]["sources"]
    assert sources == {"order": ["tencent_eod_snapshot", "tickflow"], "not in the capture": [QUIET, LEAVES], "from the second": [QUIET], "in no source": {LEAVES: "no bar of the day"}}
    assert bars.loc[QUIET, ["open", "high", "low", "close", "volume", "amount"]].tolist() == [7.0, 7.2, 6.9, 7.1, 300.0, 2130.0] and bars.loc[QUIET, "serving_provider"] == "tickflow"
    assert bars.loc[QUIET, "available_at"] == "2025-06-05 22:20:00" and bars.loc[OPEN, "close"] == 10.2 and bars.loc[OPEN, "serving_provider"] == "tencent_eod_snapshot" and HALT not in bars.index
    row = rows(first, "panel").loc[QUIET]
    assert row["close"] == 7.1 and row["serving_provider"] == "tickflow" and row["st_status"] == "UNKNOWN" and row["buy_excluded"]                         # nobody said tonight whether it is a risk stock
    assert json.loads((first / "more.json").read_text())["bars"]["fetched up to"] == "2025-06-05T17:13:00+08:00"
    assert said[program.LACKING] == {"industry": [], "shares": []}


def test_a_stock_with_a_bar_from_the_second_source_may_lack_something_too(world):
    second = panel_rows([FIRST]).assign(**ORIGIN).assign(retrieved_at="2025-06-05T14:20:00+00:00")
    put(world.later / "vendor/second_bars.parquet", second[["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount", "source", "source_endpoint", "retrieved_at", "quality_status"]])
    without_industry(world, QUIET)
    _, _, said = evening(world, FIRST, start(world), states={s: v for s, v in EVENINGS[FIRST].items() if s != QUIET})
    assert said[program.LACKING]["industry"] == [QUIET]


def test_a_capture_without_most_stocks_is_none(world, monkeypatch):
    monkeypatch.setattr(program, "SECOND_MOST", 2)
    with pytest.raises(Refused, match="lacks 3 stocks: that is no capture"):
        evening(world, FIRST, start(world), states={s: EVENINGS[FIRST][s] for s in (OPEN, CHAIN)} | {LEAVES: None})


def test_the_second_source_is_asked_slowly_and_not_while_another_program_has_its_quota(tmp_path, monkeypatch):
    (tmp_path / "u0/bars").mkdir(parents=True)
    waited, given, says = [], [], {QUIET: "TRANSIENT"}
    bar = panel_rows([END, FIRST]).query("symbol == @OPEN").assign(**ORIGIN)

    def asked(symbol, first, last):
        given.append((symbol, first, last))
        return SimpleNamespace(rows=2, frame=bar, retry_class="OK", error=None) if symbol == OPEN else SimpleNamespace(rows=0, frame=bar.iloc[:0], retry_class=says.get(symbol, "EMPTY"), error=says.get(symbol))

    monkeypatch.setattr(program, "DATA", tmp_path)
    monkeypatch.setattr(program, "TickFlowSource", lambda max_retries: SimpleNamespace(daily_bars=asked))
    monkeypatch.setattr(program.time, "sleep", waited.append)
    monkeypatch.setattr(program.extend, "quota_owner_running", lambda: None)
    monkeypatch.setattr(program.extend, "in_reserved_window", lambda now: False)
    vendor = program.Network()
    frame, none = vendor.bars([OPEN, HALT, QUIET, NEW], FIRST)
    ended = "not read: the source is not asked any more after "
    assert frame["trade_date"].tolist() == [FIRST] and none == {HALT: "no bar of the day", QUIET: f"{ended}TRANSIENT", NEW: f"{ended}TRANSIENT"} and waited == [0, 7.5, 7.5, 7.5] and vendor.asked == {"tickflow": 4}         # twice in a row
    says[QUIET] = "RATE_LIMITED"
    assert vendor.bars([QUIET, OPEN], FIRST)[1] == dict.fromkeys([QUIET, OPEN], f"{ended}RATE_LIMITED") and len(given) == 5
    assert given[0][1] < FIRST == given[0][2]
    for name, answer in (("quota_owner_running", lambda: "fresh_blind_daily.py"), ("in_reserved_window", lambda now: True)):
        with monkeypatch.context() as patch:
            patch.setattr(program.extend, name, answer)
            assert "has the quota" in vendor.bars([OPEN], FIRST)[1][OPEN]
    with (tmp_path / "u0/bars/tickflow_quota.lock").open("a") as other:
        program.fcntl.flock(other, program.fcntl.LOCK_EX)
        assert vendor.bars([OPEN], FIRST)[1] == {OPEN: "not read: the program that extends the panel has the quota of the source"} and len(given) == 5


# -- the two commands of the other program -----------------------------------------------------------------------

EVENTS = ["block_trades", "unusual", "institutions", "holders"]


@pytest.fixture()
def answers(world, monkeypatch):
    """A folder of answers and how to put one evening into it: rows per table as [(stock, day, amount)], and what the status says of a table."""
    store, kept = world.out / "answers", {}
    shape = {name: pd.read_parquet(world.data / f"u0/flows/v1/{name}.parquet") for name in program.FLOWS}
    amount = {"margin": "loan_balance", "block_trades": "rank_of_day", "unusual": "reason_code", "institutions": "reason", "holders": "shares"}

    def told(table, rows, sessions, read):                                          # what normalise makes of the answer: here the test says it
        name = next(n for n, t in FLOW_TABLES.items() if t is table)
        kept.update({token: {"margin": rows_} for token, rows_ in place.stored.items()})
        given = kept[str(dict(rows[0])["SCODE" if name == "margin" else "SECURITY_CODE"])][name] if rows else []
        frame = pd.DataFrame(given, columns=["symbol", "day", "value"]).astype({"day": "datetime64[ns]"})
        late = {FIRST: SECOND, END: FIRST, SECOND: THIRD}
        at = frame["day"].map(late) + pd.Timedelta(hours=9) if name == "margin" else frame["day"] + pd.Timedelta(hours=21)
        out = shape[name].iloc[:0].reindex(range(len(frame))).assign(**ORIGIN).assign(retrieved_at=read, available_at=at, symbol=frame["symbol"], **{TABLES[name].late: frame["day"]})
        return out.assign(**{amount[name]: frame["value"].astype(str if name in ("unusual", "institutions") else float)}, **({"holder": "h", "direction": "up"} if name == "holders" else {}))

    def put_evening(day: pd.Timestamp, rows: dict, stamp: str = "223100", silent=(), **said) -> dict:
        folder = store / str(day.date())
        folder.mkdir(parents=True, exist_ok=True)
        token, tables_said = f"{day.date()} {stamp}", {}
        kept[token] = {name: rows.get(name, [(OPEN, day, 1)] if name != "margin" else [(OPEN, END if day == FIRST else FIRST, 1)]) for name in program.FLOWS}
        days = [d for d in SESSIONS if END <= d <= day]
        for name, places in program.tables.ALWAYS.items():                          # without one the evening's program refuses
            told_of = said.get(name, {}).get("sessions", {str(d.date()): {"published": True} for d in days})
            kept[token][name] = [*kept[token][name], *((DAILY[at], D(d), 1) for d, one in told_of.items() if one["published"] and (name, d) not in silent for at in places)]
        for name in program.FLOWS:
            columns = list(FLOW_TABLES[name].columns)
            line = [token if c in ("SCODE", "SECURITY_CODE") else None for c in columns]
            path = folder / f"{day.date()}_{name}_w_{stamp}.json.gz"
            path.write_bytes(gzip.compress(json.dumps({"columns": columns, "rows": [line], "retrieved_at": f"{day.date()}T14:31:30+00:00"}).encode()))
            counted = {}
            for s, d, _ in kept[token][name]:
                counted.setdefault(str(D(d).date()), {"SH": 0, "SZ": 0})[s[-2:]] += 1
            tables_said[name] = {"complete": True, "began": f"{day.date()}T{stamp[:2]}:{stamp[2:4]}:00.123456+08:00", "from": str(END.date()), "files": [f"{day.date()}/{path.name}"], "sessions": {str(d.date()): {"published": True} for d in days if name != "margin" or d < day}} | said.get(name, {})
            for d, one in tables_said[name]["sessions"].items():
                one.setdefault("readings", [{"rows": {"SH": 99, "SZ": 99}}, {"rows": counted.get(d, {"SH": 0, "SZ": 0})}])              # the last reading counts
        put_json(folder / f"{day.date()}_status_{stamp}.json", {"tables": tables_said})
        return tables_said

    monkeypatch.setattr(program, "normalise", told)
    monkeypatch.setattr(program, "present", lambda *a, **k: pytest.fail("nobody is asked without --allow-network"))
    place = SimpleNamespace(store=store, stored={}, put=put_evening, how={"present": Path("x"), "flow_store": store, "without": ["intraday"]})
    return place


def handed_on(out: Path, name: str, value: str) -> list:
    """(stock, day, value) of all files of one table."""
    files = json.loads((out / "more.json").read_text())[name]["files"]
    rows = pd.concat([pd.read_parquet(f["path"]) for f in files]) if files else pd.DataFrame(columns=["symbol", TABLES[name].late, value])
    assert not rows.duplicated(list(TABLES[name].keys)).any()
    return sorted((s, str(d.date()), v) for s, d, v in zip(rows["symbol"], rows[TABLES[name].late], rows[value]) if s not in DAILY.values())


def not_there(out: Path) -> dict:
    return {name: one["missing sessions"] for name, one in json.loads((out / "more.json").read_text()).items() if "missing sessions" in one}


def test_a_day_that_one_table_lacks_is_named_and_the_days_after_it_go_on(world, answers):
    """Second supplement: no row of such a day is handed on, the time goes on, and the day leaves the list when a later evening finds it."""
    lacks = {"sessions": {"2025-06-04": {"published": True}, "2025-06-05": {"published": False, "why": "SZ has 12 rows"}}}
    answers.put(FIRST, {"unusual": [(OPEN, FIRST, 1)]}, silent=[("unusual", "2025-06-04")], unusual=lacks)
    _, first, said = evening(world, FIRST, start(world), **answers.how)
    assert not_there(first) == {"block_trades": [], "unusual": ["2025-06-05"], "institutions": [], "holders": []} and handed_on(first, "unusual", "reason_code") == []
    more = json.loads((first / "more.json").read_text())
    assert {n: more[n]["fetched up to"] for n in program.FLOWS} == dict.fromkeys(program.FLOWS, "2025-06-05T22:31:00+08:00") and said["tables"]["unusual"]["not published"] == {"2025-06-05": "SZ has 12 rows"}
    assert not said["not read completely"] and handed_on(first, "block_trades", "rank_of_day") == [(OPEN, "2025-06-05", 1.0)]
    lacks["sessions"]["2025-06-06"] = {"published": True}
    answers.put(SECOND, {"unusual": [(OPEN, FIRST, 1), (CHAIN, SECOND, 1)]}, unusual=lacks)
    _, second, _ = evening(world, SECOND, first, **answers.how)
    assert not_there(second)["unusual"] == ["2025-06-05"] and handed_on(second, "unusual", "reason_code") == [(CHAIN, "2025-06-06", "1")] and json.loads((second / "more.json").read_text())["unusual"]["fetched up to"] == "2025-06-06T22:31:00+08:00"
    answers.put(THIRD, {"unusual": [(OPEN, FIRST, 1), (CHAIN, SECOND, 1), (OPEN, THIRD, 1)]})
    _, third, said = evening(world, THIRD, second, **answers.how)
    assert not_there(third)["unusual"] == [] and handed_on(third, "unusual", "reason_code") == [(OPEN, "2025-06-05", "1"), (OPEN, "2025-06-09", "1"), (CHAIN, "2025-06-06", "1")] and said["tables"]["unusual"]["of earlier sessions"] == 3                    # its own and the two of every day


def test_an_evening_that_was_not_read_leaves_the_table_where_it_was(world, answers):
    answers.put(FIRST, {}, holders={"complete": False, "why not": "HTTP 502"}, institutions={"gone": ["600001.SH 2025-06-02"]})
    code, first, said = evening(world, FIRST, start(world), **answers.how)
    more = json.loads((first / "more.json").read_text())
    assert code == 4 and said["not read completely"] == {"holders": "HTTP 502"} and more["holders"] == {"files": [], "fetched up to": "2025-06-05T00:00:00+08:00", "missing sessions": []}
    assert said["tables"]["institutions"]["gone"] == ["600001.SH 2025-06-02"] and said["tables"]["institutions"]["complete"]
    answers.put(SECOND, {"holders": [(OPEN, FIRST, 1), (OPEN, SECOND, 1)]}, block_trades={"sessions": {"2025-06-06": {"published": True}}, "from": "2025-06-06"}, holders={"sessions": {"2025-06-06": {"published": True}}})
    _, second, _ = evening(world, SECOND, first, **answers.how)
    assert not_there(second) == {"block_trades": [], "unusual": [], "institutions": [], "holders": ["2025-06-05"]}                     # a day that nobody has read is as unknown as one that was not published
    assert handed_on(second, "holders", "shares") == [(OPEN, "2025-06-06", 1.0)] and len(handed_on(second, "block_trades", "rank_of_day")) == 2


def test_the_source_counts_as_it_is_now_row_by_row(world, answers):
    """A deal with a new number is the same deal, a row that came late is added, one that is gone is taken away; a row that is the same keeps the time at which it was first read."""
    answers.put(FIRST, {"block_trades": [(OPEN, FIRST, 1), (CHAIN, FIRST, 2)], "holders": [(OPEN, FIRST, 1), (CHAIN, FIRST, 2)]})
    _, first, _ = evening(world, FIRST, start(world), **answers.how)
    before = {p: hash_file(p) for p in first.iterdir()}
    answers.put(SECOND, {"block_trades": [(OPEN, FIRST, 1), (CHAIN, FIRST, 7), (OPEN, SECOND, 1)], "holders": [(OPEN, FIRST, 1), (QUIET, FIRST, 3)]})
    _, second, said = evening(world, SECOND, first, **answers.how)
    assert handed_on(second, "block_trades", "rank_of_day") == [(OPEN, "2025-06-05", 1.0), (OPEN, "2025-06-06", 1.0), (CHAIN, "2025-06-05", 7.0)]
    assert handed_on(second, "holders", "shares") == [(QUIET, "2025-06-05", 3.0), (OPEN, "2025-06-05", 1.0)] and said["tables"]["holders"]["changed or no longer there"] == 1
    files = [f["path"] for f in json.loads((second / "more.json").read_text())["holders"]["files"]]
    kept = pd.concat([pd.read_parquet(p) for p in files]).set_index("symbol")["retrieved_at"]
    assert kept[OPEN] == "2025-06-05T14:31:30+00:00" and kept[QUIET] == "2025-06-06T14:31:30+00:00" and str(first / "holders.parquet") in said["files of earlier evenings that this one replaces"]["holders"]
    assert before == {p: hash_file(p) for p in first.iterdir()}


@pytest.mark.parametrize("read_before", [False, True])
def test_the_command_of_the_flows_is_not_started_when_its_host_has_refused(world, answers, monkeypatch, lines, read_before):
    """The same host gives the numbers of shares. What it answered earlier this evening still counts; without that the tables stay behind, and the folder says why."""
    Site(monkeypatch, 403)
    monkeypatch.setattr(program.Stored, "shares", lambda self, symbols: program.Network().shares(symbols))
    if read_before:
        answers.put(FIRST, {"margin": [(OPEN, END, 1)]})
    code, out, said = evening(world, FIRST, start(world), allow_network=True, **answers.how)                     # the fixture fails when the command is started
    assert code == 4 and lines() == ["REFUSED BY datacenter-web.eastmoney.com: 403"]
    why = "datacenter-web.eastmoney.com refused in this run and was not asked again"
    assert {k: v for k, v in said["not read completely"].items() if k != "shares"} == ({} if read_before else dict.fromkeys(program.FLOWS, why))
    assert {said["tables"][name].get("reason") for name in program.FLOWS} == ({None} if read_before else {why}) and (set(program.FLOWS) <= set(said["behind"])) != read_before


@pytest.mark.parametrize("sh, sz, here", [(45, 0, 1), (0, 0, 1), (1, 3, 0)])
def test_an_event_table_has_as_many_rows_as_the_status_says_or_the_session_is_missing(world, answers, sh, sz, here):
    """The command counted when it read: fewer or more here, on either exchange, and nobody knows what was lost. The stored rows of the day stay as they are, those of other days go on."""
    counts = {"SH": sh, "SZ": sz}
    told = lambda: {"sessions": {"2025-06-04": {"published": True}, "2025-06-05": {"published": True, "readings": [{"rows": dict(counts)}]}, "2025-06-06": {"published": True}, "2025-06-09": {"published": True}}}  # noqa: E731
    answers.put(FIRST, {"unusual": [(OPEN, FIRST, 1)] * here}, silent=[("unusual", "2025-06-05")], unusual={"sessions": {d: one for d, one in told()["sessions"].items() if d < "2025-06-06"}})
    _, first, said = evening(world, FIRST, start(world), **answers.how)
    assert not_there(first) == {"block_trades": [], "unusual": ["2025-06-05"], "institutions": [], "holders": []} and handed_on(first, "unusual", "reason_code") == []
    place = "SZ" if counts["SZ"] else "SH"
    assert f"{place} has {counts[place]} rows in the status and {here if place == 'SH' else 0} here" in said["tables"]["unusual"]["not published"]["2025-06-05"]
    answers.put(SECOND, {"unusual": [(OPEN, FIRST, 1), (CHAIN, SECOND, 1), ("900957.SH", SECOND, 1)]}, unusual={"sessions": {"2025-06-05": {"published": True, "readings": [{"rows": {"SH": 2, "SZ": 1}}]}, "2025-06-06": {"published": True, "readings": [{"rows": {"SH": 2, "SZ": 1}}]}}})
    _, second, _ = evening(world, SECOND, first, **answers.how)
    assert not_there(second)["unusual"] == [] and [r[:2] for r in handed_on(second, "unusual", "reason_code")] == [(OPEN, "2025-06-05"), (CHAIN, "2025-06-06"), ("900957.SH", "2025-06-06")]                     # a B share is not counted
    counts["SZ"] = 7
    answers.put(THIRD, {"unusual": [(CHAIN, SECOND, 1)]}, unusual=told())
    _, third, _ = evening(world, THIRD, second, **answers.how)
    assert "2025-06-05" in not_there(third)["unusual"] and (OPEN, "2025-06-05", "1") in handed_on(third, "unusual", "reason_code")


def test_the_margin_numbers_stop_at_a_hole_and_say_when_they_were_checked(world, answers):
    answers.put(FIRST, {}, margin={"sessions": {"2025-06-04": {"published": False, "why": "SH has 90 % of the day before"}}})
    base = start(world)
    _, first, _ = evening(world, FIRST, base, **answers.how)
    more = json.loads((first / "more.json").read_text())
    older = json.loads((base / "more.json").read_text())["margin"]
    assert more["margin"] == {"files": [], "fetched up to": older["fetched up to"], "checked whole": older["checked whole"]} and "missing sessions" not in more["margin"]
    answers.put(SECOND, {"margin": [(OPEN, FIRST, 1)]}, margin={"sessions": {"2025-06-05": {"published": True}}, "from": "2025-06-05"})
    _, second, _ = evening(world, SECOND, first, **answers.how)
    assert json.loads((second / "more.json").read_text())["margin"]["fetched up to"] == older["fetched up to"]                          # the numbers of the fourth are still not there
    answers.put(SECOND, {"margin": [(OPEN, END, 1), (OPEN, FIRST, 1)]}, stamp="233000", margin={"checked whole": "2025-06-06T15:30:00.5+00:00"})
    _, again, _ = evening(world, SECOND, first, name="again", **answers.how)
    margin = json.loads((again / "more.json").read_text())["margin"]
    assert margin["fetched up to"] == margin["checked whole"] == "2025-06-06T23:30:00+08:00" and handed_on(again, "margin", "loan_balance") == [(OPEN, "2025-06-04", 1.0), (OPEN, "2025-06-05", 1.0)]


def test_the_status_may_speak_of_margin_sessions_that_its_answers_do_not_hold(world, answers):
    answers.put(FIRST, {"margin": [(OPEN, END, 1)]})
    _, first, _ = evening(world, FIRST, start(world), **answers.how)
    answers.put(SECOND, {"margin": [(OPEN, FIRST, 1)]})                                               # the fourth is published and was read on the evening before; "from" reaches back to it
    _, second, _ = evening(world, SECOND, first, **answers.how)
    assert handed_on(second, "margin", "loan_balance") == [(OPEN, "2025-06-04", 1.0), (OPEN, "2025-06-05", 1.0)]


@pytest.mark.parametrize("late", ["", "a second try of the evening before", "one that failed again", "one that calls it unpublished"])
@pytest.mark.parametrize("begins", ["2025-06-04", "2025-06-05"])
def test_a_margin_session_counts_when_its_rows_are_there(world, answers, late, begins):
    """The status calls the fourth published, and no answer of this evening holds it. A reading that came after the folder of the evening before had been made has it, or the table stays where it was."""
    answers.put(FIRST, {}, margin={"complete": False, "why not": "rows are gone"})
    base = start(world)
    _, first, _ = evening(world, FIRST, base, **answers.how)
    if late:
        answers.put(FIRST, {"margin": [(OPEN, END, 7)]}, stamp="235000", margin={"complete": late != "one that failed again", "why not": "rows are gone", "sessions": {"2025-06-04": {"published": late != "one that calls it unpublished"}}})
    answers.put(SECOND, {"margin": [(OPEN, FIRST, 1)]}, margin={"from": begins})                      # the answers of this evening may begin after the hole
    code, second, said = evening(world, SECOND, first, **answers.how)
    up_to = json.loads((second / "more.json").read_text())["margin"]["fetched up to"]
    if late == "a second try of the evening before":
        assert handed_on(second, "margin", "loan_balance") == [(OPEN, "2025-06-04", 7.0), (OPEN, "2025-06-05", 1.0)] and up_to == "2025-06-06T22:31:00+08:00" and "margin" not in said["not read completely"]
    else:
        assert code == 4 and handed_on(second, "margin", "loan_balance") == [(OPEN, "2025-06-05", 1.0)] and up_to == json.loads((base / "more.json").read_text())["margin"]["fetched up to"]
        assert said["not read completely"]["margin"].endswith("no answer here has a row of 2025-06-04") and "margin" in said["behind"]


def stored_answer(world, answers, d: pd.Timestamp, rows, read: str) -> None:
    """An answer of ``fetch``, as the base was made from: one file a session."""
    columns, token = list(FLOW_TABLES["margin"].columns), f"stored {d.date()} {len(answers.stored)}"
    answers.stored[token] = rows
    place = world.later / "margin"
    place.mkdir(exist_ok=True)
    (place / f"{d.date()}.json.gz").write_bytes(gzip.compress(json.dumps({"columns": columns, "rows": [[token if c == "SCODE" else None for c in columns]], "retrieved_at": read}).encode()))


def test_sessions_made_up_afterwards_are_whole_once_the_first_evening_has_read_the_tables(world, answers):
    """A base to the fourth; the fifth and the sixth made later from the captures, without the flow tables; then an evening whose reading goes back far enough. Until it does, the sessions count as not read."""
    base = start(world)
    on, leave = base, {"without": ["intraday", *program.FLOWS]}
    for day in (FIRST, SECOND):
        code, on, said = evening(world, day, on, **answers.how | leave)
        more = json.loads((on / "more.json").read_text())
        assert code == 4 and said["the evening's program refuses"] is None and said["the next evening can stand on it"] and set(program.FLOWS) <= set(said["behind"])
        assert {more[name]["fetched up to"] for name in program.FLOWS} == {"2025-06-05T00:00:00+08:00"}
        raw = program.replace(program.raw_tables(args_of(world, "day", day=str(day.date()), pretended_end=str(END.date()))), more=program.read_more(more))
        assert {(name, str(d.date())) for name, d in raw.missing_days(day)} == {(name, str(d.date())) for name in tuple(program.FLOWS[1:]) for d in (FIRST, SECOND) if d <= day}                        # as the program that scores reads the folder
    lacks = {"sessions": {"2025-06-05": {"published": True}, "2025-06-06": {"published": False, "why": "SZ has 12 rows"}, "2025-06-09": {"published": True}}}
    events = {name: [(OPEN, FIRST, 1), (OPEN, SECOND, 1), (OPEN, THIRD, 1)] for name in program.FLOWS[1:]}
    margin = [(OPEN, END, 1), (OPEN, FIRST, 1), (OPEN, SECOND, 1)]
    for name, other, missing in (("whole", {}, []), ("one day is not whole", {"unusual": lacks}, ["2025-06-06"])):
        answers.put(THIRD, events | {"margin": margin}, **other)
        _, third, said = evening(world, THIRD, on, name=name, **answers.how)
        assert not_there(third) == {"block_trades": [], "unusual": missing, "institutions": [], "holders": []} and len(handed_on(third, "block_trades", "rank_of_day")) == 3 and len(handed_on(third, "margin", "loan_balance")) == 3
        assert not set(program.FLOWS) & set(said["behind"])


@pytest.mark.parametrize("rows, read, taken", [
    ([(OPEN, 1), (QUIET, 1)], "2025-06-06T09:00:00+08:00", True), ([(OPEN, 1), (QUIET, 1)], "2025-06-06T08:59:59+08:00", False), ([(OPEN, 1)], "2025-06-07T09:00:00+08:00", False), ([(OPEN, 1), (QUIET, 1), (CHAIN, 1)], "2025-06-07T09:00:00+08:00", True), (None, None, False)],
    ids=["whole", "read too early", "no row of Shenzhen", "more rows", "no answer"])
@pytest.mark.parametrize("stood", [2, 3])
def test_margin_sessions_between_a_base_and_the_first_evening_come_from_the_stored_answers(world, answers, rows, read, taken, stood):
    """The first evening asks from the newest session on that is stored, and the base did not have the one before it. It is taken from the answers that were stored, when they are whole by the rules of an evening."""
    registered = pd.read_parquet(world.data / "u0/flows/v1/margin.parquet")
    last = registered[registered["trade_date"].eq(END)]
    put(world.data / "u0/flows/v1/margin.parquet", pd.concat([registered[registered["trade_date"].ne(END)], *(last.assign(symbol=s) for s in (OPEN, QUIET, CHAIN)[:stood])], ignore_index=True))
    _, first, _ = evening(world, FIRST, start(world), **answers.how | {"without": ["intraday", *program.FLOWS]})
    answers.stored = {}
    if rows:
        stored_answer(world, answers, FIRST, [(s, FIRST, n) for s, n in rows], read)
    answers.put(SECOND, {"margin": [(OPEN, END, 1), (QUIET, END, 1)]}, margin={"sessions": {"2025-06-04": {"published": True}}})
    code, second, said = evening(world, SECOND, first, name="second", **answers.how)
    assert said["the evening's program refuses"] is None
    whole = taken and not (stood == 3 and len(rows) == 2)                                                                     # two rows after three: fewer than 98 %, on the exchange of the third
    assert ("margin" not in said["behind"]) == whole and [r[1] for r in handed_on(second, "margin", "loan_balance")].count("2025-06-05") == (len(rows) if whole else 0)
    assert said["tables"]["margin"].get("from the stored answers") == (["2025-06-05"] if whole else None)


def test_a_stored_answer_does_not_speak_against_the_status_of_the_evening(world, answers):
    """The status is the newer word on a session: what it calls unpublished is not taken from elsewhere."""
    _, first, _ = evening(world, FIRST, start(world), **answers.how | {"without": ["intraday", *program.FLOWS]})
    last = pd.read_parquet(world.data / "u0/flows/v1/margin.parquet").query("trade_date == @END")
    put(world.data / "u0/flows/v1/margin.parquet", pd.concat([last, last.assign(symbol=QUIET)], ignore_index=True))
    stored_answer(world, answers, FIRST, [(OPEN, FIRST, 1), (QUIET, FIRST, 1)], "2025-06-06T09:30:00+08:00")
    answers.put(SECOND, {"margin": [(OPEN, END, 1)]}, margin={"sessions": {"2025-06-04": {"published": True}, "2025-06-05": {"published": False, "why": "SZ has no row"}}})
    _, second, said = evening(world, SECOND, first, name="second", **answers.how)
    assert "margin" in said["behind"] and "from the stored answers" not in said["tables"]["margin"] and "2025-06-05" not in {r[1] for r in handed_on(second, "margin", "loan_balance")}


def test_a_margin_row_of_the_morning_after_waits_for_its_evening(world, answers):
    """The numbers of a session come on the next morning: an evening does not hand on those of its own day, also when an answer already has them."""
    answers.put(FIRST, {"margin": [(OPEN, END, 1), (OPEN, FIRST, 2)]}, margin={"sessions": {str(d.date()): {"published": True} for d in (END, FIRST)}})
    _, first, _ = evening(world, FIRST, start(world), **answers.how)
    assert handed_on(first, "margin", "loan_balance") == [(OPEN, "2025-06-04", 1.0)]


@pytest.mark.parametrize("change, left_open", [({"complete": "yes"}, "whether the reading is complete"), ({"sessions": {}}, "which sessions were published"), ({"sessions": {"2025-06-04": {"published": True}}}, "which sessions"),
                                               ({"sessions": {"2025-06-05": {"published": None}}}, "which sessions"), ({"sessions": {"2025-06-05": {"published": True, "readings": []}}}, "how many rows"), ({"sessions": {"2025-06-05": {"published": True, "readings": [{"rows": {"SH": 1}}]}}}, "how many rows"), ({"began": "2025-06-05"}, "at what time in China"), ({"began": "2025-06-05T22:31:00"}, "at what time in China"), ({"files": []}, "which answers count"), ({"from": None}, "since which day")])
def test_a_status_that_leaves_something_open_is_refused(world, answers, change, left_open):
    answers.put(FIRST, {}, unusual=change)
    with pytest.raises(Refused, match=f"does not say of its tables what they are worth.*unusual.*{left_open}"):
        evening(world, FIRST, start(world), **answers.how)


def test_answers_to_another_question_or_of_no_evening_are_refused(world, answers):
    with pytest.raises(Refused, match="no answers of 2025-06-05"):
        evening(world, FIRST, start(world), **answers.how)
    path = answers.store / answers.put(FIRST, {})["block_trades"]["files"][0]
    path.write_bytes(gzip.compress(json.dumps({"columns": list(FLOW_TABLES["block_trades"].columns)[1:], "rows": [], "retrieved_at": "x"}).encode()))
    with pytest.raises(Refused, match="another question"):
        evening(world, FIRST, world.out / "base", **answers.how)


@pytest.mark.parametrize("missing, reached", [([], "2025-06-05T17:20:00+08:00"), (["2025-06-05"], "2025-06-05T00:00:00+08:00")])
def test_the_minutes_reach_the_day_only_with_its_session(world, monkeypatch, missing, reached):
    (world.out / "live/2025-06-05").mkdir(parents=True)
    given = {}

    def made(src, script, command, *args, allowed=(0,)):
        args = list(map(str, args))
        given[script] = args
        work, daily = Path(args[args.index("--out") + 1]), pd.read_parquet(args[args.index("--daily") + 1])
        assert not daily.duplicated(["symbol", "trade_date"]).any() and daily["trade_date"].nunique() == 5 and daily["trade_date"].max() == FIRST
        days = [END, FIRST]                                                                   # also of a session with too few stocks some rows are there
        put(work / "intraday.parquet", pd.DataFrame({"symbol": OPEN, "trade_date": days, "available_at": [d + pd.Timedelta(hours=21) for d in days], **ORIGIN, "retrieved_at": [f"{d.date()}T09:20:00+00:00" for d in days], "twap": np.float32(1)}))
        put_json(work / "intraday_manifest.json", {"extra": {"evening": {"missing": missing, "sessions": ["2025-06-04", "2025-06-05"]}}})

    monkeypatch.setattr(program, "present", made)
    _, first, said = evening(world, FIRST, start(world), present=Path("x"), minutes=world.out / "live", without=list(program.FLOWS))
    assert json.loads((first / "more.json").read_text())["intraday"]["fetched up to"] == reached and said["tables"]["intraday"]["new rows"] == 1 - len(missing)
    assert sorted(p.name for p in first.iterdir() if p.name.startswith("_")) == [] and "--workers" in given["u0_minute_bars.py"]


def test_the_command_of_the_other_program_must_end_well(tmp_path, monkeypatch):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/x.py").write_text("import sys; sys.exit(int(sys.argv[2]))")
    src = SimpleNamespace(present=tmp_path)
    program.present(src, "x.py", "make", 0), program.present(src, "x.py", "make", 4, allowed=(0, 4))
    with pytest.raises(Refused, match="x.py make ended with 4"):
        program.present(src, "x.py", "make", 4)


# -- base -------------------------------------------------------------------------------------------------------

def folder_of(world, monkeypatch=None) -> tuple:
    work = world.out / "work"
    work.mkdir(parents=True)
    args = args_of(world, "base", to=str(SECOND.date()), pretended_end=str(END.date()))
    raw = program.raw_tables(args)
    return program.Folder(work, raw), program.Sources(world.out, args.shares, args.industry, args.reports, args.lists, args.delistings, Path("x"), world.later, "2025-06-05")


def forward_panel(world, join=FIRST, differences=None) -> Path:
    """A forward panel with the evidence that its manifest names, as far as ``base`` reads it."""
    place, u0 = world.out / "forward", world.data / "u0"
    place.mkdir(parents=True)
    days = SESSIONS[(SESSIONS >= join) & (SESSIONS <= SECOND)]
    bars = pd.read_parquet(u0 / "panel/daily_bars_raw.parquet")
    wrong = bars["symbol"].eq(OPEN) & bars["trade_date"].eq(FIRST)
    files = {"bars": put(u0 / "later/bars.parquet", bars.assign(volume=bars["volume"].mask(wrong, 10.0), amount=bars["amount"].mask(wrong, 100.0), quality_status=np.where(wrong, program.extend.QUALITY_CORRECTED, "OK"))),
             "certified_factors": u0 / "pit/adjust_factors.parquet", "adjust_factors": put(u0 / "later/adjust_factors.parquet", VENDOR_FACTORS),
             "certified_corporate_actions": u0 / "pit/corporate_actions.parquet", "corporate_actions": put(u0 / "later/corporate_actions.parquet", VENDOR_DIVIDENDS)}
    put(place / program.forward.PANEL_FILE, panel_rows(days, 1.5)), put(place / program.forward.MISSING_FILE, pd.DataFrame()), put(place / program.forward.DIFFERENCES_FILE, differences if differences is not None else pd.DataFrame())
    put_json(place / program.forward.MANIFEST_FILE, {"window": [str(join.date()), str(SECOND.date())], "inputs": {n: {"path": str(p.relative_to(u0)), "sha256": hash_file(p)} for n, p in files.items()}})
    return place


def test_the_prices_go_on_from_one_set_of_evidence(world, monkeypatch):
    folder, src = folder_of(world)
    src = program.replace(src, forward=forward_panel(world, join=SECOND))
    monkeypatch.setattr(program.forward, "gaps", lambda *a: {"st_unknown": {OPEN}})
    monkeypatch.setattr(program.forward, "load_forward_panel", lambda place, accepted: (pd.read_parquet(place / program.forward.PANEL_FILE), None))
    assert program.base_prices(folder, src, SECOND) == SECOND
    panel = pd.read_parquet(folder.at / "panel.parquet")
    assert panel.groupby("trade_date")["adjust_factor"].first().to_dict() == {FIRST: 1.0, SECOND: 1.5}                                          # certified rows before the join, those of the forward panel from it on
    row = panel[panel["symbol"].eq(OPEN) & panel["trade_date"].eq(FIRST)].iloc[0]
    assert (row["volume"], row["amount"]) == (10.0, 100.0) and folder.said["panel"]["corrected"] == [f"{OPEN} 2025-06-05"]
    assert pd.read_parquet(folder.at / "bars.parquet")["trade_date"].min() == FIRST and folder.said["bars"]["older_rows"]["volume_differs"] == 0
    assert folder.said["adjust_factors"]["joined_on"] == "2025-06-06" and folder.more["adjust_factors"]["files"] == []                       # the certified steps count up to the join, and there is none
    assert folder.more["adjust_factors"]["fetched up to"] == "2025-06-07T00:00:00+08:00"                                                        # read on 2025-07-01, for days up to the 6th
    assert folder.said["panel"]["holes"] == {"st_unknown": {"names": 1, "which": [OPEN]}}
    used = world.data / "u0/later/adjust_factors.parquet"
    VENDOR_FACTORS.iloc[:3].to_parquet(used, index=False)
    with pytest.raises(Refused, match="is not the file that .* was made from"):
        program.base_prices(folder, src, SECOND)


def test_a_base_hands_on_what_the_exchanges_published_otherwise(world, monkeypatch):
    """Without a price, by stock and day, up to the last day of the base."""
    folder, src = folder_of(world)
    found = pd.DataFrame([(OPEN, SECOND, "previous_close"), (CHAIN, FIRST, "previous_close"), (HALT, THIRD, "previous_close"), (QUIET, FIRST, "limit_up"), (QUIET, END, "limit_up")], columns=["symbol", "trade_date", "check"]).assign(ours="10.0", published="9.5")
    src = program.replace(src, forward=forward_panel(world, join=END, differences=found))
    monkeypatch.setattr(program.forward, "gaps", lambda *a: {})
    monkeypatch.setattr(program.forward, "load_forward_panel", lambda place, accepted: (pd.read_parquet(place / program.forward.PANEL_FILE), None))
    program.base_prices(folder, src, SECOND)
    steps = [f"{CHAIN} 2025-06-05", f"{OPEN} 2025-06-06"]
    # CHAIN has a step of 10/9.5 and the exchange published 9.5: the panel differs, the step does not. OPEN has none
    assert folder.ex_days[["symbol", "ex_date", "treated", "close_before", "reference_price", "step_exchange"]].values.tolist() == [[OPEN, SECOND, "unresolved", 10.0, 9.5, 10 / 9.5]] and not len(folder.open)
    assert folder.said["panel"]["the previous close is not the exchange's"] == steps and folder.said["panel"]["differences"] == {"limit_up": [f"{QUIET} 2025-06-05"], "previous_close": steps} and "9.5" not in json.dumps(folder.said["panel"])


def test_a_base_leaves_open_what_an_evening_would(world):
    """A step of another size than the exchange's or without terms, whenever it was; no step on a day on which the exchange moved the price. Not what the errata settled, not a stock that has left."""
    folder, _ = folder_of(world)
    days = SESSIONS[(SESSIONS > END) & (SESSIONS <= "2025-06-20")]
    to, old, fifth = days[-1], days[0], days[-5]
    rows_of_it = panel_rows(days).assign(delisting_writeoff=lambda f: f["symbol"].eq(HALT) & f["trade_date"].eq(to))
    chain = factor_rows(*((s, "1900-01-01", 1.0) for s in STOCKS), (CHAIN, old, 1.08), (QUIET, fifth, 1.1), (QUIET, days[-6], 1.0 + 1e-4), (HALT, to, 1.1)).sort_values(["symbol", "effective_date"])
    moved = pd.DataFrame([(CHAIN, old), (OPEN, days[-6]), (OPEN, days[-5]), (HALT, to)], columns=["symbol", "trade_date"]).assign(check="previous_close", ours="10.0", published="9.5")
    none = pd.DataFrame(columns=["symbol", "ex_date"]).astype({"ex_date": "datetime64[ns]"})
    ex, left = program.left_by_the_panel(folder.raw, moved, rows_of_it, chain, VENDOR_DIVIDENDS, none, to)
    assert ex[["symbol", "ex_date", "treated"]].values.tolist() == [[OPEN, days[-6], "no change after the fifth session"], [OPEN, days[-5], "unresolved"]]
    assert left[["symbol", "ex_date", "why"]].values.tolist() == [[QUIET, days[-6], NO_TERMS], [QUIET, fifth, NO_TERMS], [CHAIN, old, SIZE]] and left.iloc[2][["close_before", "reference_price", "vendor"]].tolist() == [10.0, 9.5, 1.08]                          # the price before it is of the registered file
    settled = program.left_by_the_panel(folder.raw, moved, rows_of_it, chain, VENDOR_DIVIDENDS, pd.DataFrame({"symbol": [CHAIN], "ex_date": [old]}), to)[1]
    far, left = program.left_by_the_panel(folder.raw, moved, rows_of_it, chain.assign(hfq_factor=chain["hfq_factor"].replace(1.08, 1.2)), VENDOR_DIVIDENDS, none, to)
    assert far[["symbol", "ex_date", "treated", "step_exchange"]].values.tolist()[-1] == [CHAIN, old, "unresolved", pytest.approx(10 / 9.5)] and len(far) == 3 and SIZE in set(left["why"])
    assert SIZE not in set(settled["why"]) and program.left_by_the_panel(folder.raw, pd.DataFrame(), rows_of_it, chain[chain["effective_date"] < END], VENDOR_DIVIDENDS, none, to)[1].empty


def test_the_steps_after_the_join_come_from_the_later_pages(world, monkeypatch):
    folder, src = folder_of(world)
    src = program.replace(src, forward=forward_panel(world, join=END))
    monkeypatch.setattr(program.forward, "gaps", lambda *a: {})
    monkeypatch.setattr(program.forward, "load_forward_panel", lambda place, accepted: (pd.read_parquet(place / program.forward.PANEL_FILE), None))
    program.base_prices(folder, src, SECOND)
    steps, paid = (pd.read_parquet(folder.at / f"{name}.parquet") for name in ("adjust_factors", "dividends"))
    assert dict(zip(steps["symbol"], steps["hfq_factor"])) == pytest.approx({CHAIN: 10 / 9.5, HALT: 10 / 9.0, QUIET: 10 / 9.998, NEW: 1.0}) and sorted(paid["symbol"]) == [QUIET, HALT, CHAIN]


def test_an_ex_day_from_the_errata_goes_into_the_steps_the_dividends_and_the_panel(world, monkeypatch):
    """Rule (9): from its day on and under its own name, in all three tables alike; not one up to the end of the study, none twice, and no other stock moves."""
    monkeypatch.setattr(program, "END", END)
    folder, src = folder_of(world)
    put_errata(world.data, (OPEN, str(SECOND.date()), "step missing", 10 / 9.6, 0.4), (HALT, str(END.date()), "step missing", 1.1, 1.0), (CHAIN, str(THIRD.date()), "step missing", 1.1, 1.0))
    old = panel_rows([FIRST, SECOND, THIRD], 1.25)
    unknown = old["symbol"].eq(OPEN) & old["trade_date"].eq(SECOND)
    old = old.assign(limit_up_status=old["limit_up_status"].mask(unknown, "UNKNOWN"), is_limit_up=unknown)                                  # as the study's panel has a day whose reference price nobody knew
    chain = pd.concat([factor_rows((OPEN, "1900-01-01", 1.0), (OPEN, "2025-05-01", 1.25), (OPEN, "2025-06-09", 1.5)), VENDOR_FACTORS[VENDOR_FACTORS["symbol"].ne(OPEN)]], ignore_index=True)
    bars = pl.from_pandas(panel_rows(SESSIONS[SESSIONS <= THIRD]).assign(available_at="2025-06-10 16:30:00")[program.BARS]).lazy()
    rows_now, steps, paid, added = program.with_errata(folder.raw, old, chain, VENDOR_DIVIDENDS, bars, SECOND)
    now = rows_now[rows_now["symbol"].eq(OPEN)].set_index("trade_date").sort_index()
    assert added == [f"{OPEN} 2025-06-06"] and now["adjust_factor"].tolist() == pytest.approx([1.25, 1.25 * 10 / 9.6, 1.25 * 10 / 9.6]) and now["ca_cash_per_share"].tolist() == [0.0, 0.4, 0.0]
    assert now.loc[SECOND, ["ca_basis", "limit_up_status", "is_limit_up", "serving_provider", "close"]].tolist() == ["corporate_action", "FALSE", False, "tickflow", 10.0]
    others = [f[f["symbol"].ne(OPEN)].sort_values(["symbol", "trade_date"]).reset_index(drop=True) for f in (rows_now, old)]
    pd.testing.assert_frame_equal(*others)
    own = steps[steps["symbol"].eq(OPEN)].set_index("effective_date").sort_index()
    assert own["hfq_factor"].tolist() == pytest.approx([1.0, 1.25, 1.25 * 10 / 9.6, 1.5 * 10 / 9.6]) and own.loc[SECOND, ["source", "available_at"]].tolist() == ["factor_errata.csv", "2025-06-06"]
    assert paid.iloc[-1][["symbol", "cash_dividend_per_share", "source", "available_at"]].tolist() == [OPEN, 0.4, "factor_errata.csv", "2025-05-28"] and len(paid) == len(VENDOR_DIVIDENDS) + 1
    had = pd.concat([VENDOR_DIVIDENDS, dividend_rows((OPEN, SECOND, 0.4))], ignore_index=True)                                       # as it is with the one real case: the vendor has the dividend, but no step
    both = program.with_errata(folder.raw, old, chain, had, bars, SECOND)
    assert len(both[2]) == len(had) and both[0]["ca_cash_per_share"].max() == 0.4
    assert program.errata(world.data, D("2025-05-01"), END).empty                                                            # a base with a pretended end gets none of the study's own days either
    again = program.with_errata(folder.raw, rows_now, steps, paid, bars, SECOND)
    assert again[3] == [] and len(again[1]) == len(steps) and len(again[0]) == len(rows_now)
    for name, frame in (("panel", rows_now), ("adjust_factors", steps), ("dividends", paid)):
        folder.add(name, frame, SECOND)                                                                                               # the types are those of the registered files


def test_a_step_that_the_vendor_has_wrong_is_replaced_by_that_of_the_errata(world, monkeypatch):
    """Third supplement, (3): what was settled is used from then on, in the steps and in every panel row behind it."""
    monkeypatch.setattr(program, "END", END)
    folder, _ = folder_of(world)
    put_errata(world.data, (OPEN, str(SECOND.date()), "step too large", 10 / 9.6, 0.4))
    old = panel_rows([FIRST, SECOND, THIRD], 1.25)
    old = old.assign(adjust_factor=old["adjust_factor"].where(old["symbol"].ne(OPEN) | old["trade_date"].eq(FIRST), 1.25 * 1.2))
    chain = pd.concat([factor_rows((OPEN, "1900-01-01", 1.25), (OPEN, str(SECOND.date()), 1.25 * 1.2), (OPEN, "2025-06-09", 1.25 * 1.2 * 2)), VENDOR_FACTORS[VENDOR_FACTORS["symbol"].ne(OPEN)]], ignore_index=True)
    bars = pl.from_pandas(panel_rows(SESSIONS[SESSIONS <= THIRD]).assign(available_at="2025-06-10 16:30:00")[program.BARS]).lazy()
    rows_now, steps, _, added = program.with_errata(folder.raw, old, chain, VENDOR_DIVIDENDS, bars, SECOND)
    own = steps[steps["symbol"].eq(OPEN)].sort_values("effective_date")
    assert added == [f"{OPEN} 2025-06-06"] and own["hfq_factor"].tolist() == pytest.approx([1.25, 1.25 * 10 / 9.6, 2.5 * 10 / 9.6]) and own["source"].iloc[1] == "factor_errata.csv" and len(steps) == len(chain)
    assert rows_now[rows_now["symbol"].eq(OPEN)].sort_values("trade_date")["adjust_factor"].tolist() == pytest.approx([1.25, 1.25 * 10 / 9.6, 1.25 * 10 / 9.6])
    wrong = program.errata(world.data, END, SECOND)
    assert len(program.not_used_yet(wrong, chain)) == 1 and not len(program.not_used_yet(wrong, steps))
    assert program.errata_days(world.data)[["symbol", "ex_date"]].values.tolist() == [[OPEN, SECOND]]


def test_the_errata_of_a_base_stand_in_its_files(world, monkeypatch):
    monkeypatch.setattr(program, "END", END)
    folder, src = folder_of(world)
    put_errata(world.data, (OPEN, str(SECOND.date()), "step missing", 10 / 9.6, 0.4))
    src = program.replace(src, forward=forward_panel(world, join=SECOND))
    monkeypatch.setattr(program.forward, "gaps", lambda *a: {})
    monkeypatch.setattr(program.forward, "load_forward_panel", lambda place, accepted: (pd.read_parquet(place / program.forward.PANEL_FILE), None))
    program.base_prices(folder, src, SECOND)
    assert all(folder.said[name]["from_the_errata"] == [f"{OPEN} 2025-06-06"] for name in ("panel", "adjust_factors", "dividends"))
    assert rows(folder.at, "adjust_factors").loc[OPEN, "hfq_factor"] == pytest.approx(10 / 9.6) and rows(folder.at, "dividends").loc[OPEN, "cash_dividend_per_share"] == 0.4
    assert pd.read_parquet(folder.at / "panel.parquet").query("symbol == @OPEN and trade_date == @SECOND")["ca_cash_per_share"].tolist() == [0.4]
    assert {p: folder.sources.get(p) for p in lists_read(world)} == lists_read(world)


def test_a_correction_with_another_close_is_refused():
    bars = panel_rows([FIRST])[["symbol", "trade_date", "close", "volume", "amount", "serving_provider"]].iloc[:1]
    with pytest.raises(Refused, match="another close"):
        program.with_corrections(panel_rows([FIRST]), bars.assign(close=11.0))
    assert program.with_corrections(panel_rows([FIRST]), bars.iloc[:0])[1] == []


def test_whole_histories_give_what_came_after_the_end(world):
    folder, src = folder_of(world)
    program.base_histories(folder, src, SECOND)
    assert pd.read_parquet(folder.at / "shares.parquet")[["symbol", "total_shares"]].values.tolist() == [[OPEN, 2e8], [NEW, 3e8]]
    assert rows(folder.at, "reports").index.tolist() == [QUIET] and folder.more["reports"]["fetched up to"] == "2025-06-07T00:00:00+08:00" and folder.more["shares"]["fetched up to"] == "2025-07-01T08:00:00+08:00"      # the moment of the whole reading
    assert folder.said["industry"]["closed on another day than before their successor"] == [] and folder.said["shares"]["older_rows"]["equal"] == 5
    program.base_master(add_bars(folder), src, SECOND)
    assert rows(folder.at, "master").index.tolist() == [NEW] and folder.more["master"]["fetched up to"] == "2025-06-07T00:00:00+08:00"


def test_an_older_source_gives_a_base_its_own_age(world, monkeypatch):
    """Reports, figures and broken figures as far as the announcements were read, the delistings when their register was: not the day of the base."""
    folder, src = folder_of(world)
    monkeypatch.setattr(program, "broken", lambda readings, stores, workers, columns: pd.DataFrame(columns=columns))
    (world.later / "reports/manifest.json").write_text('{"covered_to": "2025-06-04"}')
    put(world.later / "delistings.parquet", pd.read_parquet(world.later / "delistings.parquet").assign(retrieved_at="2025-06-05T01:00:00+00:00"))
    program.base_histories(folder, src, SECOND), program.base_rests(folder, src, SECOND, 1), program.base_master(add_bars(folder), src, SECOND)
    assert {n: folder.more[n]["fetched up to"] for n in ("reports", "readings", "rests", "master")} == dict.fromkeys(("reports", "readings", "rests"), "2025-06-05T00:00:00+08:00") | {"master": "2025-06-05T09:00:00+08:00"}


def test_a_stock_whose_later_page_is_not_used_goes_on_as_unresolved(world):
    folder, _ = folder_of(world)
    folder.add("panel", panel_rows([FIRST, SECOND]).assign(delisting_writeoff=lambda f: f["symbol"].eq(QUIET)), SECOND)
    folder.add("adjust_factors", None, SECOND, not_joined=dict.fromkeys([CHAIN, QUIET, "600777.SH"], "the newer page has no level at the join"))
    found = program.pages_not_joined(folder, SECOND)
    assert found[["symbol", "ex_date", "treated"]].values.tolist() == [[CHAIN, SECOND, "unresolved"]] and "no level at the join" in found["reason"].iloc[0]                # the second has left, the third is nowhere
    program.add_ex_days(folder, found, SECOND)
    assert len(pd.read_parquet(folder.at / "ex_days.parquet")) == 1 and program.later.to_ask(program.later.references(pd.Series({CHAIN: 1.0}), pd.DataFrame({"symbol": [CHAIN], "prev_close": [1.0]})), VENDOR_DIVIDENDS, program.later.asked_again(found, program.later.nothing_open(), [], [], SECOND), SECOND, THIRD, SESSIONS)["the vendor had no step for an ex-day"] == [CHAIN]


@pytest.mark.parametrize("unknown, until, refused", [({SECOND: 3}, 100, None), ({SECOND: 4}, 100, "2025-06-05"), ({FIRST: 100, SECOND: 0}, 100, None), ({FIRST: 4, SECOND: 4}, 100, "no session"), ({SECOND: 50}, 50, None)])
def test_a_base_does_not_end_on_a_session_without_risk_warnings(world, monkeypatch, unknown, until, refused):
    """Three of a hundred may be unknown on its last day; an earlier day is named. Stocks of Beijing do not count (those from ``until`` on)."""
    names = [f"{600100 + n}.SH" if n >= 100 - until else f"{920000 + n}.BJ" for n in range(100)]

    def prices(folder, src, to):
        row = panel_rows([FIRST, SECOND]).query("symbol == @OPEN")
        panel = pd.concat([row.assign(symbol=s) for s in names]).reset_index(drop=True)
        hit = [names.index(s) < unknown.get(d, 0) for s, d in zip(panel["symbol"], panel["trade_date"])]
        folder.add("panel", panel.assign(st_status=np.where(hit, "UNKNOWN", "FALSE")), to)
        return FIRST

    def after(*a):
        raise InterruptedError

    monkeypatch.setattr(program, "base_prices", prices)
    monkeypatch.setattr(program, "base_histories", after)
    given = args_of(world, "base", to=str(SECOND.date()), pretended_end=str(END.date()), out=world.out / "x", forward=world.out, present=None)
    with pytest.raises(Refused, match=f"a base can go on to {refused}, and the sessions after it are made with `day`") if refused else pytest.raises(InterruptedError):
        program.cmd_base(given)
    assert not (world.out / "x").exists()


def test_the_sessions_with_unknown_states_are_named():
    """More than one in a hundred of Shanghai and Shenzhen, by what is unknown; of Beijing only how long it lasts."""
    row = panel_rows([FIRST, SECOND]).query("symbol == @OPEN")
    panel = pd.concat([row.assign(symbol=f"{600100 + n}.SH", st_status=np.where(row["trade_date"].eq(FIRST) & (n < 2) | (n < 1), "UNKNOWN", "FALSE")) for n in range(100)] + [row.assign(symbol="920001.BJ", st_status="UNKNOWN")], ignore_index=True)
    counts, said = program.states_not_known(panel)
    assert said == {"sessions with unknown states of more than 1 % of the A shares of Shanghai and Shenzhen": {"2025-06-05": {"risk warning": 2, "no bar and no halt on record": 0, "price limits": 0, "together": 2, "stocks": 100}},
                    "risk warnings of Beijing unknown": {"sessions": 2, "from": "2025-06-05", "to": "2025-06-06"}} and counts["risk warning"].tolist() == [2, 1]


def test_a_base_hands_on_the_stocks_whose_later_page_is_not_used(world, monkeypatch):
    def prices(folder, src, to):
        folder.add("panel", panel_rows([FIRST, SECOND]), to)
        folder.add("adjust_factors", None, to, not_joined={CHAIN: "the newer page has no level at the join"})
        row = {"symbol": [CHAIN, OPEN], "ex_date": [SECOND, FIRST], "treated": "unresolved", "reason": "the exchange published another previous close"}          # what left_by_the_panel gives
        folder.ex_days = pd.DataFrame(row).reindex(columns=program.later.EX_COLUMNS).astype(program.later.no_ex_days().dtypes.to_dict())
        folder.open = pd.DataFrame({"symbol": [QUIET], "ex_date": [FIRST], "why": SIZE}).reindex(columns=program.later.AGAIN_COLUMNS).astype(program.later.nothing_open().dtypes.to_dict())
        return FIRST

    monkeypatch.setattr(program, "base_prices", prices)
    for name in ("base_histories", "base_rests", "base_turnovers", "base_master"):
        monkeypatch.setattr(program, name, lambda folder, *a: None)
    monkeypatch.setattr(program, "finish", lambda folder, out, to, kind, **said: {"the evening's program refuses": None, "behind": {}, "seconds": 0, "peak memory in MB": 0})
    program.cmd_base(args_of(world, "base", to=str(SECOND.date()), pretended_end=str(END.date()), out=world.out / "base", forward=world.out))
    assert ex_days(world.out / "base")["treated"].to_dict() == {CHAIN: "unresolved", OPEN: "unresolved"} and asked_for(world.out / "base") == {program.later.NO_STEP: [OPEN, CHAIN], SIZE: [QUIET]}


def add_bars(folder) -> program.Folder:
    bars = pd.read_parquet(folder.raw.path("bars"))
    folder.add("bars", pd.concat([bars[bars["trade_date"] > END], bars.iloc[:1].assign(symbol=NEW, trade_date=SECOND)]), SECOND)
    return folder


def test_a_table_answers_for_what_came_before_its_reading_began():
    assert program.begun(pd.Series(["2026-12-26T00:10:00+00:00", "2026-12-25T15:50:00+00:00"])) == D("2026-12-25 23:50")
    assert program.end_of("2026-12-24 00:00:00") == D("2026-12-25") and program.in_china(D("2026-12-25 23:50")) == "2026-12-25T23:50:00+08:00"


def test_an_evening_says_when_each_reading_began_and_never_a_day_alone(world):
    """Prices count from the capture on, the distributions from the first question to the vendor, and shares from their last whole reading, whoever was asked in between."""
    _, first, _ = evening(world, FIRST, start(world))
    at = {name: one["fetched up to"] for name, one in json.loads((first / "more.json").read_text()).items()}
    assert set(at) == {*TABLES, "ex_days"} and all(a_time(x) is not None for x in at.values())
    assert {at[n] for n in ("panel", "bars", "master", "measured_turnover")} == {"2025-06-05T17:13:00+08:00"} and {at[n] for n in ("adjust_factors", "dividends", "ex_days")} == {"2025-06-06T00:00:00+08:00"}
    assert at["shares"] == json.loads((world.out / "base/more.json").read_text())["shares"]["fetched up to"] and rows(first, "shares").index.tolist() == [OPEN]


def test_the_clock_of_a_question_is_that_of_china():
    now = program.Network().now(FIRST)
    assert now.tzinfo is None and abs(now - pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None)) < pd.Timedelta(minutes=1)


def test_a_turnover_needs_two_sources_that_agree():
    good = {"volume": 1000.0, "low": 9.0, "high": 11.0, "amount_ref": 10000.0, "amount_min": 10000.0, "volume_ref": 1000.0, "volume_min": 1000.0}
    table = pd.DataFrame([good, good | {"amount_min": 10020.0}, good | {"volume_ref": 1002.0}, good | {"volume_min": 990.0}, good | {"amount_ref": 12000.0, "amount_min": 12000.0}, good | {"amount_min": np.nan}, good | {"amount_ref": 9109.1, "amount_min": 9100.0}])
    assert program.same_turnover(table).tolist() == [True, False, False, False, False, False, True]                                    # exactly a thousandth, and more in binary


def in_china_of(read: str, day: pd.Timestamp) -> str:
    """When a row was read, and no later than the end of ``day``."""
    return program.in_china(min(pd.Timestamp(read).tz_convert("Asia/Shanghai").tz_localize(None), day + pd.Timedelta(days=1)))


def test_a_day_of_holders_counts_once_something_was_entered_on_it():
    built = pd.DataFrame({"vendor_entry": [pd.Timestamp("2025-06-05 20:00"), pd.NaT], "retrieved_at": "2025-06-06T17:00:00+00:00", "trade_date": FIRST, "symbol": OPEN})
    asked = SESSIONS[(SESSIONS >= FIRST) & (SESSIONS <= SECOND)]
    assert program.unpublished("holders", built, asked[:1], FIRST) == [] and program.unpublished("holders", built, asked, SECOND) == [SECOND] and program.unpublished("margin", built, asked, SECOND) == []


def test_the_events_since_the_end_are_built_by_the_other_program(world, monkeypatch):
    folder, src = folder_of(world)
    src = program.replace(src, flows_from="2025-06-09")
    called, read = [], ORIGIN["retrieved_at"]

    def built(src, script, command, *args, allowed=(0,)):
        called.append((script, command, list(map(str, args))))
        work = Path(args[args.index("--out") + 1])
        for name in program.FLOWS:
            own = pd.read_parquet(world.data / f"u0/flows/v1/{name}.parquet")
            put(work / f"{name}.parquet", own.iloc[-3:].assign(retrieved_at=read))

    monkeypatch.setattr(program, "present", built)
    program.base_flows(folder, src, SECOND, 1)
    assert rows(folder.at, "block_trades")["trade_date"].tolist() == [FIRST, SECOND] and not (folder.at / "_flows").exists()
    assert {folder.more[n]["fetched up to"] for n in program.FLOWS} == {"2025-06-07T00:00:00+08:00"}           # the margin of a session is published on the next one
    assert {n: one.get("missing sessions") for n, one in folder.more.items()} == {"margin": None, "holders": [], **dict.fromkeys(("block_trades", "unusual", "institutions"), ["2025-06-05", "2025-06-06"])}      # one stock is too few
    assert folder.more["margin"]["checked whole"] == in_china_of(ORIGIN["retrieved_at"], SECOND)
    assert folder.said["holders"]["days_nobody_asked_for"] == ["2025-06-05", "2025-06-06", "2025-06-07", "2025-06-08"]
    assert called[0][:2] == ("u0_flow_tables.py", "build") and "--allow-quarantined" not in called[0][2]
    read = "2025-06-05T14:31:00+00:00"                                                                       # the last seventy days were read before the day of the base
    program.base_flows(folder, src, SECOND, 1)
    assert folder.more["margin"]["checked whole"] == "2025-06-05T22:31:00+08:00"


def test_the_minutes_come_from_one_collection_after_the_other(world, monkeypatch):
    folder, src = folder_of(world)
    folder.add("panel", panel_rows([FIRST, SECOND]), SECOND)
    src = program.replace(src, minutes=(("collection", "u0/a", "2025-06-05"), ("capture", "u0/live", None)))
    (world.data / "u0/live/one").mkdir(parents=True)
    called, lost = [], []

    def made(src, script, command, *args, allowed=(0,)):
        args = list(map(str, args))
        called.append({k: args[args.index(k) + 1] for k in ("--source", "--start", "--end", "--raw")})
        work, day = Path(args[args.index("--out") + 1]), D(args[args.index("--end") + 1])
        put(work / "intraday.parquet", pd.DataFrame({"symbol": [OPEN], "trade_date": day, "available_at": day + pd.Timedelta(hours=21), **ORIGIN, "twap": np.float32(1)}))
        put_json(work / "intraday_manifest.json", {"extra": {"range": {"missing": [d for d in lost if d == str(day.date())]}}})

    monkeypatch.setattr(program, "present", made)
    program.base_minutes(folder, src, SECOND, 1)
    assert [(c["--source"], c["--start"], c["--end"], Path(c["--raw"]).name) for c in called] == [("collection", "2025-06-05", "2025-06-05", "a"), ("capture", "2025-06-06", "2025-06-06", "one")]
    assert folder.more["intraday"]["fetched up to"] == "2025-06-07T00:00:00+08:00" and folder.said["intraday"]["new rows"] == 2
    lost.append("2025-06-06")
    program.base_minutes(folder, src, SECOND, 1)
    assert folder.more["intraday"]["fetched up to"] == "2025-06-06T00:00:00+08:00"


def test_figures_broken_over_a_line_end_are_taken_where_the_reading_used_them(monkeypatch):
    import u0_fundamentals_build as fundamentals

    readings = pd.DataFrame({"announcementId": [1, 2], "report_type": "annual", "symbol": [OPEN, CHAIN], "report_period": END, "ann_date": END, "available_at": END, "retrieved_at": "x", "document_url": "x", "revenue": [12.0, 99.0]})
    cells = {"1": {"revenue": {"printed": 12.0, "value": 12.34, "how": "after the dot"}}, "2": {"revenue": {"printed": 56.0, "value": None, "how": "left"}}}
    monkeypatch.setattr(fundamentals, "read_rests", lambda store, types, workers: list(cells.items()))
    columns = ["announcementId", "field", "printed", "value", "how", "symbol", "report_period", "ann_date", "available_at", "retrieved_at", "document_url", "source", "source_endpoint", "quality_status"]
    found = program.broken(readings, [Path("a"), Path("b")], 1, columns)
    assert found[["announcementId", "value", "quality_status"]].values.tolist() == [["1", 12.34, "OK"]]                     # two stores hold it once; the second reading used another number


@pytest.mark.parametrize("stores", [["empty", "whole"], ["left", "whole"], ["empty", "left"], ["empty"], []])
def test_a_store_without_a_broken_figure_changes_no_type(monkeypatch, recwarn, stores):
    import u0_fundamentals_build as fundamentals

    readings = pd.DataFrame({"announcementId": [1, 2], "report_type": "annual", "symbol": [OPEN, CHAIN], "report_period": END, "ann_date": END, "available_at": END, "retrieved_at": "x", "document_url": "x", "revenue": [12.0, 56.0]})
    held = {"empty": {}, "left": {"2": {"revenue": {"printed": 56.0, "value": None, "how": "left"}}}, "whole": {"1": {"revenue": {"printed": 12.0, "value": 12.34, "how": "after the dot"}}}}
    monkeypatch.setattr(fundamentals, "read_rests", lambda store, types, workers: list(held[store.name].items()))
    columns = ["announcementId", "field", "printed", "value", "how", "symbol", "report_period", "available_at", "quality_status"]
    found = program.broken(readings, [Path(s) for s in stores], 1, columns)
    assert dict(zip(found["announcementId"], found["quality_status"])) == ({"1": "OK"} if "whole" in stores else {}) | ({"2": "LEFT"} if "left" in stores else {})
    assert found.dtypes[["printed", "value"]].eq(float).all() and not [w for w in recwarn if issubclass(w.category, FutureWarning)]


# -- who is asked -------------------------------------------------------------------------------------------------

class Site:
    """Answers of a made-up host in turn, the last one for good: a status, a text, or an error of the connection."""

    def __init__(self, monkeypatch, *turns):
        from quantagent.data.ashare import http
        self.turns, self.urls, self.waits = list(turns), [], []
        monkeypatch.setattr(program.HttpClient, "_send", lambda client, method, url, *how: self.send(url))
        monkeypatch.setattr(http, "_PACER", SimpleNamespace(wait=lambda host: self.waits.append(http.HOST_MIN_INTERVAL[host]) or 0.0))
        monkeypatch.setattr(program.time, "sleep", lambda s: None)

    def send(self, url):
        self.urls.append(url)
        answer = self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(status_code=answer if isinstance(answer, int) else 200, text=answer if isinstance(answer, str) else "", encoding=None)


PAGE = 'var x={"total": 1, "data": [{"d": "2020-01-01", "f": "1.0"}]}'
STRANGE = [f"60{n:04d}.SH" for n in range(170)]


@pytest.mark.parametrize("turns, questions, read", [
    *(([code], 1, 0) for code in (401, 403, 429, 451, 456, 501, 555)), ([302], 2, 0), ([500], 2, 0),                                           # a refusal; an answer from elsewhere, or none, twice
    ([PAGE, 500, PAGE, 500, PAGE], 172, 170), ([PAGE, 403], 2, 1), (["please wait"], 2, 0), ([PAGE, "please wait", PAGE], 170, 169)])                  # one failure is made good; two pages of words in a row
def test_a_host_is_not_asked_any_more_after_a_refusal_or_two_failures_in_a_row(monkeypatch, turns, questions, read):
    site, vendor = Site(monkeypatch, *turns), program.Network()
    frame, none = vendor.pages("adjust_factors", STRANGE)
    assert (len(site.urls), len(frame)) == (questions, read) and len(none) == 170 - read and all(x.startswith("not read") for x in none.values())
    assert vendor.asked == {"finance.sina.com.cn": questions} and set(site.waits) == {1.0} and not vendor.client.follow_redirects and vendor.client.max_bytes == program.MAX_PAGE_BYTES


NO_ANSWER = requests.exceptions.ReadTimeout("Read timed out.")


def patience(monkeypatch, *turns) -> tuple[Site, list[float], list[float]]:
    """(the made-up host, how long each of its answers was waited for, the long pauses between the questions)."""
    site, waited, pauses = Site(monkeypatch, *turns), [], []
    monkeypatch.setattr(program.HttpClient, "_send", lambda client, method, url, *how: waited.append(client.timeout) or site.send(url))
    monkeypatch.setattr(program.time, "sleep", lambda s: pauses.append(s) if s >= 10 else None)
    return site, waited, pauses


@pytest.mark.parametrize("turns, questions", [([NO_ANSWER, NO_ANSWER, '{"result": null, "code": 9201}'], 3), ([NO_ANSWER], 3), ([NO_ANSWER, 403], 2), ([403], 1), ([500], 2), ([NO_ANSWER, 500], 2), ([500, NO_ANSWER], 3)])
def test_the_share_register_has_75_seconds_and_a_third_question_when_it_gives_no_answer(monkeypatch, turns, questions):
    """Only no answer at all earns the third question; a refusal ends the host at once, and a host that is given up is not asked again."""
    site, waited, pauses = patience(monkeypatch, *turns)
    vendor = program.Network()
    monkeypatch.setattr(program.share_capital, "normalise", lambda rows, read: pd.DataFrame(rows, columns=program.share_capital.COLUMNS))
    for _ in range(2 if len(turns) < 3 else 1):
        with pytest.raises(program.DatacenterError, match="is not asked any more") if len(turns) < 3 else nullcontext():
            assert vendor.shares([OPEN]).empty
    assert waited == [75.0] * questions and pauses == [30.0, 20.0][:questions - 1] and vendor.asked == {"datacenter-web.eastmoney.com": questions}


def test_the_other_hosts_keep_30_seconds_and_two_questions(monkeypatch):
    """Also after a question to the slow one, with the same client."""
    _, waited, pauses = patience(monkeypatch, NO_ANSWER)
    client = program.Careful({})
    for host in (program.DATACENTER, "finance.sina.com.cn"):
        assert not client.get(f"https://{host}/a").ok
    assert waited == [75.0] * 3 + [30] * 2 and pauses == [30.0, 20.0, 30.0]


def test_the_monthly_reading_is_as_patient(world, registers, monkeypatch):
    _, waited, _ = patience(monkeypatch, NO_ANSWER, NO_ANSWER, "{}")
    stored = program.share_capital.fetch_window

    def window(client, first, last):
        if not waited:
            assert client.get(f"https://{program.DATACENTER}/a").ok
        return stored(client, first, last)

    monkeypatch.setattr(program.share_capital, "fetch_window", window)
    code, said = monthly(world, only="shares")
    assert code == 0 and said["tables"]["shares"]["complete"] and waited == [75.0] * 3


def test_the_hosts_are_counted_by_their_names_and_one_ends_without_the_other(monkeypatch):
    site, vendor = Site(monkeypatch, 403), program.Network()
    vendor.pages("dividends", STRANGE)
    with pytest.raises(program.DatacenterError, match="HTTP 403"):
        vendor.shares([OPEN])
    with pytest.raises(program.DatacenterError, match="not asked any more"):
        vendor.shares([OPEN])
    assert vendor.asked == {"vip.stock.finance.sina.com.cn": 1, "datacenter-web.eastmoney.com": 1} and set(site.waits) == {1.0}


@pytest.fixture
def lines(monkeypatch, capsys):
    monkeypatch.setattr(program, "_TOLD", set())
    return lambda: [x for x in capsys.readouterr().out.splitlines() if x.startswith("REFUSED BY")]


@pytest.mark.parametrize("code", [401, 403, 429, 451, 456, 501, 555])
@pytest.mark.parametrize("host, ask", [
    ("finance.sina.com.cn", lambda v: v.pages("adjust_factors", STRANGE)), ("vip.stock.finance.sina.com.cn", lambda v: v.pages("dividends", STRANGE)), ("datacenter-web.eastmoney.com", lambda v: v.shares([OPEN])),
    ("www.swsresearch.com", lambda v: program.industry_sw.download(program.Careful({}, handshakes=program.HANDSHAKES), "history"))], ids=["factors", "dividends", "shares", "industries"])
def test_a_host_that_refuses_is_named_in_one_line(monkeypatch, lines, host, ask, code):
    Site(monkeypatch, code)
    vendor = program.Network()
    for _ in range(2):
        with suppress(program.DatacenterError, program.industry_sw.IndustrySourceError):
            ask(vendor)
    assert lines() == [f"REFUSED BY {host}: {code}"]


def test_a_host_that_only_fails_is_not_named(monkeypatch, lines):
    Site(monkeypatch, 500, PAGE)
    assert not program.Network().pages("adjust_factors", [OPEN])[1] and lines() == []
    for nothing in (500, 404, 302, "please wait", requests.exceptions.ConnectionError("HTTP 403")):
        Site(monkeypatch, nothing)
        program.Network().pages("adjust_factors", STRANGE[:3])
    assert lines() == []


@pytest.mark.parametrize("code, told", [(401, True), (403, True), (429, True), (451, True), (555, True), (404, False), (None, False)])
def test_the_second_source_of_bars_is_named_when_it_refuses(monkeypatch, tmp_path, lines, code, told):
    asked = []

    class No(Exception):
        status_code = code

    def get(symbol, **how):
        asked.append(symbol)
        raise No("429 is no code here, 300429.SZ")

    (tmp_path / "u0/bars").mkdir(parents=True)
    monkeypatch.setattr(program, "DATA", tmp_path)
    real = program.TickFlowSource
    monkeypatch.setattr(program, "TickFlowSource", lambda max_retries: real(client=SimpleNamespace(klines=SimpleNamespace(get=get), base_url="https://api.tickflow.org")))
    monkeypatch.setattr(program.time, "sleep", lambda s: None)
    monkeypatch.setattr(program.extend, "quota_owner_running", lambda: None)
    monkeypatch.setattr(program.extend, "in_reserved_window", lambda now: False)
    program.Network().bars([OPEN, QUIET], FIRST)
    assert lines() == ([f"REFUSED BY api.tickflow.org: {code}"] if told else []) and len(asked) == (1 if told else 2)


@pytest.mark.parametrize("script, message, line", [
    ("u0_flow_tables.py", "margin 2027-01-04: RPT (TRADE_DATE='2027-01-04') page 1: PERMANENT HTTP 456", "REFUSED BY datacenter-web.eastmoney.com: 456"),
    ("u0_flow_tables.py", "stopped after 1 failures in a row, the last one: page 3: TRANSIENT HTTP 555", "REFUSED BY datacenter-web.eastmoney.com: 555"),
    ("u0_minute_bars.py", "600429.SH HTTP 501", "REFUSED BY web.ifzq.gtimg.cn: 501"), ("u0_minute_bars.py", "https://host.invalid/a/b: HTTP 403; stopped", "REFUSED BY host.invalid: 403"),
    ("u0_flow_tables.py", "REFUSED BY query.sse.com.cn: 403", "REFUSED BY query.sse.com.cn: 403"), ("u0_flow_tables.py", "margin: 429 rows, HTTP 500, HTTP 4031", None)])
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@pytest.mark.parametrize("ends", [0, 4, 9])
def test_a_refusal_inside_the_other_program_is_passed_on_with_its_message(tmp_path, monkeypatch, capsys, script, message, line, stream, ends):
    """Whatever its exit code, on either stream, twice said and told once."""
    monkeypatch.setattr(program, "_TOLD", set())
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / script).write_text(f"import sys\nfor _ in range(2): print({message!r}, file=sys.{stream}, flush=True)\nprint('last', file=sys.{stream})\nsys.exit({ends})")
    with pytest.raises(Refused) if ends == 9 else nullcontext():
        program.present(SimpleNamespace(present=tmp_path), script, "evening", allowed=(0, 4))
    said = capsys.readouterr()
    assert [x for x in said.out.splitlines() if x.startswith("REFUSED BY")] == ([line] if line else [])
    assert [x for x in getattr(said, {"stdout": "out", "stderr": "err"}[stream]).splitlines() if not x.startswith("REFUSED BY")] == ([] if message == line else [message] * 2) + ["last"]


@pytest.mark.parametrize("end", [0, 2, KeyboardInterrupt])
def test_the_line_stands_there_however_the_command_ends(world, monkeypatch, capsys, end):
    def run(args):
        program.refused_by("host.invalid", 403)
        if end == 0:
            return 0
        raise Refused("no") if end == 2 else end

    monkeypatch.setattr(program, "cmd_base", run)
    for _ in range(2):                                                                                                  # a second run tells it again
        with pytest.raises(KeyboardInterrupt) if end is KeyboardInterrupt else nullcontext():
            assert program.main(["base", "--to", "2025-06-05", "--data", str(world.data), "--out", str(world.out / "x")]) == end
        assert capsys.readouterr().out.splitlines() == ["REFUSED BY host.invalid: 403"]


def test_a_handshake_that_fails_is_tried_again_only_where_that_is_known(monkeypatch):
    site = Site(monkeypatch, requests.exceptions.SSLError("incomplete chain"))
    for handshakes, questions in ((2, 2), (program.HANDSHAKES, 8)):
        site.urls.clear()
        assert not program.Careful({}, handshakes=handshakes).get("https://host.invalid/a").ok and len(site.urls) == questions
    site.turns, site.urls = [500], []
    assert not program.Careful({}, handshakes=program.HANDSHAKES).get("https://host.invalid/a").ok and len(site.urls) == 2                 # any other failure ends the host there too


def test_the_network_counts_its_questions_and_names_a_page_that_was_not_read(monkeypatch):
    vendor = program.Network()
    answers = {CHAIN: SimpleNamespace(rows=1, frame=VENDOR_FACTORS.iloc[:1], retry_class="OK", metadata={"total_declared": 1}), OPEN: SimpleNamespace(rows=0, retry_class="EMPTY", error=None, metadata=None), QUIET: SimpleNamespace(rows=0, retry_class="BLOCKED", error="HTTP 456", metadata=None),
               HALT: SimpleNamespace(rows=1, frame=VENDOR_FACTORS.iloc[:1], retry_class="OK", metadata={"total_declared": 3})}
    vendor.sina = SimpleNamespace(adjust_factors=answers.get)
    frame, none = vendor.pages("adjust_factors", [CHAIN, OPEN, QUIET, HALT])
    assert len(frame) == 1 and none == {OPEN: "an empty page", QUIET: "not read: HTTP 456", HALT: "not read: 1 of the 3 rows that the page declares"}
    asked = []
    monkeypatch.setattr(program, "fetch_rows", lambda client, report, fields, where, sort, empty_ok: asked.append(where) or [])
    monkeypatch.setattr(program.share_capital, "normalise", lambda found, read: pd.DataFrame(columns=program.share_capital.COLUMNS))
    vendor.shares([f"{600000 + n}.SH" for n in range(51)])
    assert len(asked) == 2 and '"600050.SH"' in asked[1]


# -- once a month -------------------------------------------------------------------------------------------------

@pytest.fixture()
def registers(world, monkeypatch):
    """The two registers as a made-up vendor holds them. ``shares``: the entries; ``history``: Shenwan's list; ``fails``: windows that fail so many times."""
    import types
    held = types.SimpleNamespace(shares=pd.read_parquet(world.later / "shares.parquet"), history=pd.DataFrame({"code": ["600001", "600001", "600002"], "inclusion": [D("2020-01-01"), D("2025-06-01"), D("2020-01-01")], "industry_code": "110000", "updated": D("2025-06-02")}), fails={}, asked=[])
    (world.later / "_raw").mkdir()
    (world.later / "_raw" / program.industry_sw.FILES["history"]).write_bytes(held.history.to_json(date_format="iso").encode())

    def window(client, first, last):
        held.asked.append(first)
        if held.fails.get(first, 0):
            held.fails[first] -= 1
            raise program.DatacenterError("TRANSIENT timeout")
        return held.shares[held.shares["effective_date"].between(first, last)]

    def parse(content):
        frame = pd.read_json(__import__("io").StringIO(content.decode()), dtype={"code": str, "industry_code": str})
        return frame.assign(inclusion=pd.to_datetime(frame["inclusion"]).dt.tz_localize(None).astype("datetime64[ns]"), updated=pd.to_datetime(frame["updated"]).dt.tz_localize(None).astype("datetime64[ns]"))

    monkeypatch.setattr(program.share_capital, "fetch_window", window)
    monkeypatch.setattr(program.industry_sw, "download", lambda client, what: held.asked.append(what) or (held.history.to_json(date_format="iso").encode(), "2025-06-20T14:10:00+00:00"))
    monkeypatch.setattr(program.industry_sw, "parse_history", parse)
    monkeypatch.setattr(program.industry_sw, "parse_level1", lambda content: {"110000": "i"})
    monkeypatch.setattr(program.time, "sleep", lambda s: None)
    return held


def monthly(world, name="2025-06-20", **more) -> tuple[int, dict]:
    out = world.data / "u0/hybrid_evening/monthly" / name
    code = program.cmd_monthly(args_of(world, "monthly", **{"out": out, "until": "2025-06-20", "only": None, "allow_network": True} | more))
    return code, json.loads((out / "manifest.json").read_text())


def test_both_registers_are_read_whole_once_a_month(world, registers):
    registers.fails = {"1984-01-01": 1}
    code, said = monthly(world)
    place = world.data / "u0/hybrid_evening/monthly/2025-06-20"
    assert code == 0 and len(pd.read_parquet(place / "shares/share_capital.parquet")) == 7 and said["tables"]["shares"]["complete"] and said["tables"]["industry"]["questions"] == 3
    assert registers.asked.count("1984-01-01") == 2 and registers.asked.count("2024-01-01") == 1 and "2025-01-01" not in registers.asked                         # the last part holds two years
    assert pd.read_parquet(place / "industry/industry_sw.parquet")["symbol"].tolist()[:1] == [OPEN] and len(list((place / "industry/_raw").iterdir())) == 3
    src = program.Sources.newest(world.data, forward=world.out, reports=world.out, lists=world.out, delistings=world.out)                                       # the evenings take it from now on
    assert src.shares == place / "shares/share_capital.parquet" and src.industry == place / "industry/industry_sw.parquet"


def test_a_whole_reading_names_the_stocks_of_the_source_that_its_table_lacks(world, registers):
    """Shenwan's raw list against the intervals made from it: no list of ours has the stock, its row may not be used yet, or nobody can name its industry. Other kinds of codes are not looked at."""
    def row(code, inclusion="2020-01-01", industry="110000", updated="2020-01-01"):
        return {"code": code, "inclusion": D(inclusion), "industry_code": industry, "updated": D(updated)}
    registers.history = pd.concat([registers.history, pd.DataFrame([row("301777"), row("000001", "2025-06-15", updated="2025-09-01"), row("000002", industry="999999"), row("900957"), row("833171"), row("600009", "2025-06-01", updated="2025-06-20 16:00:00"),
                                                                     row("301778", "2025-06-15", industry="999999", updated="2025-09-01"), row("301609", "2025-06-15", industry="999999", updated="2025-09-01"),                # several reasons: the first counts
                                                                     row("600002", "2025-06-01", industry="999999", updated="2025-06-02")])], ignore_index=True)
    registers.shares = pd.concat([registers.shares, share_rows(("688001.SH", "2024-05-01", np.nan), ("688002.SH", "2024-05-01", 1e8), ("920001.BJ", "2024-05-01", np.nan)),
                                  share_rows(("688003.SH", "2024-05-01", 1e8)).assign(listed_a_shares=np.nan), share_rows(("688004.SH", "2024-05-01", 1e8)).assign(available_at=D("2025-06-21"))], ignore_index=True)
    registers.shares = registers.shares[registers.shares["symbol"].ne(HALT)]
    put(world.later / "shares.parquet", registers.shares)                                             # the reading before had none of it either
    code, said = monthly(world)
    assert code == 0 and said["tables"]["industry"][program.NOT_TAKEN] == {"not in the lists of stocks that the table is matched with": ["301777", "301778"], "no row that may be used yet": ["000001", "301609", "600009"],
                                                                                  "an industry code that the code tables do not know": ["000002", "600002"]}          # the second had an industry until it moved to that code
    assert said["tables"]["shares"][program.NOT_TAKEN] == {"no total that may be used yet": ["688001.SH", "688004.SH"], "no listed A shares that may be used yet": ["688001.SH", "688003.SH", "688004.SH"], "in our lists and not in the answer at all": [HALT]}


def test_a_register_with_holes_is_not_written(world, registers):
    registers.shares = registers.shares[~registers.shares["effective_date"].eq(FIRST)]                                              # one entry of the last weeks is gone, in both readings
    put(world.later / "shares.parquet", pd.concat([pd.read_parquet(world.later / "shares.parquet"), share_rows(*((f"A2519{n}.BJ", "2025-06-10", 1e8) for n in range(5)))]))              # and five that only applied for a listing: no stocks
    registers.history = registers.history.iloc[:1]
    before = program.industry_sw.parse_history
    program.industry_sw.parse_history = lambda content: pd.concat([before(content)] + [before(content).iloc[:1].assign(code=f"00000{i}", inclusion=D("2015-01-01")) for i in range(4)] if b"600002" in content else [before(content)])
    code, said = monthly(world)
    assert said["tables"]["shares"]["complete"] and said["tables"]["shares"]["the source no longer has"] == ["600001.SH 2025-06-05"] and registers.asked.count("2024-01-01") == 2
    assert code == 4 and said["tables"]["industry"]["why not"] == "1 rows, before there were 7" and said["tables"]["industry"]["the source no longer has"] == ["600001 2025-06-01"]
    assert not (world.data / "u0/hybrid_evening/monthly/2025-06-20/industry").exists()
    registers.fails = {"2003-01-01": 2}
    code, said = monthly(world, "2025-06-21", only="shares")
    assert code == 4 and said["tables"] == {"shares": said["tables"]["shares"]} and said["tables"]["shares"]["why not"].startswith("not read: ") and not (world.data / "u0/hybrid_evening/monthly/2025-06-21/shares").exists()


def test_a_monthly_reading_needs_the_network_and_the_decision(world, registers, tmp_path, monkeypatch):
    monkeypatch.setattr(program, "DECISION", put_json(tmp_path / "undecided.json", {"decision": None}))
    for given, why in (({"until": None}, "owner has not decided"), ({"until": "2025-09-01"}, "owner has not decided"), ({"allow_network": False}, "--allow-network")):
        with pytest.raises(Refused, match=why):
            monthly(world, **given)
    assert registers.asked == []


def test_only_a_finished_monthly_reading_counts_and_of_two_the_newer(world):
    u0 = world.data / "u0"
    study = put(u0 / "pit_2025-06-01_f/shares/share_capital.parquet", share_rows((OPEN, "2020-01-01", 1.0)))
    place = u0 / "hybrid_evening/monthly"
    for name, finished in ((".2025-06-30.x1y2", True), ("2025-07-02", False), ("2025-05-20", True), ("2025-06-20", True)):
        put(place / name / "shares/share_capital.parquet", share_rows((OPEN, "2020-01-01", 1.0)))
        _ = finished and put_json(place / name / "manifest.json", {})
    def newest():
        return program.Sources.newest(world.data, **dict.fromkeys(("forward", "industry", "reports", "lists", "delistings"), world.out)).shares
    assert newest() == place / "2025-06-20/shares/share_capital.parquet"
    for name in ("2025-06-20", "2025-05-20"):
        (place / name / "manifest.json").unlink()
    assert newest() == study


def test_an_evening_takes_the_newest_whole_reading_and_its_time(world):
    """A reading made since the last evening gives its entries, also one that the register has corrected: the older version is no longer named, and its file stays as it was."""
    _, first, _ = evening(world, FIRST, start(world))
    touched = hash_file(first / "shares.parquet")
    whole = pd.concat([pd.read_parquet(world.later / "shares.parquet"), share_rows((CHAIN, "2025-06-06", 1e8))], ignore_index=True)
    whole = whole.assign(total_shares=whole["total_shares"].mask(whole["symbol"].eq(OPEN) & whole["effective_date"].eq(FIRST), 2.5e8), retrieved_at="2025-07-02T01:02:03+00:00")
    put(world.later / "whole.parquet", whole), put(world.later / "shares.parquet", whole)
    _, second, said = evening(world, SECOND, first)
    more = json.loads((second / "more.json").read_text())["shares"]
    held = pd.concat([pd.read_parquet(f["path"]) for f in more["files"]])
    assert more["fetched up to"] == "2025-07-02T09:02:03+08:00" and not held.duplicated(["symbol", "effective_date"]).any()
    assert sorted(held["symbol"]) == [NEW, OPEN, CHAIN] and held.set_index("symbol").loc[OPEN, "total_shares"] == 2.5e8 and said["tables"]["shares"]["changed by the source since"] == 1
    assert said["files of earlier evenings that this one replaces"] == {"shares": [str(first / "shares.parquet")]} and hash_file(first / "shares.parquet") == touched and said["the evening's program refuses"] is None


def test_the_other_rows_of_a_replaced_file_stay(world):
    folder, _ = folder_of(world)
    older = [{"path": str(put(world.out / f"{n}.parquet", share_rows(*given))), "sha256": "x"} for n, given in enumerate([((OPEN, "2025-06-05", 1e8), (CHAIN, "2025-06-05", 1e8)), ((HALT, "2025-06-06", 1e8),)])]
    kept = folder.without_rows("shares", older, pd.DataFrame({"symbol": [OPEN], "effective_date": [FIRST]}))
    assert pd.read_parquet(kept[0]["path"])["symbol"].tolist() == [CHAIN] and kept[1] == older[1] and folder.replaced == {"shares": [older[0]["path"]]}
    assert folder.without_rows("shares", older, pd.DataFrame({"symbol": [], "effective_date": []})) == older


def test_a_stock_without_a_vendor_has_its_step_from_its_notices(monkeypatch):
    name = "689009.SH"
    monkeypatch.setattr(program, "END", D("2025-05-30"))                                            # what its notices say of the study's own days stays out of them
    rows = pd.DataFrame({"symbol": [name] * 2, "ex_date": [D("2024-05-24"), FIRST], "cash_dividend_per_share": 0.5, "reference_cash_per_share": 0.5})
    monkeypatch.setattr(notice_distributions, "load_notice_distributions", lambda: (rows, pd.Series({name: "2025-07-01T00:00:00+00:00"})))
    monkeypatch.setattr(notice_distributions, "factor_pages", lambda given, searched, closes: pd.DataFrame({"symbol": name, "effective_date": given["ex_date"], "hfq_factor": 10 / 9.5, "retrieved_at": "x"}))
    past = program.as_bars(pl.from_pandas(panel_rows([END]).assign(available_at="x")[program.BARS].assign(symbol=name)))
    steps = program.notices_tonight({name: "an empty page"}, past, END, FIRST)
    assert steps[["symbol", "effective_date", "step", "source"]].values.tolist() == [[name, FIRST, 10 / 9.5, "company notices"]]
    assert not len(program.notices_tonight({OPEN: "an empty page"}, past, END, FIRST))
    monkeypatch.setattr(program, "END", D("2025-08-29"))
    assert not len(program.notices_tonight({name: "an empty page"}, past, END, FIRST))


def test_without_a_closing_capture_the_chain_ends_and_the_refusal_says_what_goes_on(world, monkeypatch):
    import u0_eod_snapshot as captures

    monkeypatch.setattr(captures, "_root", lambda: world.out / "none")
    with pytest.raises(Refused, match=r"no closing capture of 2025-06-05 .*the chain of evenings ends before it\. Only a new `base --to`"):
        program.capture_files(SimpleNamespace(capture=None), FIRST)


def test_the_volumes_of_a_capture_are_counted_as_the_last_reconciled_one():
    def with_ledger(entries, damaged=0):
        return SimpleNamespace(_ledger=lambda: (entries, damaged))

    good = [{"passed": True, "convention": {"STAR": "a"}}, {"passed": True, "convention": {"STAR": "b"}}, {"passed": False, "convention": {"STAR": "c"}}, {"passed": True}]
    assert program.hours_counted(with_ledger(good)) == {"STAR": "b"}
    for entries, damaged in (([], 0), (good, 1)):
        with pytest.raises(Refused, match="no reconciled capture"):
            program.hours_counted(with_ledger(entries, damaged))


def test_the_command_line_says_why_it_refuses(world, capsys):
    assert program.main(["base", "--to", "2025-09-01", "--pretended-end", "2025-06-04", "--data", str(world.data), "--out", str(world.out / "x")]) == 2
    assert "days of the study only" in capsys.readouterr().err
    assert program.main(["base", "--to", "2025-06-07", "--pretended-end", "2025-06-04", "--data", str(world.data), "--out", str(world.out / "x")]) == 2


def test_the_evening_knows_every_word_that_these_tables_hold(world):
    """``hybrid_evening_tables.strangers`` stops an evening at a word that nobody has looked at. A stand-in, a step on the exchange's day instead of the vendor's and a row of the share register without a number are words
    that this program writes, and none of them stops it."""
    from quantagent.research.hybrid_evening_tables import Raw, read_more, strangers

    def asked(out: Path, day: pd.Timestamp) -> set[str]:
        more = json.loads((out / "more.json").read_text())
        more = {name: more[name] for name in ("panel", "bars", "adjust_factors", "dividends", "master", "shares", "industry", "ex_days")}                 # what the command makes itself; the filings of this market lack columns
        strangers(Raw(world.data, world.data / "u0/flows/v1", world.data / "u0/pit/trading_calendar.parquet", {}, read_more(more), END), day)
        return {word for f in more["adjust_factors"]["files"] for word in pd.read_parquet(f["path"], columns=["quality_status"])["quality_status"]}

    _, first, _ = evening(world, FIRST, start(world), withhold=["2025-06-05"])
    assert asked(first, FIRST) == {"STAND_IN"}
    _, second, _ = evening(world, SECOND, first, withhold=["2025-06-05"])
    assert "STAND_IN" in asked(second, SECOND)
    for name, word in (("adjust_factors", "VENDOR_DATE 2025-06-04"), ("shares", "UNUSABLE")):
        path = Path(json.loads((second / "more.json").read_text())[name]["files"][0]["path"])
        was = pd.read_parquet(path)
        for said, fine in ((word, True), (f"{word} or so", False)):
            was.assign(quality_status=said).to_parquet(path, index=False)
            with nullcontext() if fine else pytest.raises(Refused, match=f"{name}: .* rows with another quality_status"):
                asked(second, SECOND)
        was.to_parquet(path, index=False)
