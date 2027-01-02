"""scripts/hybrid_tonight.py with the called programs themselves, whose vendors alone are stand-ins: what they end with, and where they read and write."""
from __future__ import annotations

import json
import re
import subprocess
import sys

import pandas as pd
import pytest

pytest.importorskip("torch")

from hybrid_tonight_world import LIST_DAY, REPO, tonight, world  # noqa: E402, F401

#: The two exchanges answer as vendor.json says, one answer for each question.
EXCHANGES = r'''
import pandas as pd
def _answers(exchange, rows):
    def ask(symbol):
        path = WORLD / "vendor.json"
        said = json.loads(path.read_text())
        answer = said[exchange].pop(0) if said[exchange] else "rows"
        said["asked"].append(exchange)
        path.write_text(json.dumps(said))
        below = requests.packages.urllib3.exceptions
        if answer == "cut":
            raise requests.exceptions.ConnectionError(below.ProtocolError("Connection aborted.", ConnectionResetError(104, "reset")))
        if answer == "closed":
            raise requests.exceptions.ConnectionError(below.MaxRetryError(None, "/", "refused"))
        if answer == "words":
            raise ValueError("Excel file format cannot be determined, you must specify an engine manually.")
        return pd.DataFrame(rows)
    return ask
sys.modules["akshare"] = types.SimpleNamespace(stock_info_sh_delist=_answers("sh", {"公司代码": ["600001"], "暂停上市日期": "2020-01-02"}), stock_info_sz_delist=_answers("sz", {"证券代码": ["000003"], "终止上市日期": "2020-01-02"}))
_now = lambda: china_hour().astimezone(_dt.timezone.utc).isoformat()
'''


def asked(world) -> int:
    return json.loads((world.work / f"counts/{LIST_DAY}.json").read_text())["www.szse.cn"]


@pytest.mark.parametrize("sh, sz, hours, real, counted", [
    ([], [], ["16:31"], 1, 1),
    ([], ["cut", "cut", "cut"], ["16:31", "17:01"], 4, 4),
    ([], ["words"], ["16:31", "07:30"], 2, 2),
    (["closed"], [], ["16:31", "17:01"], 1, 2),                     # a program that stops at the first exchange has not asked the second one; that is counted all the same
    (["cut", "cut", "cut"], [], ["16:31", "17:01"], 1, 2)])
@pytest.mark.parametrize("stored", [False, True])
def test_what_the_register_program_itself_makes_of_an_exchange_that_gives_nothing(world, sh, sz, hours, real, counted, stored):
    """One that is stored already makes the difference whether it can say half of it. However it ends, the evening goes on, and no question is missing from the count."""
    world.real("u0_pit_intervals", EXCHANGES)
    world.write(world.at / "vendor.json", {"sh": [], "sz": [], "asked": []})
    world.write(world.work / "times.json", {step: {"2026-12-31": 60} for step in ("day", "inputs", "ask", "list", "again")})
    world.plan(minutes=[{"minutes": 0}], capture=[{"minutes": 1}])
    if stored:
        world.clock("2027-01-06T18:00:00+08:00")
        subprocess.run([sys.executable, str(world.at / "checkout/scripts/u0_pit_intervals.py"), "delistings", "--allow-network", "--out-dir", str(world.data / "u0/pit/delisting_fresh")], check=True, capture_output=True)
        world.clock("2027-01-07T16:30:00+08:00")
    world.write(world.at / "vendor.json", {"sh": sh, "sz": sz, "asked": []})
    assert world.run() == 0 and world.status["state"] == "listed"
    log = (world.work / f"{LIST_DAY}/logs/register.log").read_text()
    assert [line[14:19] for line in log.splitlines() if line.startswith("== ")] == hours
    questions = json.loads((world.at / "vendor.json").read_text())["asked"].count("sz")
    assert real <= questions <= counted == asked(world)


CAPTURE = r'''
class _Hour(_dt.datetime):
    now = classmethod(lambda cls, tz=None: china_hour())
dt = types.SimpleNamespace(**{**vars(_dt), "datetime": _Hour})
_stocks = json.loads((WORLD / "stocks.json").read_text())
expected_universe = lambda session, sessions: (_stocks, None, None, {"instrument_list_same_day": True, "unplaceable": [], "instrument_list_unreadable": []}, [])
status_evidence, load_history = lambda session, previous: None, lambda root: None
class _Said(dict):
    __missing__ = lambda self, name: []
eod.TencentEodSource = lambda: types.SimpleNamespace(capture=lambda expected: ([], [], []))
eod.build_snapshot = lambda parts, session, **how: types.SimpleNamespace(bars=pd.DataFrame({"symbol": _stocks, "trade_date": session, **dict.fromkeys(("low", "high", "close", "volume", "amount"), 1.0)}), evidence=pd.DataFrame({"symbol": _stocks, "quality_status": "OK"}), report=_Said())
'''
MINUTES = r'''
class HttpClient:
    def get_json(self, url, params):
        return types.SimpleNamespace(payload={"data": {params["code"]: {"data": [1]}}}, retrieved_at=china_hour().astimezone(_dt.timezone.utc).isoformat(), error=None)
time.strftime = lambda form: china_hour().strftime(form)
minute_bars.live_bars = lambda data: data
minute_bars.stock_days = lambda bars: [pd.DataFrame({"trade_date": pd.bdate_range("2026-12-20", "2027-01-08")})]
minute_bars.compare = lambda rows, daily: "OK"
'''
FLOWS = r'''
def evening(names, sessions, day, out, raw, vendor):
    now, tables = china_hour(), {name: {"settled": True} for name in names}
    folder = out / f"{now:%Y-%m-%d}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{day.date()}_status_{now:%H%M%S}.json").write_text(json.dumps({"retrieved_at": now.isoformat(), "tables": tables, "measured by": (raw / "mark").read_text()}))
    return 0
'''
DAY = r'''
def cmd_day(args, vendor=None):
    import u0_eod_snapshot as captures
    day, raw = pd.Timestamp(args.day), raw_tables(args)
    src = Sources.newest(raw.data, present=args.present, forward=args.on)
    with (DATA / "u0/bars/tickflow_quota.lock").open("a"):
        assert len(captures.load_published(day)[0]) == 60 and captures.U0 == extend.U0
    with new_folder(args.out) as work:
        present(src, "u0_flow_tables.py", "evening", "--allow-network", "--day", day.date(), "--out", raw.data / "u0/flows/evenings", "--calendar", raw.calendar, *reason(raw, day), allowed=(0, 4))
        (work / "more.json").write_text("{}")
        (work / "manifest.json").write_text(json.dumps({"kind": "day", "day": args.day, "made at": china_hour().isoformat(), "the next evening can stand on it": True}))
    return 0
'''


def files_of(folder) -> set[str]:
    return {str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file() and "__pycache__" not in path.parts}


def test_an_evening_from_a_checkout_that_holds_no_data(world):
    """As the first rehearsal with the real programs, whose register of delistings went below the checkout that it was called from. The vendors are stand-ins, and so is what is computed; arguments, folders and locks are
    the programs' own. Nothing may stand below the checkout afterwards, and each step has to find what the one before has written."""
    for name, graft in (("u0_eod_snapshot", CAPTURE), ("u0_minute_bars", MINUTES), ("u0_pit_intervals", EXCHANGES), ("u0_flow_tables", FLOWS), ("hybrid_later_tables", DAY)):
        world.real(name, graft)
    world.write(world.at / "vendor.json", {"sh": [], "sz": [], "asked": []})
    u0 = world.data / "u0"
    for path in u0.glob("eod_snapshots/published/*/daily_bars.parquet"):
        pd.DataFrame({"symbol": world.stocks, "trade_date": pd.Timestamp(path.parent.name), **dict.fromkeys(("low", "high", "close", "volume", "amount"), 1.0)}).to_parquet(path)
    for name in ("flows/_raw_present", "bars", "fundamentals/fwd_1/tables"):
        (u0 / name).mkdir(parents=True)
    (u0 / "flows/_raw_present/mark").write_text("the stored answers")
    for name in ("pit_2026-12-25/shares/share_capital.parquet", "pit_2026-12-25/industry/industry_sw.parquet", "pit/_st_forward/instrument_snapshots/instruments_20270106.parquet"):
        world.write(u0 / name, {})
    before = files_of(world.at / "checkout")
    assert world.run() == 0 and world.status["state"] == "listed" and world.status["data"] == str(world.data)
    assert files_of(world.at / "checkout") == before
    assert {path.relative_to(world.at / "checkout/runtime").as_posix() for path in (world.at / "checkout/runtime").rglob("*")} <= {"data", "data/u0", "data/u0/pit"}         # u0_pit_intervals.py makes its default folder, runtime/data/u0/pit, wherever it is told to write; it stays empty
    assert world.steps == ["inputs", "ask", "list", "list"]                   # the only stand-ins of the evening
    assert [json.loads(path.read_text())["measured by"] for path in u0.glob("flows/evenings/*/*.json")] == ["the stored answers"] * 2
    for step in ("capture", "minutes", "register", "flows", "day"):
        assert f"(data: {world.data})" in (world.work / f"{LIST_DAY}/logs/{step}.log").read_text()


@pytest.mark.parametrize("which", ["hybrid_evening.py", "u0_flow_tables.py"])
def test_a_folder_that_a_program_cannot_be_told(world, which):
    """Both take a part from a place of their own. Said once, after the closing prices, and before anybody else is asked."""
    (world.at / "elsewhere").mkdir()
    if which == "hybrid_evening.py":
        world.monkeypatch.setattr(tonight, "REGISTERED", world.at / "elsewhere")
    else:
        (world.at / "checkout/.git").unlink()
        (world.at / "checkout/runtime/data").mkdir(parents=True)
    assert world.run() == 4 and world.steps == ["capture"] and world.status["state"] == "stopped"
    assert world.status["why"][0]["en"].startswith(f"{which} always reads /") and world.status["data"] == str(world.data)


def test_where_the_evening_program_reads_stands_in_two_places():
    """That one cannot be told: this command has to know it."""
    assert re.findall(r'^DATA = Path\("(.+)"\)$', (REPO / "scripts/alpha_c33.py").read_text(), re.M) == ["/home/shanhefu/QuantAgent/runtime/data"]
    assert str(tonight.lists.RUNTIME / "data") == "/home/shanhefu/QuantAgent/runtime/data" and "first.DATA" in (REPO / "scripts/hybrid_evening.py").read_text()


def test_every_program_that_is_called_is_told(tmp_path):
    for program in set(re.findall(r'"(\w+\.py)"', (REPO / "scripts/hybrid_tonight.py").read_text())):
        assert tonight.told_where(program, tmp_path)[1]["QUANTAGENT_DATA_ROOT"] == str(tmp_path)
