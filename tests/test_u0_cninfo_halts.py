"""cninfo's daily list replayed into Shenzhen's halted set; every answer here is made up, nothing is fetched."""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from quantagent.data.ashare import cninfo_halts as halts
from quantagent.data.ashare import eod_reconcile as rec
from quantagent.data.ashare.http import FetchOutcome

REPO = Path(__file__).resolve().parents[1]
SESSIONS = [d for d in pd.bdate_range("2026-04-01", "2027-01-08")]
GROUPS = {"0": "szSRTbTrade0111", "3": "szSRTbTrade0111", "6": "shSRTbTrade0111", "9": "bjSRTbTrade0111", "1": "szSRTbTrade0111", "2": "szSRTbTrade0111"}


def ms(text: str | None) -> int | None:
    return None if text is None else int(dt.datetime.fromisoformat(text).replace(tzinfo=halts.CST).timestamp() * 1000)


def row(code: str, start: str | None = None, end: str | None = None, label: str | None = "停牌", lst: str = "halt") -> dict:
    return {"obSeccode0111": code, "f001d0111": ms(start), "f002d0111": ms(end), "f004v0111": label,
            "f005v0111": "重大事项", "f006v0111": "A股", "obRectime0111": None, "obModtime0111": None, "lst": lst}


FUND = row("159501", "2027-01-04 09:30", "2027-01-04 10:30", "停牌1小时")


def answer(day: str, *rows: dict, fill: bool = True, **other) -> bytes:
    """One day's answer. ``fill`` adds a Shenzhen fund row, as every real answer has one."""
    groups: dict = {}
    for item in [*rows, *([FUND] if fill else [])]:
        item = dict(item)
        key = {"halt": "suspensionTbTrades", "resume": "resumptionTbTrades", "keep": "keepSuspensionTbTrades"}[item.pop("lst")]
        groups.setdefault(GROUPS[item["obSeccode0111"][0]], {}).setdefault(key, []).append(item)
    return json.dumps({"date": day, "error": None, **groups, **other}, ensure_ascii=False).encode()


def after_close(day: str, hours: int = 0) -> str:
    return (dt.datetime.fromisoformat(f"{day}T09:00:00+00:00") + dt.timedelta(hours=hours)).isoformat()


def held(rows_by_day: dict[str, list[dict]], exchange: str = "SZSE", traded=()) -> list[tuple]:
    events, single, pauses = [], [], []
    for day, rows in rows_by_day.items():
        more, one, seen = halts.events_of(halts.rows_of(halts.classify(answer(day, *rows), day)[1]), exchange)
        events, single, pauses = events + more, single + one, pauses + seen
    return halts.intervals(events, single, pauses + list(traded))[0]


def on(spans: list[tuple], day: str) -> set[str]:
    return halts.halted_on(spans, day)


def test_a_halt_runs_from_its_first_day_to_the_day_before_its_resumption() -> None:
    spans = held({"2026-07-01": [row("000001", "2026-07-01 09:30", label="停牌")],
                  "2026-07-06": [row("000001", None, "2026-07-06 09:30", "取消停牌", "resume")]})
    assert [bool(on(spans, f"2026-07-0{n}")) for n in (1, 2, 3, 6)] == [True, True, True, False]


@pytest.mark.parametrize("label", ["停牌", "今起停牌", "连续停牌", "特停"])
def test_each_open_label_stays_until_a_resumption(label: str) -> None:
    assert on(held({"2026-07-01": [row("000001", "2026-07-01 09:30", label=label)]}), "2026-12-31") == {"000001.SZ"}


def test_one_day_and_parts_of_a_day() -> None:
    day = "2026-07-01"
    spans = held({day: [row("000001", f"{day} 09:30", "2026-07-02 09:30", "停牌1天"), row("000002", f"{day} 09:30", label="停牌1天"),
                        row("000003", f"{day} 09:30", f"{day} 10:30", "停牌1小时"), row("000004", f"{day} 13:00", "2026-07-02 09:30", "停牌半天"),
                        row("000005", f"{day} 14:00", f"{day} 14:10", None), row("000006", f"{day} 10:00", label="停牌")]})
    assert on(spans, day) == {"000001.SZ", "000002.SZ"}
    # A halt that began after the open counts from the next day; one stated day without a resumption ends by itself.
    assert on(spans, "2026-07-02") == {"000006.SZ"}


def test_a_pause_inside_a_session_ends_an_older_halt() -> None:
    """The list left out the resumption into the delisting period; the pause shows that the share traded."""
    spans = held({"2026-05-06": [row("002808", "2026-05-06 09:30")],
                  "2026-06-23": [row("002808", "2026-06-23 10:46", "2026-06-23 10:56", None)]})
    assert on(spans, "2026-06-22") == {"002808.SZ"} and on(spans, "2026-06-23") == set()


def test_a_missing_resumption_stays_until_trading_is_seen() -> None:
    day = {"2026-12-22": [row("000001", "2026-12-22 09:30")]}
    assert on(held(day), "2026-12-28") == {"000001.SZ"}
    spans = held(day, traded=[("000001.SZ", pd.Timestamp("2026-12-24"))])
    assert on(spans, "2026-12-23") == {"000001.SZ"} and on(spans, "2026-12-24") == set() == on(spans, "2026-12-28")
    # A halt that begins after the trading of that day stands.
    later = held({"2026-12-24": [row("000001", "2026-12-24 13:00", label="停牌")]}, traded=[("000001.SZ", pd.Timestamp("2026-12-24"))])
    assert on(later, "2026-12-25") == {"000001.SZ"}


@pytest.mark.parametrize("bad", [row("000001", "2026-07-01 09:30", label="停牌两天"), row("000001", "2026-07-01 09:30", label=None),
                                 row("000001", None, None, "停牌"), row("000001", lst="keep")])
def test_an_unknown_label_or_shape_stops(bad: dict) -> None:
    with pytest.raises(halts.UnknownShape):
        held({"2026-07-01": [bad]})


def test_funds_bonds_and_b_shares_are_not_stocks() -> None:
    spans = held({"2026-07-01": [row("159941", "2026-07-01 09:30"), row("123267", "2026-07-01 09:30"), row("200018", "2026-07-01 09:30")]})
    assert spans == []


def test_an_empty_or_foreign_answer_is_not_a_day_without_halts() -> None:
    day = "2026-07-01"
    assert halts.classify(answer(day), day)[0] == "READ"
    assert halts.classify(answer(day, fill=False), day)[0] == "NOT_READ"                       # nothing at all
    assert halts.classify(answer(day, row("600000", f"{day} 09:30"), fill=False), day)[0] == "NO_SZ"
    for body in (answer("2026-07-02"), answer(day, date=None), answer(day, error="x"), b"<html>", b"[]"):
        assert halts.classify(body, day)[0] == "NOT_READ"


def stored(tmp_path: Path, answers: dict[str, bytes], base: tuple[dict, ...] = ()) -> halts.Store:
    store = halts.Store(tmp_path / "store")
    store.base.mkdir(parents=True)
    files = {}
    for month in halts.BASE_MONTHS:
        body = json.dumps({"records": list(base) if month == "2026-05" else [{"zqdm": "159501", "tpkssj": "", "fpkssj": ""}]}).encode()
        (store.base / f"szse_{month}.json").write_bytes(body)
        files[f"szse_{month}.json"] = hashlib.sha256(body).hexdigest()
    (store.base / "manifest.json").write_text(json.dumps({"files": files}))
    for day, body in answers.items():
        store.append(day, body, retrieved_at=after_close(day), http_status=200, origin="test")
    return store


def chain(last: str, **rows: list[dict]) -> dict[str, bytes]:
    days = [str(d.date()) for d in SESSIONS if halts.CHAIN_START <= d <= pd.Timestamp(last)]
    return {day: answer(day, *rows.get("d" + day.replace("-", ""), [])) for day in days}


HALTED_IN_MAY = {"zqdm": "000016", "tpkssj": "2026-05-06 开市", "fpkssj": "", "tpyy": "重大事项"}


def test_the_replay_starts_from_report_1798_and_refuses_a_gap(tmp_path: Path) -> None:
    store = stored(tmp_path, chain("2026-12-28", d20261228=[row("000001", "2026-12-28 09:30")]), (HALTED_IN_MAY,))
    names, used = halts.shenzhen(store, "2026-12-28", SESSIONS)
    assert names == {"000001.SZ", "000016.SZ"} and used["source"] == halts.SOURCE and used["sessions_read"] > 100
    assert halts.shenzhen(store, "2026-12-28", SESSIONS, delisted={"000016.SZ": "2026-12-01"})[0] == {"000001.SZ"}
    with pytest.raises(halts.NotRead, match="not read"):
        halts.shenzhen(store, "2026-12-29", SESSIONS)
    index = store.index.read_text().splitlines()
    store.index.write_text("\n".join(line for line in index if '"2026-09-01"' not in line) + "\n")
    with pytest.raises(halts.NotRead, match="2026-09-01"):
        halts.shenzhen(store, "2026-12-28", SESSIONS)


def test_a_capture_that_traded_ends_the_halt_for_later_days_only_and_says_so(tmp_path: Path) -> None:
    store = stored(tmp_path, chain("2026-12-29", d20261228=[row("000001", "2026-12-28 09:30")]))
    captures = {pd.Timestamp(d): ({"000001.SZ"}, d) for d in ("2026-12-28", "2026-12-29")}
    assert halts.shenzhen(store, "2026-12-28", SESSIONS, captures=captures)[0] == {"000001.SZ"}     # its own day still differs
    names, used = halts.shenzhen(store, "2026-12-29", SESSIONS, captures=captures)
    assert names == set() and used["ended_by_trading"] == [["000001.SZ", "2026-12-28"]]


def test_only_a_reading_after_the_close_counts_and_an_empty_part_needs_two(tmp_path: Path) -> None:
    day = "2026-12-28"
    store = halts.Store(tmp_path)
    early = "2026-12-28T05:00:00+00:00"                                                              # 13:00 China
    store.append(day, answer(day), retrieved_at=early, http_status=200, origin="test")
    assert store.reading(day, store.records()) is None
    empty = answer(day, row("600000", f"{day} 09:30"), fill=False)
    store.append(day, empty, retrieved_at=after_close(day), http_status=200, origin="test")
    store.append(day, empty, retrieved_at=after_close(day, 3), http_status=200, origin="test")
    assert store.reading(day, store.records()) is None
    store.append(day, empty, retrieved_at=after_close(day, 13), http_status=200, origin="test")
    assert store.reading(day, store.records())["retrieved_at"] == after_close(day, 13)
    full = store.append(day, answer(day), retrieved_at=after_close(day, 20), http_status=200, origin="test")
    assert store.reading(day, store.records()) == full
    # A recorded result is derived again from the readings it had.
    assert store.reading(day, store.records(), until=after_close(day, 13))["retrieved_at"] == after_close(day, 13)
    assert [r["file"] for r in store.records()] == [f"{day}.json", *(f"{day}.{n}.json" for n in (2, 3, 4, 5))]
    (store.raw / full["file"]).write_bytes(answer(day, row("000001", f"{day} 09:30")))
    with pytest.raises(halts.NotRead):
        store.reading(day, store.records())


# --- the two programs -----------------------------------------------------------------
def load(name: str):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def programs(tmp_path, monkeypatch):
    eod, mine = load("u0_eod_snapshot"), load("u0_cninfo_halts")
    u0 = tmp_path / "u0"
    monkeypatch.setattr(eod, "U0", u0)
    monkeypatch.setattr(mine, "U0", u0)
    monkeypatch.setattr(mine, "eod_program", eod)
    (u0 / "pit/suspension_exchange").mkdir(parents=True)
    pd.DataFrame({"trade_date": SESSIONS, "is_open": True}).to_parquet(u0 / "pit/trading_calendar.parquet")
    return eod, mine, u0


def official(u0: Path, last_read: dict, halted: tuple = ()) -> None:
    folder = u0 / "pit/suspension_exchange"
    (folder / "suspension_manifest.json").write_text(json.dumps({"last_read": last_read}))
    pd.DataFrame({"symbol": [s for s, *_ in halted], "effective_start": [pd.Timestamp(a) for _, a, _, _ in halted],
                  "effective_end": [pd.Timestamp(b) for _, _, b, _ in halted], "source": [src for *_, src in halted],
                  "source_hash": [s for s, *_ in halted]}).to_parquet(folder / "suspension_intervals.parquet")


def test_the_register_of_a_new_day_names_where_it_came_from(programs, tmp_path) -> None:
    eod, _, u0 = programs
    session = pd.Timestamp("2026-12-28")
    official(u0, {"SSE": "2026-12-28"}, (("600000.SH", "2026-12-01", "2026-12-28", "sse.GW_PL_JYTS_TFPXX"),))
    register, used = eod.register_for(session, set())
    assert set(register) == {"SH"} and set(used) == {"SH"}          # nothing read from cninfo yet: Shenzhen stays unread
    (u0 / "pit/halts_cninfo").parent.mkdir(exist_ok=True)
    store = stored(tmp_path, chain("2026-12-28", d20261228=[row("000001", "2026-12-28 09:30")]))
    store.root.rename(u0 / "pit/halts_cninfo")
    register, used = eod.register_for(session, set())
    assert register["SZ"] == {"000001.SZ"} and used["SZ"]["source"] == halts.SOURCE and len(used["SZ"]["sha256"]) == 64
    assert eod.register_for(session, set(), used) == (register, used)
    # Report 1798 read later: where it agrees the recorded source stays, where it differs it has the last word.
    official(u0, {"SZSE": "2026-12-28"}, (("000001.SZ", "2026-12-28", "2026-12-28", "szse.report_1798"),))
    assert eod.register_for(session, set(), used)[1]["SZ"]["source"] == halts.SOURCE
    assert eod.register_for(session, set())[1]["SZ"]["source"] == "szse.report_1798"
    official(u0, {"SZSE": "2026-12-28"})
    register, again = eod.register_for(session, set(), used)
    assert register["SZ"] == set() and again["SZ"]["source"] == "szse.report_1798"


def test_a_day_before_the_revision_is_measured_as_it_always_was(programs, tmp_path) -> None:
    eod, _, u0 = programs
    official(u0, {"SSE": "2026-12-25"})
    stored(tmp_path, chain("2026-12-25")).root.rename(u0 / "pit/halts_cninfo")
    assert eod.register_for(pd.Timestamp("2026-12-25"), set()) == ({"SH": set()}, None)


def test_the_old_lines_of_the_ledger_read_and_judge_as_before() -> None:
    lines = (REPO / "tests/fixtures/eod_snapshot/ENG_EOD4_ledger_20261224.jsonl").read_text(encoding="utf-8").splitlines()
    ledger = [json.loads(line) for line in lines]
    assert all("register_source" not in entry for entry in ledger)
    counted = rec.standing(ledger)
    assert {str(d.date()): (e["passed"], e["full"], rec.judge(e)[1]) for d, e in counted.items()} == {
        day: (True, False, ["a halt register not read"]) for day in ("2026-12-23", "2026-12-24")}


class Client:
    def __init__(self, *outcomes) -> None:
        self.outcomes, self.asked = list(outcomes), []

    def post(self, url, data, headers=None):
        self.asked.append(url)
        ok, status, text = self.outcomes.pop(0)
        return FetchOutcome(ok, url, "OK" if ok else "ENTITLEMENT", status, text=text, retrieved_at=after_close("2026-12-28"))


def test_reading_stops_at_a_refusal_and_leaves_the_marker(programs) -> None:
    _, mine, u0 = programs
    store = halts.Store(u0 / "pit/halts_cninfo")
    body = answer("2026-12-28").decode()
    client = Client((True, 200, body), (False, 403, None), (True, 200, body))
    with pytest.raises(halts.NotRead, match="refused"):
        mine.fetch(client, store, ["2026-12-28", "2026-12-29", "2026-12-30"], gate=lambda: None, sleep=lambda s: None)
    assert len(client.asked) == 2 and (u0 / "fundamentals/_raw/HOST_REFUSED.json").exists()
    with pytest.raises(halts.NotRead):
        mine.fetch(client, store, ["2026-12-30"], gate=lambda: None, sleep=lambda s: None)
    assert len(client.asked) == 2 and [r["day"] for r in store.records()] == ["2026-12-28"]


def test_five_failures_in_a_row_stop_and_a_quiet_hour_sends_nothing(programs) -> None:
    _, mine, u0 = programs
    store = halts.Store(u0 / "pit/halts_cninfo")
    client = Client(*[(False, 500, None)] * 6)
    with pytest.raises(halts.NotRead):
        mine.fetch(client, store, [f"2026-12-2{n}" for n in range(1, 8)], gate=lambda: None, sleep=lambda s: None)
    assert len(client.asked) == 5
    (u0 / "fundamentals/_raw/HOST_REFUSED.json").unlink()
    with pytest.raises(SystemExit):
        mine.fetch(client, store, ["2026-12-28"], gate=lambda: "quiet", sleep=lambda s: None)
    assert len(client.asked) == 5
    assert mine.quiet_reason(dt.datetime(2026, 12, 29, 6, 0, tzinfo=dt.timezone(dt.timedelta(hours=9))))
