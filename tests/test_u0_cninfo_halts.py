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


def answer(day: str | None, *rows: dict, fill: bool = True, **other) -> bytes:
    """One day's answer with every key a real one has. ``fill`` adds a Shenzhen fund row, as every real answer has one."""
    groups: dict = {name: None for name in halts.GROUPS}
    for item in [*rows, *([FUND] if fill else [])]:
        item = dict(item)
        key = {"halt": "suspensionTbTrades", "resume": "resumptionTbTrades", "keep": "keepSuspensionTbTrades"}[item.pop("lst")]
        name = GROUPS[item["obSeccode0111"][0]]
        groups[name] = groups[name] or {}
        groups[name].setdefault(key, []).append(item)
    return json.dumps({"date": day, "error": None, **groups, **other}, ensure_ascii=False).encode()


EMPTY = answer(None, fill=False)                                    # date, error and every group are empty


def after_close(day: str, hours: int = 0) -> str:
    return (dt.datetime.fromisoformat(f"{day}T09:00:00+00:00") + dt.timedelta(hours=hours)).isoformat()


def held(rows_by_day: dict[str, list[dict]], exchange: str = "SZSE", traded=()) -> list[tuple]:
    events, single, pauses = [], [], []
    for day, rows in rows_by_day.items():
        more, one, seen = halts.events_of(halts.rows_of(json.loads(answer(day, *rows))), exchange)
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
                                 row("000001", None, None, "停牌"), row("000001", lst="keep"),
                                 row("159501", "2026-07-01 09:30", label="停牌两天")])       # a fund's label counts too
def test_an_unknown_label_or_shape_leaves_the_day_unread(bad: dict) -> None:
    body = answer("2026-07-01", bad)
    state, payload, why = halts.classify(body, "2026-07-01")
    assert state == "UNKNOWN" and payload is None and why
    if bad["obSeccode0111"] != "159501":
        with pytest.raises(halts.UnknownShape):
            held({"2026-07-01": [bad]})


def changed(**edit) -> bytes:
    payload = json.loads(answer("2026-07-01", row("000001", "2026-07-01 09:30")))
    edit["how"](payload)
    return json.dumps(payload).encode()


@pytest.mark.parametrize("how", [
    lambda p: p.update(szbjSRTbTrade0111=None),
    lambda p: p.pop("szSRTbTrade0111"),
    lambda p: p["szSRTbTrade0111"].update(otherTbTrades=[]),
    lambda p: p["szSRTbTrade0111"]["suspensionTbTrades"][0].update(obNew0111="x"),
    lambda p: p.update(shSRTbTrade0111=[]),
    lambda p: p["szSRTbTrade0111"].update(suspensionTbTrades={})])
def test_an_unknown_key_is_never_read(how) -> None:
    assert halts.classify(changed(how=lambda p: None), "2026-07-01")[0] == "READ"
    assert halts.classify(changed(how=how), "2026-07-01")[0] == "UNKNOWN"


def test_funds_bonds_and_b_shares_are_not_stocks() -> None:
    spans = held({"2026-07-01": [row("159941", "2026-07-01 09:30"), row("123267", "2026-07-01 09:30"), row("200018", "2026-07-01 09:30")]})
    assert spans == []


def test_an_empty_or_foreign_answer_is_not_a_day_without_halts() -> None:
    day = "2026-07-01"
    state = lambda body: halts.classify(body, day)[0]
    assert state(answer(day)) == "READ"
    assert state(EMPTY) == "EMPTY"
    assert state(answer(day, row("600000", f"{day} 09:30"), fill=False)) == "NO_SZ"
    assert state(answer(day, fill=False)) == "UNKNOWN"                              # the day named, nothing listed
    assert state(answer(None)) == "UNKNOWN"                                         # rows without a date
    for body in (answer("2026-07-02"), answer(day, error="x"), b"<html>", b"[]", b'{"code": 403}', b'{"date": null, "error": null}'):
        assert state(body) == "FOREIGN"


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


def put(store: halts.Store, day: str, body: bytes, hours: int = 0, **more) -> dict:
    return store.append(day, body, retrieved_at=after_close(day, hours), http_status=200, origin="test", **more)


def empty_reading(store: halts.Store, day: str, hours: int, run: str | None = "a", *, control_day: str | None = "2026-12-25",
                  control_body: bytes | None = None, control_run: str | None = None, lag: int = 0) -> None:
    """One empty answer for ``day`` and, unless ``control_day`` is None, the request that followed it."""
    control = None
    if control_day is not None:
        control = store.append(control_day, control_body or answer(control_day), retrieved_at=after_close(day, hours + lag),
                               http_status=200, origin="test", run=control_run or run)
    put(store, day, EMPTY, hours, run=run, control=control)


def chain(last: str, **rows: list[dict]) -> dict[str, bytes]:
    days = [str(d.date()) for d in SESSIONS if halts.CHAIN_START <= d <= pd.Timestamp(last)]
    return {day: answer(day, *rows.get("d" + day.replace("-", ""), [])) for day in days}


HALTED_IN_MAY = {"zqdm": "000016", "tpkssj": "2026-05-06 开市", "fpkssj": "", "tpyy": "重大事项"}


def test_the_replay_starts_from_report_1798_and_refuses_a_gap(tmp_path: Path) -> None:
    store = stored(tmp_path, chain("2026-12-28", d20261228=[row("000001", "2026-12-28 09:30")]), (HALTED_IN_MAY,))
    names, used = halts.shenzhen(store, "2026-12-28", SESSIONS)
    assert names == {"000001.SZ", "000016.SZ"} and used["source"] == halts.SOURCE and used["sessions_read"] > 100
    assert used["sha256"] == rec.register_sha256(names) and used["days_taken_empty"] == []
    assert halts.shenzhen(store, "2026-12-28", SESSIONS, delisted={"000016.SZ": "2026-12-01"})[0] == {"000001.SZ"}
    with pytest.raises(halts.NotRead, match="not read"):
        halts.shenzhen(store, "2026-12-29", SESSIONS)
    index = store.index.read_text().splitlines()
    store.index.write_text("\n".join(line for line in index if '"2026-09-01"' not in line) + "\n")
    with pytest.raises(halts.NotRead, match="2026-09-01"):
        halts.shenzhen(store, "2026-12-28", SESSIONS)


def test_a_pause_in_the_chain_ends_the_halt_report_1798_left_open(tmp_path: Path) -> None:
    store = stored(tmp_path, chain("2026-12-28", d20261102=[row("000016", "2026-11-02 10:46", "2026-11-02 10:56", None)]),
                   (HALTED_IN_MAY,))
    names, used = halts.shenzhen(store, "2026-12-28", SESSIONS)
    assert names == set() and used["ended_by_trading"] == [["000016.SZ", "2026-11-02"]]


def test_a_copy_of_report_1798_that_was_changed_is_not_read(tmp_path: Path) -> None:
    store = stored(tmp_path, chain("2026-12-28"), (HALTED_IN_MAY,))
    (store.base / "szse_2026-05.json").write_text(json.dumps({"records": []}))
    with pytest.raises(halts.NotRead, match="not the file that was copied"):
        halts.shenzhen(store, "2026-12-28", SESSIONS)


def test_trading_ends_the_halt_for_later_days_only_and_says_so(tmp_path: Path) -> None:
    store = stored(tmp_path, chain("2026-12-29", d20261228=[row("000001", "2026-12-28 09:30")]))
    traded = {pd.Timestamp(d): {"000001.SZ"} for d in ("2026-12-28", "2026-12-29")}
    assert halts.shenzhen(store, "2026-12-28", SESSIONS, traded=traded)[0] == {"000001.SZ"}     # its own day still differs
    names, used = halts.shenzhen(store, "2026-12-29", SESSIONS, traded=traded)
    assert names == set() and used["ended_by_trading"] == [["000001.SZ", "2026-12-28"]]


def test_a_published_capture_that_was_changed_is_not_read(tmp_path: Path) -> None:
    folder = tmp_path / "published/2026-12-28"
    folder.mkdir(parents=True)
    path = folder / "daily_bars.parquet"
    pd.DataFrame({"symbol": ["000001.SZ", "000002.SZ"], "volume": [100.0, 0.0]}).to_parquet(path)
    (folder / "manifest.json").write_text(json.dumps({"files": {path.name: {"sha256": halts.sha256(path.read_bytes())}}}))
    assert halts.captures_in(tmp_path / "published") == {pd.Timestamp("2026-12-28"): {"000001.SZ"}}
    pd.DataFrame({"symbol": ["000002.SZ"], "volume": [100.0]}).to_parquet(path)
    with pytest.raises(halts.NotRead, match="not the file that was published"):
        halts.captures_in(tmp_path / "published")


def test_only_a_reading_after_the_close_counts_and_an_empty_part_needs_two(tmp_path: Path) -> None:
    day = "2026-12-28"
    store = halts.Store(tmp_path)
    early = "2026-12-28T05:00:00+00:00"                                                              # 13:00 China
    store.append(day, answer(day), retrieved_at=early, http_status=200, origin="test")
    assert store.reading(day, store.records()) is None
    part = answer(day, row("600000", f"{day} 09:30"), fill=False)
    put(store, day, part)
    put(store, day, part, 3)
    assert store.reading(day, store.records()) is None
    put(store, day, part, 13)
    assert store.reading(day, store.records())["retrieved_at"] == after_close(day, 13)
    full = put(store, day, answer(day), 20)
    assert store.reading(day, store.records()) == full
    # A recorded result is derived again from the readings it had.
    assert store.reading(day, store.records(), until=after_close(day, 13))["retrieved_at"] == after_close(day, 13)
    assert [r["file"] for r in store.records()] == [f"{day}.json", *(f"{day}.{n}.json" for n in (2, 3, 4, 5))]
    (store.raw / full["file"]).write_bytes(answer(day, row("000001", f"{day} 09:30")))
    with pytest.raises(halts.NotRead):
        store.reading(day, store.records())


def test_a_later_answer_that_is_not_understood_leaves_the_day_unread_and_a_block_page_does_not(tmp_path: Path) -> None:
    day = "2026-12-28"
    store = halts.Store(tmp_path)
    first = put(store, day, answer(day))
    put(store, day, b"<html>blocked</html>", 1)
    assert store.reading(day, store.records()) == first
    put(store, day, answer(day, row("000001", f"{day} 09:30", label="停牌两天")), 2)
    assert store.reading(day, store.records()) is None
    assert store.reading(day, store.records(), until=after_close(day)) == first


def test_a_line_cut_short_takes_nothing_with_it(tmp_path: Path, capsys) -> None:
    day = "2026-12-28"
    store = halts.Store(tmp_path)
    put(store, day, answer(day))
    whole = store.index.read_text()
    store.index.write_text(whole[: len(whole) // 2])                                # the write was cut
    assert store.records() == [] and "line 1 is no record" in capsys.readouterr().err
    assert store.reading(day, store.records()) is None                              # so the day is read again
    again = put(store, day, answer(day), 1)
    assert store.records() == [again] and again["file"] == f"{day}.2.json"
    assert len(store.index.read_text().splitlines()) == 2


def taken(store: halts.Store, day: str = "2026-12-28") -> str | None:
    record = store.reading(day, store.records())
    return None if record is None else halts.classify(store.body(record), day)[0]


def test_an_empty_answer_counts_with_two_readings_each_followed_by_a_control(tmp_path: Path) -> None:
    store = halts.Store(tmp_path)
    empty_reading(store, "2026-12-28", 0, "a")
    assert taken(store) is None                                                     # one reading
    empty_reading(store, "2026-12-28", 11, "b")
    assert taken(store) is None                                                     # not twelve hours apart
    empty_reading(store, "2026-12-28", 12, "c")
    assert taken(store) == "EMPTY"


@pytest.mark.parametrize("second", [
    {"control_day": None},                                                          # no control
    {"run": None},                                                                  # not from a run of the program
    {"control_run": "another"},
    {"lag": -1},                                                                    # asked before, not after
    {"control_day": "2026-12-28", "control_body": answer("2026-12-28")},            # not another day
    {"control_body": answer("2026-12-25", row("600000", "2026-12-25 09:30"), fill=False)},   # no Shenzhen row
    {"control_body": EMPTY},
    {"control_body": b"<html>"}])
def test_an_empty_answer_without_any_one_condition_is_not_read(tmp_path: Path, second: dict) -> None:
    store = halts.Store(tmp_path)
    empty_reading(store, "2026-12-28", 0, "a")
    empty_reading(store, "2026-12-28", 13, **{"run": "b", **second})
    record = store.reading("2026-12-28", store.records())
    assert record is None or record["retrieved_at"] == after_close("2026-12-28", 13) and second.get("control_day") == "2026-12-28"


def test_an_answer_with_rows_wins_over_empty_ones(tmp_path: Path) -> None:
    store = halts.Store(tmp_path)
    empty_reading(store, "2026-12-28", 0, "a")
    empty_reading(store, "2026-12-28", 13, "b")
    assert taken(store) == "EMPTY"
    put(store, "2026-12-28", answer("2026-12-28", row("600000", "2026-12-28 09:30"), fill=False), 14)
    assert taken(store) is None                                                     # one answer without Shenzhen rows
    put(store, "2026-12-28", answer("2026-12-28"), 15)
    assert taken(store) == "READ"


def test_an_empty_day_in_the_chain_needs_shanghais_register_and_is_named(tmp_path: Path) -> None:
    answers = chain("2026-12-29")
    del answers["2026-12-28"]
    store = stored(tmp_path, answers)
    empty_reading(store, "2026-12-28", 0, "a")
    empty_reading(store, "2026-12-28", 13, "b")
    old = ("600000.SH", pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-31"))

    def used(spans, read_to="2026-12-29", gone=None):
        return halts.shenzhen(store, "2026-12-29", SESSIONS, quiet=halts.shanghai_quiet(spans, read_to, gone))[1]

    assert used([old])["days_taken_empty"] == ["2026-12-28"]
    begins = ("600001.SH", pd.Timestamp("2026-12-28"), pd.Timestamp("2026-12-28"))
    resumes = ("600002.SH", pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-25"))       # back on the 28th
    for spans, read_to in (([old, begins], "2026-12-29"), ([old, resumes], "2026-12-29"), ([old], "2026-12-25"), ([old], None)):
        with pytest.raises(halts.NotRead, match="Shanghai"):
            used(spans, read_to)
    assert used([old, resumes], gone={"600002.SH": "2026-12-28"})["days_taken_empty"]     # delisted is not resumed
    with pytest.raises(halts.NotRead, match="Shanghai"):
        halts.shenzhen(store, "2026-12-29", SESSIONS)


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
    assert register["SZ"] == {"000001.SZ"} and used["SZ"]["source"] == halts.SOURCE
    assert used["SZ"]["sha256"] == rec.register_sha256(["000001.SZ"])
    assert eod.register_for(session, set(), used) == (register, used)
    # A later answer for the day, with one more name: the recorded readings give the recorded result again.
    mine = halts.Store(u0 / "pit/halts_cninfo")
    put(mine, "2026-12-28", answer("2026-12-28", row("000001", "2026-12-28 09:30"), row("000002", "2026-12-28 09:30")), 30)
    assert eod.register_for(session, set(), used) == (register, used)
    assert eod.register_for(session, set())[0]["SZ"] == {"000001.SZ", "000002.SZ"}
    # Report 1798 read later: where its A shares agree the recorded source stays, where they differ it has the last word.
    agreeing = (("000001.SZ", "2026-12-28", "2026-12-28", "szse.report_1798"), ("200018.SZ", "2026-12-28", "2026-12-28", "szse.report_1798"))
    official(u0, {"SZSE": "2026-12-28"}, agreeing)
    assert eod.register_for(session, set(), used)[1]["SZ"] == used["SZ"]
    assert eod.register_for(session, set())[1]["SZ"]["source"] == "szse.report_1798"
    official(u0, {"SZSE": "2026-12-28"})
    register, again = eod.register_for(session, set(), used)
    assert register["SZ"] == set() and again["SZ"]["source"] == "szse.report_1798"


@pytest.mark.parametrize("exchange,suffix,symbol,source", [
    ("SSE", "SH", "600000.SH", "sse.GW_PL_JYTS_TFPXX"), ("SZSE", "SZ", "000001.SZ", "szse.report_1798")])
def test_an_open_halt_that_gets_its_end_later_leaves_the_register_as_it_was(programs, exchange, suffix, symbol, source) -> None:
    """The record changes with its end date, the A shares halted that day do not."""
    eod, _, u0 = programs
    session = pd.Timestamp("2026-12-28")
    official(u0, {exchange: "2026-12-28"}, ((symbol, "2026-12-01", "2026-12-28", source),))
    register, used = eod.register_for(session, set())
    official(u0, {exchange: "2027-01-08"}, ((symbol, "2026-12-01", "2027-01-05", source),))
    table = pd.read_parquet(u0 / "pit/suspension_exchange/suspension_intervals.parquet")
    table.assign(source_hash="read again").to_parquet(u0 / "pit/suspension_exchange/suspension_intervals.parquet")
    assert eod.register_for(session, set(), used) == (register, used) and used[suffix]["source"] == source
    assert used[suffix]["sha256"] == rec.register_sha256([symbol])


def test_the_program_takes_an_empty_day_only_where_shanghai_was_quiet(programs, tmp_path, capsys) -> None:
    eod, _, u0 = programs
    session, answers = pd.Timestamp("2026-12-29"), chain("2026-12-29")
    del answers["2026-12-28"]
    store = stored(tmp_path, answers)
    empty_reading(store, "2026-12-28", 0, "a")
    empty_reading(store, "2026-12-28", 13, "b")
    store.root.rename(u0 / "pit/halts_cninfo")
    old = ("600000.SH", "2026-12-01", "2026-12-31", "sse.GW_PL_JYTS_TFPXX")
    official(u0, {"SSE": "2026-12-29"}, (old,))
    register, used = eod.register_for(session, set())
    assert register["SZ"] == set() and used["SZ"]["days_taken_empty"] == ["2026-12-28"]
    for read_to, halted in (("2026-12-29", (old, ("600001.SH", "2026-12-28", "2026-12-28", "sse.GW_PL_JYTS_TFPXX"))), ("2026-12-25", (old,))):
        official(u0, {"SSE": read_to}, halted)
        assert "SZ" not in eod.register_for(session, set())[0] and "Shanghai" in capsys.readouterr().err


def test_trading_ends_a_halt_only_where_the_capture_and_tickflow_both_show_it(programs, tmp_path) -> None:
    eod, _, u0 = programs
    store = stored(tmp_path, chain("2026-12-29", d20261228=[row("000001", "2026-12-28 09:30")]))
    (u0 / "pit/halts_cninfo").parent.mkdir(exist_ok=True)
    store.root.rename(u0 / "pit/halts_cninfo")
    official(u0, {"SSE": "2026-12-29"})
    folder = eod._root() / "published/2026-12-28"
    folder.mkdir(parents=True)
    path = folder / "daily_bars.parquet"
    pd.DataFrame({"symbol": ["000001.SZ"], "volume": [100.0]}).to_parquet(path)
    (folder / "manifest.json").write_text(json.dumps({"files": {path.name: {"sha256": halts.sha256(path.read_bytes())}}}))

    def bars(volume: float, day: str = "2026-12-28", symbol: str = "000001.SZ") -> pd.DataFrame:
        return pd.DataFrame({"symbol": [symbol], "trade_date": [pd.Timestamp(day)], "volume": [volume]})

    def halted(window) -> set[str]:
        return eod.register_for(pd.Timestamp("2026-12-29"), set(), bars=window)[0]["SZ"]

    for window in (None, bars(0.0), bars(100.0, "2026-12-29"), bars(100.0, symbol="000002.SZ")):    # the capture alone
        assert halted(window) == {"000001.SZ"}
    assert halted(bars(100.0)) == set()


def test_a_day_before_the_first_counted_one_takes_the_exchange_registers_alone(programs, tmp_path) -> None:
    eod, _, u0 = programs
    official(u0, {"SSE": "2026-12-25"})
    stored(tmp_path, chain("2026-12-25")).root.rename(u0 / "pit/halts_cninfo")
    assert eod.register_for(pd.Timestamp("2026-12-25"), set()) == ({"SH": set()}, None)


def test_the_lines_of_the_older_rule_stay_as_they_were_and_are_not_read() -> None:
    lines = (REPO / "tests/fixtures/eod_snapshot/ENG_EOD4_ledger_20261224.jsonl").read_text(encoding="utf-8").splitlines()
    ledger = [json.loads(line) for line in lines]
    assert [(e["rule"], e["passed"], e["full"], rec.judge(e)[1]) for e in ledger] == [
        ("ENG_EOD4", True, False, ["a halt register not read"])] * 2
    assert rec.standing(ledger) == {}


def test_a_refusal_of_this_module_is_a_session_that_cannot_be_measured_again(programs, monkeypatch, capsys) -> None:
    eod, _, _ = programs
    for error in (halts.NotRead("a file changed"), halts.UnknownShape("a new label")):
        def raises(*args, error=error):
            raise error
        monkeypatch.setattr(eod, "measure", raises)
        assert eod.measure_again({"session": "2026-12-28", "bars": "x"}) is None
    assert "cannot be measured again" in capsys.readouterr().err


def published(eod, day: str, traded: list[str], halted: list[str]) -> None:
    folder = eod._root() / "published" / day
    folder.mkdir(parents=True)
    pd.DataFrame({"symbol": traded, "volume": [100.0] * len(traded)}).to_parquet(folder / "daily_bars.parquet")
    pd.DataFrame({"symbol": halted, "trading_status": "HALTED", "quality_status": "OK"}).to_parquet(
        folder / "security_evidence.parquet")
    (folder / "manifest.json").write_text(json.dumps({"files": {name: {"sha256": halts.sha256((folder / name).read_bytes())}
                                                                for name in eod.FILES}}))


def test_the_checks_use_no_trading_and_name_the_days_read_differently_or_taken_empty(programs, tmp_path) -> None:
    eod, mine, u0 = programs
    answers = chain("2026-12-29", d20261224=[row("000001", "2026-12-24 09:30")])
    del answers["2026-12-23"]
    store = stored(tmp_path, answers, (HALTED_IN_MAY,))
    (u0 / "pit/halts_cninfo").parent.mkdir(exist_ok=True)
    store.root.rename(u0 / "pit/halts_cninfo")
    store = halts.Store(u0 / "pit/halts_cninfo")
    empty_reading(store, "2026-12-23", 0, "a", control_day="2026-12-22")
    empty_reading(store, "2026-12-23", 13, "b", control_day="2026-12-22")
    # A later reading that differs only by a pause inside the session.
    put(store, "2026-12-24", answer("2026-12-24", row("000001", "2026-12-24 09:30"),
                                    row("000002", "2026-12-24 10:00", "2026-12-24 10:10", None)), 20)
    official(u0, {"SSE": "2026-12-29"})
    published(eod, "2026-12-28", ["000001.SZ"], [])
    published(eod, "2026-12-29", [], ["000001.SZ", "000016.SZ"])
    manifest = mine.build(dt.datetime(2026, 12, 30, tzinfo=dt.timezone.utc))
    assert manifest["days_read_differently_later"] == ["2026-12-24"]
    assert manifest["days_taken_empty"] == ["2026-12-23"] and manifest["empty_answers_not_confirmed_by_shanghai"] == []
    captured = manifest["checks"]["shenzhen_against_captures"]
    assert captured["different"]["2026-12-28"] == {"only_first": [], "only_second": ["000001.SZ", "000016.SZ"]}
    assert "2026-12-29" not in captured["different"]                          # the trading of the 28th is not used
    official(u0, {"SSE": "2026-12-22"})
    manifest = mine.build(dt.datetime(2026, 12, 30, tzinfo=dt.timezone.utc))
    assert manifest["empty_answers_not_confirmed_by_shanghai"] == ["2026-12-23"] and "2026-12-23" in manifest["sessions_not_read"]


class Client:
    def __init__(self, *outcomes, hours: int = 0) -> None:
        self.outcomes, self.asked, self.hours = list(outcomes), [], hours

    def post(self, url, data, headers=None):
        self.asked.append(url)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        ok, status, text = outcome
        return FetchOutcome(ok, url, "OK" if ok else "ENTITLEMENT", status, text=text,
                            retrieved_at=after_close("2026-12-30", self.hours + len(self.asked) - 1))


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


def test_the_doors_refusal_leaves_the_marker_and_a_closed_door_does_not(programs) -> None:
    _, mine, u0 = programs
    store, marker = halts.Store(u0 / "pit/halts_cninfo"), u0 / "fundamentals/_raw/HOST_REFUSED.json"
    client = Client(mine.cninfo_door.NotNow("today's 2500 requests to cninfo are used up", refused=False))
    with pytest.raises(SystemExit, match="nothing may be sent now.*used up"):
        mine.fetch(client, store, DAYS[:2], gate=lambda: None, sleep=lambda s: None)
    assert len(client.asked) == 1 and not marker.exists()
    client = Client(mine.cninfo_door.Refused(555))
    with pytest.raises(halts.NotRead, match="HTTP 555"):
        mine.fetch(client, store, DAYS[:2], gate=lambda: None, sleep=lambda s: None)
    assert len(client.asked) == 1 and marker.exists()


def good(day: str) -> tuple:
    return True, 200, answer(day).decode()


DAYS = [f"2026-12-{n}" for n in range(14, 31)]


def read(mine, store, client, days, **more):
    return mine.fetch(client, store, days, **{"gate": lambda: None, "sleep": lambda s: None, **more})


def test_five_failures_in_a_row_stop_and_a_good_answer_starts_the_count_again(programs) -> None:
    _, mine, u0 = programs
    store = halts.Store(u0 / "pit/halts_cninfo")
    marker = u0 / "fundamentals/_raw/HOST_REFUSED.json"
    broken = (False, 500, None)
    client = Client(*[broken] * 4, good(DAYS[4]), *[broken] * 4)
    read(mine, store, client, DAYS[:9])
    assert len(client.asked) == 9 and not marker.exists()
    client = Client(*[broken] * 6)
    with pytest.raises(halts.NotRead):
        read(mine, store, client, DAYS[:6])
    assert len(client.asked) == 5 and marker.exists()


def test_a_block_page_is_a_failure_and_is_kept(programs) -> None:
    _, mine, u0 = programs
    store = halts.Store(u0 / "pit/halts_cninfo")
    page = (True, 200, "<!DOCTYPE html><html>请稍后再试</html>")
    client = Client(page, page, (False, 500, None), page, page, page)
    with pytest.raises(halts.NotRead, match="refused"):
        read(mine, store, client, DAYS[:6])
    assert len(client.asked) == 5 and (u0 / "fundamentals/_raw/HOST_REFUSED.json").exists()
    assert [r["state"] for r in store.records()] == ["FOREIGN"] * 4
    assert all(store.reading(r["day"], store.records()) is None for r in store.records())


def test_requests_are_paced_and_the_quiet_hours_are_asked(programs, monkeypatch) -> None:
    _, mine, u0 = programs
    store = halts.Store(u0 / "pit/halts_cninfo")
    waits: list = []
    read(mine, store, Client(*[good(d) for d in DAYS[:3]]), DAYS[:3], sleep=waits.append)
    assert waits == [mine.PACE] * 2 and mine.PACE >= 1.0
    monkeypatch.setattr(mine, "quiet_reason", lambda now: "quiet")
    client = Client(good(DAYS[0]))
    with pytest.raises(SystemExit, match="quiet"):
        mine.fetch(client, store, DAYS[:1], sleep=lambda s: None)                    # the gate the program uses
    assert client.asked == []


def test_an_empty_answer_is_followed_at_once_by_a_neighbouring_day(programs) -> None:
    _, mine, u0 = programs
    store = halts.Store(u0 / "pit/halts_cninfo")
    empty, waits = (True, 200, EMPTY.decode()), []
    for run, hours in enumerate((0, 13)):
        client = Client(*([good("2026-12-28")] if not run else []), empty, good("2026-12-28"), hours=hours)
        read(mine, store, client, ["2026-12-28", "2026-12-29"] if not run else ["2026-12-29"], sleep=waits.append)
        assert [url[-10:] for url in client.asked][-2:] == ["2026-12-29", "2026-12-28"]
        assert (store.reading("2026-12-29", store.records()) is None) is (not run)
    assert len(waits) == 3                                                             # the second request is paced too
    lines = [r for r in store.records() if r["day"] == "2026-12-29"]
    assert [r["control"]["day"] for r in lines] == ["2026-12-28"] * 2 and lines[0]["run"] != lines[1]["run"]
    named = {r["file"]: r["sha256"] for r in store.records()}
    assert all(named[r["control"]["file"]] == r["control"]["sha256"] for r in lines)


def test_an_empty_answer_stays_when_its_control_fails_and_without_a_day_already_read(programs) -> None:
    _, mine, u0 = programs
    store = halts.Store(u0 / "pit/halts_cninfo")
    empty = (True, 200, EMPTY.decode())
    client = Client(empty)
    read(mine, store, client, ["2026-12-29"])
    assert len(client.asked) == 1 and "control" not in store.records()[0]
    read(mine, store, Client(good("2026-12-28")), ["2026-12-28"])
    read(mine, store, Client(empty, (False, 500, None)), ["2026-12-29"])
    assert [r["day"] for r in store.records()] == ["2026-12-29", "2026-12-28", "2026-12-29"]
    assert "control" not in store.records()[-1]
    with pytest.raises(halts.NotRead):
        read(mine, store, Client(empty, (False, 403, None)), ["2026-12-30"])
    assert store.records()[-1]["day"] == "2026-12-30"


@pytest.mark.parametrize("control", [(False, 500, None), (True, 200, EMPTY.decode()), (True, 200, "<html>请稍后再试</html>")])
def test_empty_answers_whose_controls_fail_stop_the_program_too(programs, control) -> None:
    _, mine, u0 = programs
    store = halts.Store(u0 / "pit/halts_cninfo")
    marker, empty = u0 / "fundamentals/_raw/HOST_REFUSED.json", (True, 200, EMPTY.decode())
    client = Client(good(DAYS[0]), *[empty, control] * 4, empty, good(DAYS[0]), *[empty, control] * 4)
    read(mine, store, client, DAYS[:10])
    assert len(client.asked) == 19 and not marker.exists()                              # a control that is read starts the count again
    client = Client(*[empty, control] * 6)
    with pytest.raises(halts.NotRead):
        read(mine, store, client, DAYS[1:7])
    assert len(client.asked) == 10 and marker.exists()


def test_empty_answers_stop_the_program_too_while_no_day_has_been_read(programs) -> None:
    _, mine, u0 = programs
    store = halts.Store(u0 / "pit/halts_cninfo")
    client = Client(*[(True, 200, EMPTY.decode())] * 9)
    with pytest.raises(halts.NotRead):
        read(mine, store, client, DAYS[:9])
    assert len(client.asked) == len(store.records()) == 5 and (u0 / "fundamentals/_raw/HOST_REFUSED.json").exists()


def test_quiet_hours() -> None:
    mine = load("u0_cninfo_halts")
    assert mine.quiet_reason(dt.datetime(2026, 12, 29, 6, 0, tzinfo=dt.timezone(dt.timedelta(hours=9))))
