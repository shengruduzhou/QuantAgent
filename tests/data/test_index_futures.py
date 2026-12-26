"""scripts/u0_index_futures.py: the publishers' files become tables only as they were sent, and the gates find what is wrong in them."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tracemalloc
import zipfile

import pandas as pd
import pytest

from quantagent.data.ashare.http import FetchOutcome

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import u0_index_futures as program  # noqa: E402

CALENDAR = pd.bdate_range("2010-01-04", "2011-12-30").difference(pd.to_datetime(["2010-06-18"]))      # a Friday on which nobody trades
END = pd.Timestamp("2010-06-30")
HEAD = "合约代码,今开盘,最高价,最低价,成交量,成交金额,持仓量,持仓变化,今收盘,今结算,前结算,涨跌1,涨跌2,隐含波动率(%),Delta"


def level(day: pd.Timestamp) -> float:
    return 3000.0 + CALENDAR.get_loc(day)


def contracts(day: pd.Timestamp) -> list[str]:
    """This month and the next as long as they trade, and the last months of the two quarters after them."""
    first = day.to_period("M") + int(day > program.last_day(f"IF{day:%y%m}", CALENDAR))
    quarters = [first + 1 + ahead for ahead in range(1, 8) if (first + 1 + ahead).month % 3 == 0]
    return [f"IF{month.strftime('%y%m')}" for month in (first, first + 1, *quarters[:2])]


def table(day: pd.Timestamp) -> str:
    before = CALENDAR[CALENDAR.get_loc(day) - 1]
    rows = [f"{name}       ,{level(day)},{level(day) + 10},{level(day) - 10},100,{level(day) * 300 * 100 / 1e4:.3f},50,1.0,{level(day) + 1},{level(day) + 2},{level(before) + 2},1,1,--,--"
            for name in contracts(day)]
    return "\n".join([HEAD, *rows, "小计,,,,400,1.0,200,4.0,,,,,,", "IO1006-C-3000,1,1,1,1,1,1,1,1,1,1,1,1,--,--", "合计,,,,400,1.0,200,4.0,,,,,,"])


def archive(month: str, last: pd.Timestamp = END, name: str = "{:%Y%m%d}_1.csv") -> bytes:
    body = io.BytesIO()
    with zipfile.ZipFile(body, "w") as file:
        for day in CALENDAR[(CALENDAR.strftime("%Y%m") == month) & (CALENDAR >= program.FIRST) & (CALENDAR <= last)]:
            file.writestr(name.format(day), table(day).encode("gb18030"))
    return body.getvalue()


def answer(code: str, last: pd.Timestamp = END) -> bytes:
    """Dividends of 2 % a year in the twin with the H."""
    days = CALENDAR[CALENDAR <= last]
    return json.dumps({"code": "200", "data": [{"tradeDate": f"{day:%Y%m%d}", "indexCode": code, "close": level(day) * (1.02 ** (at / 250) if code[0] == "H" else 1)}
                                               for at, day in enumerate(days)]}).encode()


class Publisher:
    """Answers as the two sites do; ``wrong`` replaces the body of an address that contains its key; ``refuses`` is how it says no."""

    def __init__(self, wrong: dict[str, bytes | None] | None = None, refuses: str | None = None) -> None:
        self.wrong, self.asked, self.refuses = wrong or {}, [], refuses

    def get(self, url: str, encoding: str) -> FetchOutcome:
        self.asked.append(url)
        if self.refuses:
            return FetchOutcome(False, url, self.refuses, error="HTTP 403")
        body = next((body for key, body in self.wrong.items() if key in url), b"")
        if body is None:
            return FetchOutcome(False, url, "PERMANENT", 404, error="HTTP 404")
        body = body or (archive(url[-10:-4]) if "cffex" in url else answer(url.split("indexCode=")[1].split("&")[0]))
        return FetchOutcome(True, url, "OK", 200, text=body.decode(encoding), retrieved_at="2010-07-01T00:00:00+00:00")


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    assert program.fetch(tmp_path / "raw", END, Publisher(), CALENDAR) == 0
    return tmp_path / "raw"


def test_the_tables_hold_what_the_publishers_sent(raw: Path, tmp_path: Path) -> None:
    copy = pd.DataFrame({"symbol": "sh000300", "observation_date": CALENDAR, "close": [level(day) for day in CALENDAR]})
    assert program.build(raw, tmp_path / "out", END, CALENDAR, copy) == 0
    futures, indexes = (pd.read_parquet(tmp_path / f"out/{name}.parquet") for name in ("futures", "indexes"))
    day = futures[futures["trade_date"] == "2010-06-17"].set_index("contract")
    assert day.index.tolist() == ["IF1006", "IF1007", "IF1009", "IF1012"] and set(futures["product"]) == {"IF"}
    row = day.loc["IF1006"]
    assert (row["last_day"], row["sessions_left"]) == (pd.Timestamp("2010-06-21"), 1)            # the third Friday is a holiday
    assert row["amount"] / row["volume"] / row["multiplier"] == pytest.approx(level(pd.Timestamp("2010-06-17")))          # yuan
    assert row["available_at"] == pd.Timestamp("2010-06-17 18:00") and row["source_endpoint"].endswith("/201006.zip")
    assert len(indexes) == 5 * len(CALENDAR[CALENDAR <= END]) and (indexes["total_return_close"] >= indexes["close"]).all()
    manifest = json.loads((tmp_path / "out/futures.manifest.json").read_text())
    assert manifest["quality_status"] == "passed" and manifest["pit_violation_count"] == 0
    gates = json.loads((tmp_path / "out/checks.json").read_text())
    assert gates["futures"]["IF"]["2010"]["verdict"] == "PASS" and gates["indexes"]["000300"]["2010"]["compared with a copy"] == len(CALENDAR[CALENDAR <= END])


def cheaper(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(amount=rows["amount"] / 1e4)


def day_lost(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[rows["trade_date"] != "2010-05-12"]


def contract_lost(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[(rows["trade_date"] != "2010-05-12") | (rows["contract"] != "IF1012")]


def other_settlement(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(settle=rows["settle"].where(rows["trade_date"] != "2010-05-12", 1.0))


def ended_early(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[(rows["trade_date"] != "2010-05-21") | (rows["contract"] != "IF1005")]


def began_late(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[rows["trade_date"] >= "2010-05-24"]


def no_open_interest(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(open_interest=float("nan"))


def no_volume(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(volume=float("nan"), amount=rows["amount"] / 1e4)


def no_high(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(high=rows["high"].where(rows["trade_date"] != "2010-05-12"))


def no_settlement_before(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(prev_settle=float("nan"))


def ended_elsewhere(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(settle=rows["settle"].where(rows["trade_date"] != rows["last_day"], rows["settle"] * 1.1))


@pytest.mark.parametrize("change, says", [
    (cheaper, "prices out of order"), (day_lost, "sessions without a table"), (contract_lost, "sessions without four contracts"),
    (other_settlement, "yesterday's settlement differs"), (ended_early, "not traded up to their last day"), (began_late, "sessions without a table"),
    (no_open_interest, "a figure is missing"), (no_volume, "a figure is missing"), (no_high, "a figure is missing"),
    (no_settlement_before, "a figure is missing"), (ended_elsewhere, "settled away from the index")])
def test_each_gate_of_the_futures_sees_its_fault(raw: Path, change, says: str) -> None:
    sessions, files = CALENDAR[CALENDAR <= END], program.read(raw)
    rows, indexes = program.futures_of(files, END, CALENDAR), program.indexes_of(files, sessions)
    assert not program.check_futures(rows, sessions, indexes)["IF"][2010]["wrong"]
    assert says in program.check_futures(change(rows), sessions, indexes)["IF"][2010]["wrong"]


def test_a_year_or_a_product_without_any_row_does_not_pass_unseen(raw: Path, monkeypatch) -> None:
    files, sessions = program.read(raw), CALENDAR[CALENDAR <= "2011-02-28"]
    rows, indexes = program.futures_of(files, END, CALENDAR), program.indexes_of(files, sessions)
    monkeypatch.setitem(program.PRODUCTS, "IH", (300, "000016", "2010-06-01"))
    gates = program.check_futures(rows, sessions, indexes)
    assert {(name, year): found["verdict"] for name, years in gates.items() for year, found in years.items()} == dict.fromkeys([("IF", 2010), ("IF", 2011), ("IH", 2010), ("IH", 2011)], "FAIL")
    assert gates["IH"][2010]["wrong"]["sessions without a table"][0] == "2010-06-01"


@pytest.mark.parametrize("change, says", [
    (lambda rows: rows[rows["trade_date"] != "2010-05-12"], "sessions without a level"),
    (lambda rows: rows.assign(total_return_close=rows["close"]), "dividends of the year"),
    (lambda rows: rows.assign(total_return_close=rows["total_return_close"].where(rows["trade_date"] < "2010-05-12", rows["close"])), "days on which dividends take away"),
    (lambda rows: rows.assign(close=rows["close"] + 0.1, total_return_close=rows["total_return_close"] * (1 + 0.1 / rows["close"])), "days on which the other copy differs")])
def test_each_gate_of_the_indexes_sees_its_fault(raw: Path, change, says: str) -> None:
    sessions = CALENDAR[CALENDAR <= END]
    copy = pd.DataFrame({"symbol": "sh000300", "observation_date": sessions, "close": [level(day) for day in sessions]})
    rows = program.indexes_of(program.read(raw), sessions)
    assert not program.check_indexes(rows, sessions, copy)["000300"][2010]["wrong"]
    assert says in program.check_indexes(change(rows), sessions, copy)["000300"][2010]["wrong"]


@pytest.mark.parametrize("wrong", [
    {"201005.zip": archive("201005")[:-200]}, {"201005.zip": None}, {"201005.zip": b"<html>error</html>"}, {"201005.zip": archive("201004")},
    {"201005.zip": archive("201005", name="../{:%Y%m%d}_1.csv")}, {"201006.zip": archive("201006", last=pd.Timestamp("2010-06-10"))}, {"H00905": b'{"code":"500","data":null}'},
    {"H00905": answer("H00300")}])
def test_a_file_that_is_not_whole_is_not_kept_and_asked_for_again(tmp_path: Path, wrong: dict, capsys) -> None:
    raw = tmp_path / "raw"
    assert program.fetch(raw, END, Publisher(wrong), CALENDAR) == 1
    assert "1 files failed, 12 are here" in capsys.readouterr().out
    again = Publisher()
    assert program.fetch(raw, END, again, CALENDAR) == 0 and len(again.asked) == 1 and next(iter(wrong)) in again.asked[0]


def test_a_month_that_was_not_over_is_asked_for_again(tmp_path: Path) -> None:
    raw, early = tmp_path / "raw", pd.Timestamp("2010-06-10")
    first = Publisher({"201006.zip": archive("201006", last=early), **{code: answer(code, early) for index in program.INDEXES for code in (index, f"H{index[1:]}")}})
    assert program.fetch(raw, early, first, CALENDAR) == 0
    later = Publisher()
    assert program.fetch(raw, END, later, CALENDAR) == 0
    assert [url for url in later.asked if "cffex" in url] == [program.ARCHIVE.format("201006")]


def test_a_publisher_that_refuses_is_not_asked_again(tmp_path: Path, capsys) -> None:
    for refuses in ("ENTITLEMENT", "RATE_LIMITED"):
        site = Publisher(refuses=refuses)
        assert program.fetch(tmp_path / "raw", END, site, CALENDAR) == 1 and len(site.asked) == 1
        assert "The site refuses: nothing more is asked, 0 files are here" in capsys.readouterr().out


def test_a_site_that_does_not_answer_three_times_in_a_row_is_left_alone(tmp_path: Path, capsys) -> None:
    down = Publisher(refuses="TRANSIENT")
    assert program.fetch(tmp_path / "raw", END, down, CALENDAR) == 1 and len(down.asked) == 3
    assert "no answer to 3 files in a row: nothing more is asked, 0 files are here" in capsys.readouterr().out


def test_files_that_are_not_there_do_not_keep_the_others_away(tmp_path: Path, capsys) -> None:
    site = Publisher({"cffex": None})
    assert program.fetch(tmp_path / "raw", END, site, CALENDAR) == 1 and len(site.asked) == 13
    assert "3 files failed, 10 are here" in capsys.readouterr().out


def test_a_file_can_be_asked_for_again_by_name(raw: Path, capsys) -> None:
    site = Publisher()
    assert program.fetch(raw, END, site, CALENDAR, ["cffex/201005.zip"]) == 0 and [url[-10:] for url in site.asked] == ["201005.zip"]
    assert program.fetch(raw, END, site, CALENDAR, ["cffex/209905.zip"]) == 2 and "no such file: cffex/209905.zip" in capsys.readouterr().out


def test_what_an_archive_says_of_its_size_is_not_believed(monkeypatch) -> None:
    monkeypatch.setattr(program, "LARGEST", 100)
    with pytest.raises(ValueError, match="20100503_1.csv holds more than 100 bytes"):
        program.tables(archive("201005"), "201005")


def test_an_archive_that_understates_its_size_does_not_fill_the_memory(monkeypatch) -> None:
    monkeypatch.setattr(program, "LARGEST", 100)
    size, body = 30_000_000, io.BytesIO()
    with zipfile.ZipFile(body, "w", zipfile.ZIP_DEFLATED) as file:
        file.writestr("20100503_1.csv", bytes(size))
    forged = body.getvalue().replace(size.to_bytes(4, "little"), (50).to_bytes(4, "little"))
    tracemalloc.start()
    try:
        with pytest.raises(zipfile.BadZipFile):
            program.tables(forged, "201005")
        assert tracemalloc.get_traced_memory()[1] < size / 10
    finally:
        tracemalloc.stop()


def test_a_build_needs_every_file_and_a_calendar_that_reaches_far_enough(raw: Path, tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit, match="the trading calendar ends on 2010-09-30, before IF1012 does"):
        program.build(raw, tmp_path / "out", END, CALENDAR[CALENDAR <= "2010-09-30"], None)
    book = raw / "files.json"
    book.write_text(json.dumps({name: note for name, note in json.loads(book.read_text()).items() if name != "csi/H00905.json"}))
    assert program.build(raw, tmp_path / "out", END, CALENDAR, None) == 2 and "not fetched: csi/H00905.json" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_a_changed_file_is_refused(raw: Path) -> None:
    (raw / "csi/000300.json").write_bytes(answer("H00300"))
    with pytest.raises(SystemExit, match="is not the file that was fetched"):
        program.read(raw)


def test_it_asks_nobody_without_the_flag_and_no_day_that_is_not_out(tmp_path: Path, capsys) -> None:
    path = tmp_path / "calendar.parquet"
    pd.DataFrame({"trade_date": CALENDAR, "is_open": True}).to_parquet(path)
    assert program.main(["fetch", "--end", "2010-06-30", "--calendar", str(path)]) == 2 and "--allow-network" in capsys.readouterr().out
    assert program.main(["build", "--end", "2010-06-18", "--calendar", str(path)]) == 2 and "a session whose tables are out" in capsys.readouterr().out
