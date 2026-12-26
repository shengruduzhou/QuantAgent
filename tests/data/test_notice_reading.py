"""Settling what a notice says from three readers, and counting what the program got wrong: made-up answers only."""
from __future__ import annotations

from decimal import Decimal
import json
import sys

import pandas as pd
import pytest

from quantagent.data.manifest import hash_file
from scripts import u0_notice_reading as reading

NONE, DIM = reading.ABSENT, reading.UNCLEAR


def part(kind="preview", end="2019-12-31", lower=NONE, upper=NONE, low=NONE, high=NONE, of="none", prior=NONE, adjusted=NONE) -> dict:
    return {"kind": kind, "period_end": end, "lower": lower, "upper": upper, "change_lower": low, "change_upper": high,
            "change_of": of, "prior": prior, "prior_adjusted": adjusted}


def read(*parts: dict) -> dict:
    return reading.parts_of({"number": 1, "parts": list(parts)})


def row(kind="preview", end="2019-12-31", lower=None, upper=None, prior=None, status="OK", **more) -> pd.Series:
    return pd.Series({"document_id": "7", "symbol": "000001.SZ", "ann_date": pd.Timestamp("2020-01-20"), "kind": kind, "report_period": pd.Timestamp(end) if end else pd.NaT,
                      "lower": lower, "upper": upper, "prior_profit": prior, "quality_status": status} | more, dtype=object)


def judged(given: pd.Series, *parts: dict, reported: float | None = None) -> str | None:
    return reading.fault(given, reading.settle(read(*parts), read(*parts), None), reported)


@pytest.mark.parametrize("cell, value, half", [
    ("3,000万元", "30000000", "5000"), ("-3,000.5万元", "-30005000", "500"), ("1.2亿元", "120000000", "5000000"), ("−12元", "-12", "1"),
    ("123,456.78 元", "123456.78", "1"), ("30%", "30", "0.5"), ("-12.5%", "-12.5", "0.05"), ("５００万元", "5000000", "5000")])
def test_a_figure_keeps_the_precision_it_was_printed_in(cell, value, half):
    got = reading.figure(cell)
    assert (got.value, got.half) == (Decimal(value), Decimal(half))


@pytest.mark.parametrize("cell", ["3000", "约3000万元", "", "3000万", "3000万美元", "0"])
def test_a_cell_without_its_unit_is_refused(cell):
    with pytest.raises(SystemExit):
        reading.figure(cell)


def test_figures_are_the_same_at_two_precisions_and_an_unread_cell_agrees_with_nothing():
    f = reading.figure
    assert reading.same(f("3,000万元"), f("30,004,512元")) and reading.finer(f("3,000万元"), f("30,004,512元")) == f("30,004,512元")
    assert not reading.same(f("3,000万元"), f("30,006,000元")) and not reading.same(f("30%"), f("30元"))
    assert reading.same(NONE, NONE) and not reading.same(DIM, DIM) and not reading.same(NONE, f("1元"))


@pytest.mark.parametrize("given, wrong", [
    (row(lower=3e7, upper=5e7), None), (row(lower=3e7 + 4000, upper=5e7), None), (row(lower=3.001e7, upper=5e7), "lower"),
    (row(lower=3e7, upper=6e7), "upper"), (row(lower=3e7, upper=None, status="ONE_SIDED"), "upper"),
    (row(kind="flash", lower=3e7, upper=5e7), "kind"), (row(end="2019-09-30", lower=3e7, upper=5e7), "period"),
    (row(lower=3e7, upper=5e7, prior=1.1e7), None), (row(lower=3e7, upper=5e7, prior=1.0512e7), None), (row(lower=3e7, upper=5e7, prior=2e7), "prior_profit"),
    # what the program itself calls unread is no wrong figure; its kind and its period still count
    (row(status="TEXT_ONLY"), None), (row(status="TEXT_ONLY", end="2018-12-31"), "period"), (row(status="NO_TABLE", kind="flash"), "kind"),
    (row(status="NO_PERIOD", end=None), None)])
def test_what_counts_as_wrong(given, wrong):
    assert judged(given, part(lower="3,000万元", upper="5,000万元", prior="1,100万元"), reported=1.0512e7) == wrong


def test_a_figure_that_the_notice_does_not_print_or_nobody_can_read_is_wrong():
    assert judged(row(lower=None, upper=-5e7, status="ONE_SIDED"), part(upper="-5,000万元")) is None
    assert judged(row(lower=-6e7, upper=-5e7), part(upper="-5,000万元")) == "lower: the notice prints none"
    assert judged(row(lower=1.0, upper=5e7), part(lower=DIM, upper="5,000万元")) == "lower: the notice cannot be read with certainty"
    assert judged(row(lower=5e7, upper=5e7), part(kind="neither", end="")) == "kind"


@pytest.mark.parametrize("printed, prior, lower, upper", [
    (dict(low="55%", high="65%", of="profit"), 1e7, 1.55e7, 1.65e7), (dict(low="-50%", high="-30%", of="profit"), 1e7, 5e6, 7e6),
    (dict(low="100%", high="150%", of="profit"), -1e7, 0.0, 5e6),                       # a profit that rises out of a loss
    (dict(low="-50%", high="-30%", of="loss"), -1e7, -7e6, -5e6), (dict(low="20%", high="40%", of="loss"), -1e7, -1.4e7, -1.2e7),
    (dict(low="13,136万元", high="17,178万元", of="profit"), 101_046_700.0, 232_406_700.0, 272_826_700.0),
    (dict(low="100万元", high="300万元", of="loss"), -1e7, -1.3e7, -1.1e7), (dict(high="-50%", of="profit"), 1e7, None, 5e6)])
def test_bounds_follow_from_a_printed_change(printed, prior, lower, upper):
    told = part(**printed)
    assert judged(row(lower=lower, upper=upper, prior=prior), told, reported=prior) is None
    assert judged(row(lower=lower, upper=upper * 1.002 + 10, prior=prior), told, reported=prior) == "upper"


def test_the_third_reader_decides_cell_by_cell_and_never_adds_a_reading_of_its_own():
    one, other = read(part(lower="3,000万元", upper="5,000万元")), read(part(lower="3,000万元", upper="6,000万元"))
    assert reading.disputed(one, other) and not reading.disputed(one, one)
    key = ("preview", "2019-12-31")
    assert reading.settle(one, other, one)[key]["upper"] == reading.figure("5,000万元")
    assert reading.settle(one, other, read(part(lower="3,000万元", upper="7,000万元")))[key]["upper"] == DIM
    alone = read(part(end="2019-09-30", lower="1万元", upper="1万元"))
    assert set(reading.settle(one, alone, one)) == {key} and reading.settle(one, alone, read(part(kind="neither", end=""))) == {}
    assert reading.fault(row(lower=3e7, upper=5e7), {}, None) and reading.fault(row(status="TEXT_ONLY"), {}, None) is None


def test_readers_agree_when_only_cells_that_do_not_count_differ():
    amount = dict(lower="3,000万元", upper="5,000万元")
    assert not reading.disputed(read(part(**amount)), read(part(**amount, low="10%", high="20%", of="profit")))
    assert reading.disputed(read(part(low="10%", high="20%", of="profit")), read(part(low="10%", high="20%", of="loss")))
    assert reading.disputed(read(part(**amount, prior="1万元")), read(part(**amount)))
    assert reading.disputed(read(part(lower=DIM, upper="1万元")), read(part(lower=DIM, upper="1万元")))


@pytest.mark.parametrize("read_ones, wrong, passed", [(300, 6, True), (300, 7, False), (293, 5, True), (293, 6, False), (260, 5, False), (192, 3, True), (155, 0, False)])
def test_the_limit_falls_with_the_number_of_notices_read(read_ones, wrong, passed):
    key = pd.DataFrame([row(lower=1e7 + (n < wrong) * 1e6, upper=1e7 + (n < wrong) * 1e6, status="OK" if n < read_ones else "TEXT_ONLY") for n in range(300)])
    said = read(part(lower="1,000万元", upper="1,000万元"))
    reported = pd.DataFrame({"symbol": ["000001.SZ"], "report_period": pd.to_datetime(["2018-12-31"]), "available_at": pd.to_datetime(["2019-04-01"]), "net_profit_parent": [5e6]})
    got = reading.count(key, {n: reading.settle(said, said, None) for n in range(1, 301)}, reported)
    assert (got["passed"], got["wrong_count"], got["read"], got["not_read_though_printed"]) == (passed, wrong, read_ones, 300 - read_ones)


def test_last_years_profit_counts_as_known_only_from_the_day_it_was_published():
    key = pd.DataFrame([row(lower=1e7, upper=1e7, prior=5e6)])
    said = {1: read(part(lower="1,000万元", upper="1,000万元", prior="700万元"))}
    for day, wrong in (("2020-01-20", 0), ("2020-01-21", 1)):
        reported = pd.DataFrame({"symbol": ["000001.SZ"], "report_period": pd.to_datetime(["2018-12-31"]), "available_at": pd.to_datetime([day]), "net_profit_parent": [5e6]})
        got = reading.count(key, said, reported)
        assert (got["wrong_count"], got["prior_only_as_first_reported"]) == (wrong, 1)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Thirty notices whose second reader misreads notice 3, and a program that misreads notice 5."""
    monkeypatch.setattr(reading, "SIZE", 30)
    monkeypatch.setattr(reading, "LIMITS", ((30, 1),))
    monkeypatch.setattr(reading, "TEXT", tmp_path / "rules.md")
    monkeypatch.setattr(reading, "uncommitted", lambda *paths: "")
    table = tmp_path / "v1"
    table.mkdir()
    pd.DataFrame([row(lower=n * 1e4, upper=n * 1e4 + (n == 5) * 1e6, document_id=str(n)) for n in range(1, 31)]).to_parquet(table / "sample_key.parquet", index=False)
    pd.DataFrame({"symbol": ["000001.SZ"], "report_period": pd.to_datetime(["2018-12-31"]), "available_at": pd.to_datetime(["2019-04-01"]), "net_profit_parent": [5e6]}).to_parquet(tmp_path / "reported.parquet")
    (tmp_path / "sample.jsonl").write_text("".join(json.dumps({"number": n, "document_id": str(n), "document_url": f"{n}.PDF", "symbol": "000001.SZ", "ann_date": "2020-01-20",
                                                              "title": "业绩预告", "text": f"正文{n}"}, ensure_ascii=False) + "\n" for n in range(1, 31)), "utf-8")
    for name, slip in (("one", 0), ("other", 3), ("last", 0)):
        (tmp_path / f"{name}.json").write_text(json.dumps([{"number": n, "parts": [part(lower=f"{n + (n == slip)}万元", upper=f"{n + (n == slip)}万元")]} for n in range(1, 31)]), "utf-8")

    def run(command: str, *names: str, **more) -> None:
        said = [str(tmp_path / f"{name}.json") for name in names]
        monkeypatch.setattr(sys, "argv", ["reading", command, *(["--answers", *said] if said else []), "--sample", str(tmp_path / "sample.jsonl"), "--table", str(table),
                                          "--reported", str(tmp_path / "reported.parquet"), *[x for k, v in more.items() for x in (f"--{k}", str(v))]])
        reading.main()
    return tmp_path, run


def test_the_sheets_show_the_notices_and_the_rules_only(world, capsys):
    folder, run = world
    run("sheets", out=folder / "sheets", each=20)
    assert json.loads(capsys.readouterr().out) == [[*range(1, 21)], [*range(21, 31)]]
    assert sorted(path.name for path in (folder / "sheets").iterdir()) == ["README.txt", "part_01.txt", "part_02.txt"]
    assert "正文7\n" in (folder / "sheets/part_01.txt").read_text("utf-8")


def test_the_third_reader_gets_the_disputed_notice_among_twenty_others(world, capsys):
    folder, run = world
    run("third", "one", "other", out=folder / "third", each=50)
    told, last = capsys.readouterr().out.splitlines()
    wanted = json.loads(told)[0]
    assert 3 in wanted and len(wanted) == 21 and wanted != sorted(wanted) and last == "the two readers differ on 1 of 30 notices"
    (folder / "other.json").write_text("[]", "utf-8")
    with pytest.raises(SystemExit, match="all 30 notices"):
        run("third", "one", "other", out=folder / "again")


def test_the_sample_is_counted_once_and_only_for_answers_named_in_the_text(world, monkeypatch):
    folder, run = world
    (folder / "rules.md").write_text("", "utf-8")
    with pytest.raises(SystemExit, match="sha256"):
        run("judge", "one", "other", "last")
    (folder / "rules.md").write_text(" ".join(hash_file(folder / f"{name}.json") for name in ("one", "other", "last")), "utf-8")
    monkeypatch.setattr(reading, "uncommitted", lambda *paths: " M rules.md")
    with pytest.raises(SystemExit, match="not committed"):
        run("judge", "one", "other", "last")
    monkeypatch.setattr(reading, "uncommitted", lambda *paths: "")
    with pytest.raises(SystemExit) as end:
        run("judge", "one", "other", "last")
    result = json.loads((folder / "v1/reading/result.json").read_text("utf-8"))
    assert end.value.code == 0 and result["passed"] and list(result["wrong"]) == ["5"] and result["notices_apart"] == 1
    assert result["undisputed_read_by_the_third"] == 29 and result["third_reader_differs_on_undisputed"] == 0
    with pytest.raises(SystemExit, match="counted once"):
        run("judge", "one", "other", "last")


def test_a_key_of_another_sample_is_refused(world):
    folder, run = world
    (folder / "rules.md").write_text(" ".join(hash_file(folder / f"{name}.json") for name in ("one", "other", "last")), "utf-8")
    lines = (folder / "sample.jsonl").read_text("utf-8").splitlines()
    (folder / "sample.jsonl").write_text("\n".join([lines[1], lines[0], *lines[2:]]), "utf-8")
    with pytest.raises(SystemExit, match="one sample"):
        run("judge", "one", "other", "last")
    assert not (folder / "v1/reading").exists()
