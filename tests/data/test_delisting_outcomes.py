"""The table of what holders got when a stock left the exchange."""
from __future__ import annotations

import copy
import json

import pandas as pd
import pytest

from quantagent.data.ashare import delisting_outcomes as table

SOURCE = {"title": "t", "date": "2026-10-13", "url": "http://static.cninfo.com.cn/finalpage/x.PDF", "sha256": "a" * 64, "quote": "q"}
GOOD = {
    "schema": "delisting_outcomes/1", "register": {"delistings": 4, "from": "2012-01-01"}, "counts": {"absorbed": 1, "cash_exit": 1, "worthless_rule": 1, "unknown": 1},
    "outcomes": [
        {"symbol": "601059.SH", "kind": "absorbed", "last_trading_day": "2026-09-14", "delisting_day": "2026-10-19", "acquirer": "601995.SH",
         "ratio": 0.5, "new_shares_trade_from": "2026-10-26", "sources": [SOURCE]},
        {"symbol": "000666.SZ", "kind": "cash_exit", "last_trading_day": "2023-08-31", "delisting_day": "2023-10-26", "price": 9.0, "currency": "CNY",
         "offer_from": "2023-09-01", "offer_to": "2023-09-08", "sources": [SOURCE]},
        {"symbol": "002731.SZ", "kind": "worthless_rule", "last_trading_day": "2026-11-12", "delisting_day": "2026-11-13"},
        {"symbol": "200016.SZ", "kind": "unknown", "last_trading_day": None, "delisting_day": "2026-10-23", "note": "no bar on disk"}]}


def write(tmp_path, **changes):
    said = copy.deepcopy(GOOD)
    said["outcomes"][0].update(changes)
    path = tmp_path / "table.json"
    path.write_text(json.dumps(said))
    return path


def test_the_shipped_table_classifies_every_delisting_once():
    rows = table.load_delisting_outcomes()
    said = json.loads(table.TABLE.read_text(encoding="utf-8"))
    assert len(rows) == said["register"]["delistings"] == sum(said["counts"].values()) and rows["symbol"].is_unique
    assert rows["delisting_day"].min() >= pd.Timestamp(said["register"]["from"])
    # The share of the last close is arithmetic on what the row says.
    for row in rows[rows["value_over_last_close"].notna()].itertuples():
        value = row.price if row.kind == table.CASH_EXIT else row.ratio * row.acquirer_close["close"]
        assert value / row.last_close == pytest.approx(row.value_over_last_close, abs=1e-4), row.symbol
    # Outside ten per cent of the last close somebody has read the document again and says why.
    off = rows[rows["value_over_last_close"].sub(1).abs() > 0.10]
    assert off["note"].fillna("").ne("").all(), off["symbol"].tolist()


@pytest.mark.parametrize("changes,problem", [
    ({"symbol": "000666.SZ"}, "listed twice"), ({"kind": "merged"}, "kind"), ({"ratio": None}, "no ratio"), ({"ratio": -1}, "no ratio"),
    ({"acquirer": None}, "no ratio or acquirer"), ({"last_trading_day": "2026-10-20"}, "traded after"),
    ({"new_shares_trade_from": "2026-09-14"}, "exchanged before"), ({"sources": []}, "no document"),
    ({"sources": [{**SOURCE, "sha256": "short"}]}, "no document"), ({"sources": [{**SOURCE, "quote": ""}]}, "no document"),
    ({"offer_from": "2026-09-20", "offer_to": "2026-09-18"}, "offer ends"), ({"kind": "worthless_rule"}, "counts"),
    ({"kind": "worthless_rule"}, "wrong kind"), ({"price": 3.0}, "wrong kind"),
    ({"delisting_day": "1990-12-19", "last_trading_day": None, "new_shares_trade_from": None}, "before the register")])
def test_a_table_that_contradicts_itself_is_refused(tmp_path, changes, problem):
    table.load_delisting_outcomes(write(tmp_path))
    with pytest.raises(ValueError, match=problem):
        table.load_delisting_outcomes(write(tmp_path, **changes))


def test_what_one_share_was_worth_on_the_day_it_is_written_off(tmp_path):
    outcomes = table.load_delisting_outcomes(write(tmp_path))
    day = pd.Timestamp("2026-10-20")
    closes = pd.DataFrame({"symbol": "601995.SH", "trade_date": pd.to_datetime(["2026-10-19", "2026-10-20", "2026-10-21"]), "close": [30.0, 31.0, 99.0]})
    off = pd.DataFrame({"symbol": ["601059.SH", "000666.SZ", "002731.SZ", "200016.SZ", "600001.SH"], "trade_date": day})
    got = table.exit_values(outcomes, off, closes)
    assert {s: v["value_per_share"] for s, v in got.items()} == {
        "601059.SH": 15.5, "000666.SZ": 9.0, "002731.SZ": 0.0, "200016.SZ": None, "600001.SH": None}      # the next close is not known yet
    assert got["601059.SH"]["acquirer_close"] == ["2026-10-20", 31.0] and got["600001.SH"]["kind"] == "unknown"
    assert table.exit_values(outcomes, off.head(1), closes.iloc[:0])["601059.SH"]["value_per_share"] is None
    dollars = table.exit_values(outcomes.assign(currency="HKD"), off.iloc[[1]], closes)["000666.SZ"]
    assert dollars["value_per_share"] is None and dollars["currency"] == "HKD"


def test_the_table_and_the_register_are_compared_by_name_and_day(tmp_path):
    outcomes = table.load_delisting_outcomes(write(tmp_path))
    register = outcomes.set_index("symbol")["delisting_day"]
    assert not any(table.against_register(outcomes, register).values())
    other = pd.concat([register.drop("002731.SZ").replace(pd.Timestamp("2026-10-23"), pd.Timestamp("2026-10-24")),
                       pd.Series({"600001.SH": pd.Timestamp("2026-12-01")})])
    assert table.against_register(outcomes, other) == {
        "never_delisted": ["002731.SZ"], "not_in_the_table": ["600001.SH"], "other_day": ["200016.SZ"]}


def test_the_shipped_table_is_the_register_and_its_documents():
    """On the machine that holds them: the register copy and every notice have the hash the table states."""
    import hashlib

    from quantagent.config.paths import quant_paths

    said = json.loads(table.TABLE.read_text(encoding="utf-8"))
    root = quant_paths().data_root
    if not (root / said["register"]["path"]).exists():
        pytest.skip("the notices are not on this machine")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest(root / said["register"]["path"]) == said["register"]["sha256"]
    register = pd.read_parquet(root / said["register"]["path"]).set_index("symbol")["effective_start"]
    register = register[register >= said["register"]["from"]]
    assert not any(table.against_register(table.load_delisting_outcomes(), register).values())
    sources = [s for row in said["outcomes"] for s in row.get("sources", [])]
    assert len(sources) > 100
    for source in sources:
        name = source["url"].split("cninfo.com.cn/")[1].replace("/", "_")
        assert digest(root / "u0/delisting_outcomes/documents" / name) == source["sha256"], source["url"]
