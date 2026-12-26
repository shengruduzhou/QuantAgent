"""The valuation of the two forward books, on made-up lists and prices of days before the blinded windows.

Every price is 10 CNY unless a test says otherwise, so what a book gains on a day is what the event of that day paid.
"""
from __future__ import annotations

import hashlib
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import delisting_outcomes as O
from quantagent.data.ashare import forward_execution as P
from quantagent.research import fund_value as V
from quantagent.research.trial_ledger import TrialLedger
from scripts import fund_forward_value as app

NAMES = [f"{600000 + i}.SH" for i in range(30)] + [f"{i:06d}.SZ" for i in range(1, 31)]
SMALL, LEAVER, BUYER = NAMES[:12], NAMES[3], "601999.SH"
CALENDAR = pd.bdate_range("2024-08-01", "2025-08-29")
SIGNALS = {m: CALENDAR[CALENDAR.to_period("M") == m].max() for m in ("2024-10", "2024-11", "2024-12", "2025-01", "2025-02", "2025-03", "2025-04", "2025-05")}
SAID = {"id": "forward-book-view", "answered": "2025-01-02", "answer": "同意"}


def day(text: str) -> pd.Timestamp:
    return pd.Timestamp(text)


def after(when, n: int = 1) -> pd.Timestamp:
    return CALENDAR[CALENDAR.get_loc(day(when)) + n]


def bars(names=(*NAMES, BUYER), first: str = "2024-10-01") -> pd.DataFrame:
    days = CALENDAR[CALENDAR >= first]
    f = pd.DataFrame({"symbol": np.repeat(list(names), len(days)), "trade_date": np.tile(days, len(names))})
    return f.assign(
        open=10.0, high=10.0, low=10.0, close=10.0, volume=5e8, amount=5e9, amount_measured=True, available_at=f["trade_date"] + pd.Timedelta(hours=17),
        adjustment_method="none", adjust_factor=1.0, is_suspended=False, is_st=False, is_limit_up=False, is_limit_down=False, suspension_status="FALSE",
        st_status="FALSE", limit_up_status="FALSE", limit_down_status="FALSE", gap_classification="TRADED", ca_cash_per_share=0.0, ca_share_ratio=0.0,
        ca_basis="", delisting_writeoff=False, serving_provider="tickflow", amount_source="measured", buy_excluded=False, buy_excluded_reason="")


def rows(f: pd.DataFrame, symbol: str, first=None, last=None) -> pd.Series:
    d = f["trade_date"]
    return f["symbol"].eq(symbol) & d.ge(day(first or "2000-01-01")) & d.le(day(last or "2100-01-01"))


def halt(f: pd.DataFrame, where: pd.Series) -> None:
    f.loc[where, ["volume", "amount"]] = 0.0
    f.loc[where, "is_suspended"] = True
    f.loc[where, ["suspension_status", "limit_up_status", "limit_down_status", "gap_classification"]] = ["TRUE", "NOT_TRADED", "NOT_TRADED", "SUSPENDED"]


def price(f: pd.DataFrame, where: pd.Series, value: float) -> None:
    f.loc[where, ["open", "high", "low", "close"]] = value


def leave(f: pd.DataFrame, symbol: str, last: pd.Timestamp, delisted: pd.Timestamp) -> pd.DataFrame:
    """What the panel builder writes: halted to the delisting day, one DELISTED row on the session after, then nothing."""
    gone = after(delisted)
    halt(f, rows(f, symbol, after(last), gone))
    f.loc[rows(f, symbol, gone, gone), ["gap_classification", "delisting_writeoff"]] = ["DELISTED", True]
    return f[~rows(f, symbol, after(gone))].reset_index(drop=True)


def outcome(kind: str, symbol: str = LEAVER, **more) -> dict:
    source = {"title": "t", "date": "2024-12-02", "url": "u", "sha256": "0" * 64, "quote": "q"}
    return {"symbol": symbol, "kind": kind, "last_trading_day": "2024-12-10", "delisting_day": "2024-12-17", "sources": [source]} | more


class World:
    """A desk of the forward book in a folder: ledger, lists, register, outcomes, panel."""

    def __init__(self, root, monkeypatch):
        self.root, self.monkeypatch = root, monkeypatch
        self.bars, self.outcomes, self.missing, self.differ, self.lists = bars(), [], [], [], {}
        self.unlisted, self.said, self.seen = [], dict(SAID), []
        book = root / "paper"
        for name, value in {"BOOK": book, "DATA": root, "U0": root / "u0", "sessions": lambda: CALENDAR, "now": self.now, }.items():
            monkeypatch.setattr(app.book, name, value)
        monkeypatch.setattr(app, "standing", lambda: {"versions": {}, "record_hash": "p" * 64, "code": self.proof or self.any_code()})
        monkeypatch.setattr(app, "decision", lambda: self.said)
        monkeypatch.setattr(app.delisting_outcomes, "TABLE", root / "outcomes.json")
        monkeypatch.setattr(app.delisting_outcomes, "load_delisting_outcomes", lambda: O_LOAD(root / "outcomes.json"))
        (root / "u0/pit").mkdir(parents=True)
        pd.DataFrame({"trade_date": CALENDAR, "is_open": True}).to_parquet(root / "u0/pit/trading_calendar.parquet")
        self.bars_status, self.notices = "COMPLETE", app.hash_file(app.NOTICES)
        self.proof, self.clock = None, pd.Timestamp("2025-09-10 12:00", tz="Asia/Shanghai")
        real = app.simulate

        def simulate(*args):
            self.seen.append(real(*args))
            return self.seen[-1]
        monkeypatch.setattr(app, "simulate", simulate)
        for month in SIGNALS:
            self.lists[month] = {"strategy": SMALL, "benchmark": NAMES}

    @staticmethod
    def any_code():
        class Anything(dict):
            def __ne__(self, other):
                return False
        return Anything()

    def now(self):
        self.clock += pd.Timedelta(seconds=1)
        return self.clock

    def write_ledger(self, *, untimed=(), late=(), silent=()):
        for month, names in self.lists.items():
            signal, folder = SIGNALS[month], app.book.BOOK / "lists" / month
            folder.mkdir(parents=True)
            for which, stocks in names.items():
                pd.DataFrame({"symbol": stocks, "trade_date": signal, "alpha_score": 0.0}).to_parquet(folder / f"{which}.parquet", index=False)
            digests = {w: app.hash_file(folder / f"{w}.parquet") for w in names}
            deadline = "2000-01-01T00:00:00+00:00" if month in late else "2999-01-01T00:00:00+00:00"
            self.record("list", month, signal, {"practice": False, "folder": f"lists/{month}", "sha256": digests, "deadline": deadline}, "MADE ON TIME")
            if month not in silent:
                self.record("pushed", month, signal, {}, f"OUTSIDE TIME {'AFTER' if month in untimed else 'BEFORE'} THE OPENING")

    @staticmethod
    def record(kind, name, signal, metrics, verdict):
        TrialLedger(app.book.BOOK / "ledger.jsonl").record_trial(app.book.FAMILY, f"{app.book.RUN_ID}:{kind}:{name}", "test", "c" * 40, "h", {
            "signal": str(signal.date())}, metrics, verdict, trials=0)

    def write_panel(self) -> None:
        folder = self.root / f"u0/panel/extended/2025-08-29/execution_v{len(list(self.root.glob('u0/panel/extended/*/*'))) + 1}"
        folder.mkdir(parents=True)
        missing = pd.DataFrame(self.missing, columns=["symbol", "trade_date", "what"]).astype({"trade_date": "datetime64[ns]"})
        differ = pd.DataFrame(self.differ, columns=["symbol", "trade_date", "check", "ours", "published"]).astype({"trade_date": "datetime64[ns]"})
        self.bars.to_parquet(folder / P.PANEL_FILE, index=False)
        missing.to_parquet(folder / P.MISSING_FILE)
        differ.to_parquet(folder / P.DIFFERENCES_FILE)
        manifest = {"dataset": P.DATASET, "window": ["2024-10-01", "2025-08-29"], "without_listing_date": self.unlisted, "bars_status": self.bars_status,
                    "not_compared": [], "distributions_from_notices": {"table_sha256": self.notices}, "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.iterdir()}}
        manifest["status"] = "INCOMPLETE" if P.gaps(missing, differ, manifest) else "COMPLETE"
        (folder / P.MANIFEST_FILE).write_text(json.dumps(manifest))
        table = [*self.outcomes, outcome("worthless_rule", "600998.SH")]
        kinds = pd.Series([o["kind"] for o in table]).value_counts().to_dict()
        (self.root / "outcomes.json").write_text(json.dumps({"schema": O.SCHEMA, "outcomes": table, "counts": kinds, "register": {
            "from": "2020-01-01", "delistings": len(table)}}))

    def value(self, month: str, **ledger) -> dict:
        self.seen.clear()
        if not (app.book.BOOK / "ledger.jsonl").exists():
            self.write_ledger(**ledger)
        self.write_panel()
        app.cmd_value(SimpleNamespace(month=month, panel=None))
        return json.loads(sorted((app.book.BOOK / "value").glob(f"{month}_*"))[-1].joinpath("result.json").read_text())

    def refuses(self, month: str, *words: str, **ledger) -> str:
        with pytest.raises(app.Refused) as said:
            self.value(month, **ledger)
        assert all(word in str(said.value) for word in words), str(said.value)
        assert not list(app.book.BOOK.glob("value/*")) and not list(app.book.BOOK.glob("value/.*")), "something was kept"
        assert [e["verdict"] for e in app.entries(app.value_ledger(), "value")] == []
        return str(said.value)

    def gain(self, which: str = "strategy") -> pd.Series:
        """What the book gained on each day, its orders of the day aside."""
        nav = self.seen[0][which]["nav"]
        step = nav.diff().iloc[1:]
        return step[step.abs() > 1e-3]

    def shares(self, symbol: str, which: str = "strategy") -> float:
        """Held after the first two lists."""
        t = self.seen[0][which]["trades"]
        t = t[t["symbol"].eq(symbol) & (t["trade_date"] <= "2024-12-10")]
        return float((t["filled_quantity"] * np.where(t["side"].eq("buy"), 1, -1)).sum())


O_LOAD = O.load_delisting_outcomes


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refused(*args, **kwargs):
        raise AssertionError("a test reached for the network")
    monkeypatch.setattr(socket, "getaddrinfo", refused)


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def test_an_absorbed_stock_becomes_shares_of_its_acquirer(world):
    world.lists = {"2024-10": world.lists["2024-10"], "2024-12": {k: [n for n in v if n != LEAVER] for k, v in world.lists["2024-10"].items()}}
    world.lists["2024-11"] = world.lists["2024-10"]
    world.lists = dict(sorted(world.lists.items()))
    f = world.bars
    f.loc[rows(f, LEAVER, "2024-12-12", "2024-12-12"), "ca_cash_per_share"] = 0.3           # its own dividend while frozen
    price(f, rows(f, BUYER), 24.0)
    f.loc[rows(f, BUYER, "2024-12-12", "2024-12-12"), "ca_cash_per_share"] = 9.0           # before the new shares exist: not ours
    f.loc[rows(f, BUYER, "2024-12-20", "2024-12-20"), "ca_cash_per_share"] = 1.0
    world.bars = leave(f, LEAVER, day("2024-12-10"), day("2024-12-17"))
    world.outcomes = [outcome("absorbed", acquirer=BUYER, ratio=0.5, new_shares_trade_from="2024-12-18",
                              sources=[outcome("x")["sources"][0] | {"date": "2024-12-13"}])]
    said = world.value("2025-01")
    gain, n = world.gain(), world.shares(LEAVER)
    assert n > 0
    assert gain[day("2024-12-12")] == pytest.approx(0.3 * n)
    assert gain[day("2024-12-13")] == pytest.approx((0.5 * 24 - 10) * n)                    # the notice with the ratio
    assert gain[day("2024-12-20")] == pytest.approx(0.5 * 1.0 * n)
    sold = world.seen[0]["strategy"]["trades"].query("symbol == @LEAVER and side == 'sell' and trade_date > '2024-12-10'")
    assert set(sold["trade_date"]) == {after(SIGNALS["2024-12"])} and sold["filled_quantity"].sum() == n
    assert sold["reference_price"].iloc[0] == 12.0
    assert said["facts"]["left_the_market"][LEAVER]["shares_of_the_acquirer_from"] == "2024-12-18"
    assert said["facts"]["counts"]["strategy"]["write_offs"] == []


def test_a_changed_ratio_counts_from_its_notice(world):
    world.bars = leave(world.bars, LEAVER, day("2024-12-10"), day("2024-12-17"))
    steps = [["2024-12-02", 1.2], ["2024-12-16", 1.5]]
    world.outcomes = [outcome("absorbed", acquirer=BUYER, ratio=1.5, new_shares_trade_from="2024-12-18", ratio_steps=steps)]
    world.value("2024-12")
    gain, n = world.gain(), world.shares(LEAVER)
    assert gain[day("2024-12-11")] == pytest.approx(2.0 * n) and gain[day("2024-12-16")] == pytest.approx(3.0 * n)
    world.outcomes[0]["ratio_steps"] = steps[:1]
    with pytest.raises(app.Refused, match=f"{LEAVER}: ratio_steps"):
        world.value("2024-12")


def test_a_chain_of_mergers_ends_at_the_last_acquirer():
    f = leave(bars([LEAVER, BUYER, "600999.SH"]), LEAVER, day("2024-12-10"), day("2024-12-17"))
    price(f, rows(f, "600999.SH"), 7.0)
    f = leave(f, BUYER, day("2025-02-10"), day("2025-02-17"))
    table = pd.DataFrame([outcome("absorbed", acquirer=BUYER, ratio=0.5, new_shares_trade_from="2024-12-18"), outcome(
        "absorbed", BUYER, acquirer="600999.SH", ratio=3.0, new_shares_trade_from="2025-02-18", last_trading_day="2025-02-10", delisting_day="2025-02-17")])
    for column in O.DATES[:3]:
        table[column] = pd.to_datetime(table[column])
    leaving = V.LeavingNames(f, table)
    rows_ = leaving.for_the_books([LEAVER]).set_index("trade_date")
    got = rows_["close"]
    assert rows_["volume"][day("2025-03-03")] == pytest.approx(5e8 / 0.5 / 3.0)            # what may be traded is the acquirer's turnover
    assert got[day("2025-01-15")] == 5.0 and got[day("2025-03-03")] == 0.5 * 3.0 * 7.0 and got.index[-1] == CALENDAR[-1]
    assert "600999.SH" not in set(leaving.for_the_books([LEAVER])["symbol"])


def test_a_cash_exit_is_paid_on_the_delisting_day(world):
    world.bars = leave(world.bars, LEAVER, day("2024-12-10"), day("2024-12-17"))
    world.outcomes = [outcome("cash_exit", price=11.5, currency="CNY")]
    said = world.value("2024-12")
    nav, n = world.seen[0]["strategy"]["nav"], world.shares(LEAVER)
    assert nav[day("2024-12-18")] - nav[day("2024-12-16")] == pytest.approx(1.5 * n)
    assert said["facts"]["counts"]["strategy"]["write_offs"] == [LEAVER]
    tax = world.seen[0]["strategy"]["actions"]
    assert not tax.loc[tax["symbol"].eq(LEAVER), "basis"].eq("dividend_tax").any()


def test_a_worthless_exit_is_written_off(world):
    world.bars = leave(world.bars, LEAVER, day("2024-12-10"), day("2024-12-17"))
    world.outcomes = [outcome("worthless_rule")]
    world.value("2024-12")
    assert world.gain()[day("2024-12-18")] == pytest.approx(-10.0 * world.shares(LEAVER))


@pytest.mark.parametrize("outcomes, kind", [
    ([outcome("converted_to_h", acquirer="01234.HK", ratio=1.0, new_shares_trade_from="2024-12-18")], "converted_to_h"),
    ([outcome("unknown", note="nobody has read it")], "unknown"), ([], "not in the table")])
def test_a_move_to_h_shares_or_an_unknown_outcome_stops(world, outcomes, kind):
    world.bars = leave(world.bars, LEAVER, day("2024-12-10"), day("2024-12-17"))
    world.outcomes = outcomes
    world.refuses("2024-12", "strategy", LEAVER, "2024-12-18", "delisting outcome", kind)


def test_a_halt_over_a_rebalancing_day_keeps_the_shares(world):
    halt(world.bars, rows(world.bars, LEAVER, "2024-12-27", "2025-01-08"))
    world.lists["2024-12"] = world.lists["2025-01"] = {k: [n for n in v if n != LEAVER] for k, v in world.lists["2024-10"].items()}
    world.value("2025-02")
    t = world.seen[0]["strategy"]["trades"].query("symbol == @LEAVER and side == 'sell' and filled_quantity > 0 and trade_date > '2024-12-10'")
    assert t["trade_date"].tolist() == [after(SIGNALS["2025-01"])]
    assert t["filled_quantity"].sum() == world.shares(LEAVER)


def test_a_missing_month_trades_nothing_and_four_end_the_book(world):
    kept = {m: world.lists[m] for m in ("2024-10", "2024-11", "2025-01")}
    world.lists = kept
    said = world.value("2025-02")
    assert said["missed_lists"] == ["2024-12-31"] and "ended" not in said
    days = set(world.seen[0]["strategy"]["trades"]["trade_date"])
    assert after(SIGNALS["2024-12"]) not in days
    said = world.value("2025-06")
    assert len(said["missed_lists"]) == 5 and said["ended"] == V.CANNOT_TELL
    with pytest.raises(app.Refused, match="ended with 2025-06"):
        world.value("2025-07")


@pytest.mark.parametrize("what, touched", [("cash_unknown", LEAVER), ("st_unknown", NAMES[40]), ("cash_unknown", BUYER)])
def test_an_unknown_fact_stops_only_for_a_stock_in_a_book(world, what, touched):
    world.missing = [(touched, day("2024-12-12"), what), (BUYER, day("2024-12-12"), what)]
    if touched == BUYER:
        said = world.value("2024-12")
        assert said["facts"]["gaps_of_stocks_no_book_used"] == {what: 1}
    else:
        book = "strategy" if touched == LEAVER else "benchmark"
        world.refuses("2024-12", f"{book}: {touched} 2024-12-12 {what}")


def test_a_gap_after_the_stock_was_sold_does_not_stop(world):
    world.missing = [(LEAVER, day("2025-01-15"), "cash_unknown")]
    for month in ("2024-12", "2025-01"):
        world.lists[month] = {k: [n for n in v if n != LEAVER] for k, v in world.lists["2024-10"].items()}
    world.value("2025-01")


def test_a_gap_of_the_acquirer_stops_the_shares_that_became_its(world):
    world.bars = leave(world.bars, LEAVER, day("2024-12-10"), day("2024-12-17"))
    world.outcomes = [outcome("absorbed", acquirer=BUYER, ratio=1.0, new_shares_trade_from="2024-12-18")]
    world.missing = [(BUYER, day("2024-12-20"), "cash_unknown")]
    world.refuses("2024-12", f"strategy: {LEAVER} 2024-12-20 cash_unknown (of {BUYER})")


def test_a_gap_of_the_last_acquirer_in_a_chain_stops(world):
    last = "600999.SH"
    f = bars((*NAMES, BUYER, last))
    world.bars = leave(leave(f, LEAVER, day("2024-12-10"), day("2024-12-17")), BUYER, day("2025-01-07"), day("2025-01-14"))
    world.outcomes = [outcome("absorbed", acquirer=BUYER, ratio=1.0, new_shares_trade_from="2024-12-18"), outcome(
        "absorbed", BUYER, acquirer=last, ratio=1.0, new_shares_trade_from="2025-01-15", last_trading_day="2025-01-07", delisting_day="2025-01-14")]
    world.missing = [(last, day("2024-12-20"), "cash_unknown"), (last, day("2025-01-20"), "cash_unknown")]
    said = world.refuses("2025-01", f"strategy: {LEAVER} 2025-01-20 cash_unknown (of {last})")
    assert "2024-12-20" not in said


def test_a_gap_of_the_acquirer_before_the_freeze_does_not_stop(world):
    world.bars = leave(world.bars, LEAVER, day("2024-12-10"), day("2024-12-17"))
    world.outcomes = [outcome("absorbed", acquirer=BUYER, ratio=1.0, new_shares_trade_from="2024-12-18")]
    world.missing = [(BUYER, day("2024-12-05"), "cash_unknown")]
    world.value("2024-12")


def test_an_undecided_limit_stops_only_on_a_day_with_an_order(world):
    world.missing = [(LEAVER, day("2024-12-12"), "limit_undecided"), (LEAVER, SIGNALS["2024-12"], "limit_undecided")]
    counts = world.value("2025-01")["facts"]["counts"]
    assert counts["strategy"]["limit_undecided_on_the_signal_day"] == [f"{LEAVER} {SIGNALS['2024-12'].date()}"]


def test_an_undecided_limit_on_the_day_of_an_order(world):
    world.missing = [(LEAVER, after(SIGNALS["2024-10"]), "limit_undecided")]
    world.refuses("2024-12", f"{LEAVER} {after(SIGNALS['2024-10']).date()} limit_undecided")


@pytest.mark.parametrize("published, stops", [(9.98, False), (9.97, True), (np.nan, True)])
def test_a_rounded_ex_day_price_is_named_and_a_larger_difference_stops(world, published, stops):
    world.differ = [(LEAVER, day("2024-12-12"), "previous_close", 10.0, published)]
    world.bars.loc[rows(world.bars, LEAVER, "2024-12-12", "2024-12-12"), "ca_cash_per_share"] = 0.35
    if stops:
        world.refuses("2024-12", f"{LEAVER} 2024-12-12 published_previous_close")
    else:
        assert world.value("2024-12")["facts"]["rounded_ex_day_prices"] == [LEAVER]


def test_a_missing_dividend_of_two_fen_is_no_rounding(world):
    world.differ = [(LEAVER, day("2024-12-12"), "previous_close", 10.0, 9.98)]
    world.refuses("2024-12", f"{LEAVER} 2024-12-12 published_previous_close")


def test_a_preview_of_the_bars_is_refused(world):
    world.bars_status = "PARTIAL_PREVIEW"
    world.refuses("2024-12", "a preview is no evidence")
    world.bars_status = "INCOMPLETE"
    world.value("2024-12")


def test_a_gap_on_the_day_a_stock_is_written_off_stops(world):
    world.bars = leave(world.bars, LEAVER, day("2024-12-10"), day("2024-12-17"))
    world.outcomes = [outcome("worthless_rule")]
    world.missing = [(LEAVER, day("2024-12-18"), "cash_unknown")]
    world.refuses("2024-12", f"strategy: {LEAVER} 2024-12-18 cash_unknown")


def test_a_gap_on_the_execution_day_of_a_stock_that_was_not_bought_stops(world, monkeypatch):
    monkeypatch.setattr(V, "MAX_FLAGGED", 0.1)
    first, then = SIGNALS["2024-10"], after(SIGNALS["2024-10"])
    world.bars.loc[rows(world.bars, LEAVER, first, first), ["is_st", "st_status"]] = [True, "TRUE"]
    world.missing = [(LEAVER, then, "st_unknown")]
    world.refuses("2024-11", f"strategy: {LEAVER} {then.date()} st_unknown")


def test_a_gap_after_the_valued_month_does_not_stop(world):
    world.missing = [(LEAVER, after(SIGNALS["2024-12"]), "cash_unknown")]
    world.value("2024-12")


def test_a_stock_without_a_listing_date_stops_by_the_loader(world):
    world.unlisted = [LEAVER]
    world.refuses("2024-12", "without_listing_date", LEAVER)


def test_a_missing_bar_stops_and_no_figure_is_said(world):
    world.bars = world.bars[~rows(world.bars, LEAVER, "2024-12-12", "2024-12-12")].reset_index(drop=True)
    world.refuses("2024-12", LEAVER, "2024-12-12")


def test_a_listed_name_without_a_row_on_its_signal_day_is_named(world):
    when = SIGNALS["2024-11"]
    world.bars = world.bars[~rows(world.bars, LEAVER, when, when)].reset_index(drop=True)
    world.refuses("2024-12", f"{LEAVER} {when.date()} no row on the signal day")


def test_a_flagged_name_on_a_signal_day(world, monkeypatch):
    world.bars.loc[rows(world.bars, LEAVER, SIGNALS["2024-11"], SIGNALS["2024-11"]), ["is_st", "st_status"]] = [True, "TRUE"]
    world.refuses("2024-12", "more than 1%", LEAVER)
    monkeypatch.setattr(V, "MAX_FLAGGED", 0.1)
    said = world.value("2024-12")
    assert said["facts"]["counts"]["benchmark"]["flagged_on_the_signal_day"] == {str(SIGNALS["2024-11"].date()): [LEAVER]}


def test_the_first_months_are_too_early_and_show_no_distance(world, capsys):
    price(world.bars, rows(world.bars, LEAVER, "2024-11-20"), 12.0)
    said = world.value("2024-12")
    assert "不说明选股好坏；与对照的距离约从 2025 年 1 月底起显示" in said["note"]
    assert said["distance"] == {"too_early": True, "months": 2} and "active_return_by_month" not in said
    text = capsys.readouterr().out + (app.value_ledger()).read_text() + json.dumps(said)
    assert "benchmark_value" not in text and "main_figure" not in text and "anytime" not in text
    assert list(pd.read_parquet(sorted(app.book.BOOK.glob("value/*/nav.parquet"))[-1]).columns) == ["strategy"]
    said = world.value("2025-01")
    assert not said["distance"]["too_early"] and said["distance"]["months"] == 3


def test_a_corrected_panel_says_what_changed_and_keeps_the_old_entry(world):
    first = world.value("2025-01")
    old = app.value_ledger().read_text()
    price(world.bars, rows(world.bars, LEAVER, "2024-11-20", "2024-11-29"), 12.0)
    second = world.value("2025-01")
    changed = second["changed_since_shown"]["months"]
    assert set(changed) == {"2024-11", "2024-12"}
    kept = pd.read_parquet(sorted(app.book.BOOK.glob("value/*/nav.parquet"))[-1])
    assert kept.index[-1] == day("2025-01-31") and kept.notna().all().all()                # the session after is used and not kept
    assert changed["2024-11"]["change_pp"] == pytest.approx(100 * (second["active_return_by_month"]["2024-11"] - first["active_return_by_month"]["2024-11"]))
    assert changed["2024-11"]["shown"] == first["active_return_by_month"]["2024-11"]
    assert app.value_ledger().read_text().startswith(old)


def test_months_are_the_difference_of_both_books(world):
    price(world.bars, rows(world.bars, LEAVER, "2024-11-20"), 12.0)
    said = world.value("2025-01")
    nav = {w: b["nav"].loc[:day("2025-01-31")] for w, b in world.seen[0].items()}
    total = np.log(nav["strategy"].iloc[-1] / 2e8) - np.log(nav["benchmark"].iloc[-1] / 1e9)
    assert sum(said["active_return_by_month"].values()) == pytest.approx(total)
    assert said["distance"]["main_figure_pp_a_year"] == pytest.approx(total / 3 * 1200)


def test_a_list_without_an_outside_time_counts_as_missed_in_the_second_result(world):
    drop = {k: [n for n in v if n != LEAVER] for k, v in world.lists["2024-10"].items()}
    world.lists["2024-12"] = world.lists["2025-01"] = drop
    price(world.bars, rows(world.bars, LEAVER, "2025-01-10"), 12.0)
    said = world.value("2025-02", untimed=("2024-12",))
    other = said["lists_without_outside_time_taken_as_missed"]
    assert other["missed_lists"] == ["2024-12-31"] and not other["same_lists"] and said["missed_lists"] == []
    assert other["distance"]["main_figure_pp_a_year"] > said["distance"]["main_figure_pp_a_year"] and not other["counts"]


def test_a_push_that_was_not_entered_stops_and_is_no_missed_month(world):
    world.refuses("2025-02", "2024-11-29, 2024-12-31 is not entered", silent=("2024-11", "2024-12", "2025-02"))


def test_no_outside_time_at_all_is_a_book_of_cash(world):
    said = world.value("2025-01", untimed=tuple(SIGNALS))
    assert [e["metrics"]["inputs"]["pushed"][str(SIGNALS["2024-10"].date())]["before_the_opening"] for e in app.entries(app.value_ledger(), "value")] == [False]
    assert said["lists_without_outside_time_taken_as_missed"]["distance"]["main_figure_pp_a_year"] == 0.0


def test_a_late_list_does_not_count_and_a_changed_file_stops(world):
    world.value("2025-01", late=("2024-12",))
    lists, _ = app.counted_lists()
    assert SIGNALS["2024-12"] not in lists and SIGNALS["2024-11"] in lists
    path = app.book.BOOK / "lists/2024-11/strategy.parquet"
    pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)
    with pytest.raises(app.Refused, match="not the list the ledger names"):
        app.counted_lists()


@pytest.mark.parametrize("change", [{"answer": None}, {"answer": "不同意"}, {"answer": "同意。"}, {"answered": None}, {"answered": "2027-01-01"}, {"answered": "bald"}])
def test_without_the_owners_yes_nothing_is_computed(world, change):
    world.said |= change
    world.refuses("2025-01", "section 9")
    assert not world.seen and not app.value_ledger().exists()


def test_the_real_register_and_document_do_not_open_the_book():
    from datetime import date
    said = app.decision()
    assert V.permission(said, date(2026, 12, 26), 1) is None or said["answer"] == "同意"


def test_a_planned_look_needs_no_answer_and_comes_in_order(world, monkeypatch):
    monkeypatch.setattr(V, "LOOKS", {3: 2.188, 5: 1.695})
    world.said = None
    world.refuses("2024-12", "not a planned look")
    world.write_panel()
    with pytest.raises(app.Refused, match="look of month 3"):
        app.cmd_value(SimpleNamespace(month="2025-03", panel=None))
    said = world.value("2025-01")
    assert said["looks"]["3"]["verdict"] in V.WORST_FIRST and [e["verdict"] for e in app.entries(app.value_ledger(), "look")] == [said["looks"]["3"]["verdict"]]
    price(world.bars, rows(world.bars, LEAVER, "2024-11-20"), 12.0)
    again = world.value("2025-01")
    assert again["looks"] == said["looks"] and len(app.entries(app.value_ledger(), "look")) == 1 and "look_recomputed" not in said
    assert again["look_recomputed"]["estimate"] == pytest.approx(again["distance"]["main_figure_pp_a_year"]) != said["looks"]["3"]["estimate"]


def test_the_month_from_which_the_distance_is_shown_follows_the_first_list():
    calendar = pd.bdate_range("2026-12-01", "2027-12-31")
    calendar = calendar[~calendar.isin(["2027-01-01", *pd.bdate_range("2027-02-05", "2027-02-11"), "2027-04-05", "2027-05-03"])]
    ends = pd.Series(calendar, index=calendar.to_period("M")).groupby(level=0).max().tolist()
    assert [V.distance_from(day(d), ends, calendar).month for d in ("2027-01-04", "2027-02-01")] == [4, 5]


def test_a_look_that_closed_the_book_ends_it_also_when_the_run_died_after_it(world, monkeypatch):
    monkeypatch.setattr(V, "LOOKS", {3: 2.188, 5: 1.695})
    monkeypatch.setattr(V, "TRACKING_ERROR", 0.01)                                         # so that a book without a distance is closed
    real = app.record

    def full(ledger, kind, *rest):
        if kind == "value":
            raise OSError(28, "No space left on device")
        return real(ledger, kind, *rest)
    monkeypatch.setattr(app, "record", full)
    with pytest.raises(OSError):
        world.value("2025-01")
    assert [e["verdict"] for e in app.entries(app.value_ledger(), "look")] == [V.CLOSED] and not app.entries(app.value_ledger(), "value")
    monkeypatch.setattr(app, "record", real)
    world.refuses("2025-02", "ended with 2025-01: CLOSED")
    assert world.value("2025-01")["ended"] == V.CLOSED


def test_the_books_go_even_when_the_ledger_cannot_be_read(world):
    world.value("2024-12")
    with app.value_ledger().open("a") as handle:
        handle.write('{"torn')
    left = app.book.BOOK / "value/.2025-01_x.partial"
    (left / "main/strategy").mkdir(parents=True)
    (left / "main/strategy/nav.parquet").write_text("figures")
    with pytest.raises(Exception, match="(?i)ledger|torn|json"):
        app.tidy(left)
    assert not list(left.iterdir())


def test_another_notice_table_than_that_of_the_panel_is_said(world, capsys):
    world.value("2024-12")
    assert "another file" not in capsys.readouterr().out
    world.notices = "0" * 64
    world.value("2024-12")
    assert "notice_distributions.json is another file now" in capsys.readouterr().out


def test_a_month_that_is_not_over_and_a_panel_that_ends_too_soon(world):
    world.clock = pd.Timestamp("2025-02-03 14:00", tz="Asia/Shanghai")
    world.refuses("2025-01", "is over, with the session after it, on 2025-02-03")
    world.clock = pd.Timestamp("2025-02-03 16:00", tz="Asia/Shanghai")
    world.bars = world.bars[world.bars["trade_date"] <= "2025-01-31"]
    world.refuses("2025-01", "has no row on ['2025-02-03']")


def test_what_a_killed_run_left_is_named_and_taken_away(world, capsys):
    left = app.book.BOOK / "value/.2024-12_x.partial/main"
    left.mkdir(parents=True)
    app.unfinished()
    world.value("2024-12")
    assert not left.parent.exists() and not app.unfinished()
    assert ".2024-12_x.partial: without an entry in the ledger" in capsys.readouterr().out


def test_nothing_is_shown_or_kept_when_the_ledger_cannot_be_written(world, monkeypatch, capsys):
    real = app.record

    def full(ledger, kind, *rest):
        if kind == "value":
            raise OSError(28, "No space left on device")
        return real(ledger, kind, *rest)
    monkeypatch.setattr(app, "record", full)
    with pytest.raises(OSError):
        world.value("2024-12")
    assert capsys.readouterr().out == "" and not list((app.book.BOOK / "value").iterdir())
    assert [e["verdict"] for e in app.entries(app.value_ledger(), "begun")] == ["BEGUN"]


def test_a_result_whose_entry_was_written_gets_its_place_at_the_next_start(world, monkeypatch):
    real = app.tidy
    monkeypatch.setattr(app, "tidy", lambda left: None)                                    # killed between the entry and the last step
    with pytest.raises(IndexError):
        world.value("2024-12")
    left, = app.unfinished()
    monkeypatch.setattr(app, "tidy", real)
    assert "the folder is in its place now" in app.tidy(left)
    folder = app.book.BOOK / app.entries(app.value_ledger(), "value")[0]["metrics"]["folder"]
    assert app.hash_file(folder / "nav.parquet") == app.entries(app.value_ledger(), "value")[0]["metrics"]["nav_sha256"] and not app.unfinished()
    left.mkdir()                               # killed between the last step and the clean-up: the result is in its place already
    assert "in its place already" in app.tidy(left)
    assert (folder / "nav.parquet").exists() and not app.unfinished()


def test_the_entry_names_every_input(world):
    world.value("2024-12")
    begun, done = (app.entries(app.value_ledger(), kind)[0]["metrics"] for kind in ("begun", "value"))
    assert begun["inputs"] == done["inputs"] and None not in [v for k, v in done["inputs"].items() ]
    folder = app.panel_folder(None)
    assert done["inputs"]["panel_sha256"] == app.hash_file(folder / P.PANEL_FILE)
    assert done["inputs"]["trading_calendar_sha256"] == app.hash_file(world.root / "u0/pit/trading_calendar.parquet")
    assert set(done["inputs"]) == {
        "panel", "panel_manifest_sha256", "panel_sha256", "delisting_outcomes_sha256", "notice_distributions_sha256",
        "notice_distributions_of_the_panel_sha256", "trading_calendar_sha256", "versions", "proof", "pushed", "register_commit", "register_sha256",
        "registration_sha256", "lists"}


def test_a_second_run_and_a_full_disk_are_refused(world, monkeypatch):
    app.book.BOOK.mkdir(parents=True)
    with (app.book.BOOK / ".lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(SystemExit) as said:
            world.value("2024-12")
        assert said.value.code == 73 and not world.seen
    monkeypatch.setattr(app.book, "crowded", lambda: "only 1 GB is free")
    world.refuses("2024-12", "only 1 GB is free")


def test_an_error_of_the_evaluator_is_said_without_its_figures(world, monkeypatch):
    monkeypatch.setattr(app, "ONE_BOOK", "import sys, fund_value_book as b\ndef fail(*a, **k): raise ValueError('nav 1234.5 of 600000.SH')\n"
                                         "b.baseline_protocol.evaluate = fail\nb.one_book(*sys.argv[1:])")
    said = world.refuses("2024-12", "ValueError", "nav # of 600000.SH")
    assert "1234" not in said


def alive(pid: int) -> bool:
    try:
        return open(f"/proc/{pid}/stat").read().rpartition(")")[2].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_a_terminated_run_takes_its_book_and_its_folder_with_it(world, monkeypatch):
    note = world.root / "pid"
    monkeypatch.setattr(app, "ONE_BOOK", f"import os, signal, time\nopen({str(note)!r}, 'w').write(str(os.getpid()))\n"
                                         "os.kill(os.getppid(), signal.SIGTERM)\ntime.sleep(60)")
    before = {n: signal.getsignal(n) for n in (signal.SIGTERM, signal.SIGHUP)}
    world.write_ledger()
    world.write_panel()
    try:
        with pytest.raises(SystemExit) as said:
            app.main(["value", "--month", "2024-12"])
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)
    assert said.value.code == 143 and not alive(int(note.read_text())) and not list((app.book.BOOK / "value").iterdir())


def test_a_killed_run_takes_its_book_with_it(tmp_path):
    (tmp_path / "strategy").mkdir()
    child = ("import os, sys, time, fund_value_book as b\n"
             "def wait(*a, **k): open('pid.new', 'w').write(str(os.getpid())); os.rename('pid.new', 'pid'); time.sleep(60)\n"
             "b.baseline_protocol.evaluate = wait\nb.one_book(*sys.argv[1:])")
    given = [str(tmp_path), "strategy", "1", "2024-01-01", "2024-01-02"]
    parent = subprocess.Popen([sys.executable, "-c", f"import os, subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}, *{given!r}, str(os.getpid())])"],
                              env=os.environ | {"PYTHONPATH": f"{app.REPO}/src:{app.REPO}/scripts"})
    note = tmp_path / "strategy/pid"
    for _ in range(600):
        if note.exists():
            break
        time.sleep(0.05)
    pid = int(note.read_text())
    assert alive(pid)
    parent.kill()
    parent.wait()
    for _ in range(100):
        if not alive(pid):
            break
        time.sleep(0.05)
    assert not alive(pid)


@pytest.fixture
def two_repositories(tmp_path, monkeypatch):
    """The program's own, unanswered, and another one whose register says yes."""
    for name, answer in (("own", None), ("other", "同意")):
        (tmp_path / name / "configs").mkdir(parents=True)
        (tmp_path / name / "configs/register.json").write_text(json.dumps({"decisions": [SAID | {"answer": answer}]}))
        for command in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "t"]):
            subprocess.run(["git", *command], cwd=tmp_path / name, check=True, env=app.without_git_variables())
    monkeypatch.setattr(app, "REPO", tmp_path / "own")
    return tmp_path


def test_the_answer_is_the_committed_one_of_this_repository(two_repositories, monkeypatch):
    register = two_repositories / "own/configs/register.json"
    register.write_text(json.dumps({"decisions": [SAID]}))
    assert app.decision()["answer"] is None and "register.json" in app.uncommitted()
    monkeypatch.setenv("GIT_DIR", str(two_repositories / "other/.git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(two_repositories / "other"))
    assert app.decision()["answer"] is None and "register.json" in app.uncommitted()


@pytest.mark.parametrize("times", [0, 2])
def test_the_question_stands_once_in_the_register(two_repositories, monkeypatch, times):
    monkeypatch.setattr(app, "git", lambda *a: json.dumps({"decisions": [SAID] * times}))
    with pytest.raises(app.Refused, match=f"{times} times"):
        app.decision()


def test_other_evaluator_files_than_in_the_proof_stop(world):
    world.proof = {"scripts/baseline_protocol.py": "0" * 64}
    world.refuses("2024-12", "other files than in the reproduction")


def test_what_keeps_the_program_from_running(tmp_path, monkeypatch):
    doc = tmp_path / "doc.md"
    monkeypatch.setattr(app.book, "DOC", doc)
    monkeypatch.setattr(app, "uncommitted", lambda: "")
    monkeypatch.setattr(app, "EVIDENCE", tmp_path)
    doc.write_text("nothing")
    with pytest.raises(app.Refused, match="not registered"):
        app.standing()
    doc.write_text("**估值程序：REGISTERED**\n")
    with pytest.raises(app.Refused, match="sha256 of scripts/fund_forward_value.py"):
        app.standing()
    doc.write_text("**估值程序：REGISTERED**\n" + "\n".join(app.hash_file(app.REPO / n) for n in app.OWN))
    with pytest.raises(app.Refused, match="has not reproduced"):
        app.standing()
    versions = {"python": app.platform.python_version(), "numpy": app.version("numpy")}
    good = {"code": app.code_of({"code": {}}), "versions": versions}
    app.record(tmp_path / "proofs.jsonl", "reproduction", "1", good, "PASS", {})
    assert app.standing()["code"] == good["code"]
    app.record(tmp_path / "proofs.jsonl", "reproduction", "2", {"code": {app.OWN[0]: "0" * 64}, "versions": versions | {"numpy": "0"}}, "PASS", {})
    with pytest.raises(app.Refused, match="fund_forward_value.py, numpy"):
        app.standing()
    monkeypatch.setattr(app, "uncommitted", lambda: " M src/x.py")
    with pytest.raises(app.Refused, match="not committed"):
        app.standing()


def test_the_libraries_are_not_part_of_the_code_where_they_lie_inside_the_repository(tmp_path):
    from scripts.fund_value_book import own_files
    repo, venv = tmp_path / "repo", tmp_path / "repo/venv"
    ours = [repo / "scripts/a.py", repo / "src/quantagent/b.py"]
    theirs = [venv / "lib/python3.12/site-packages/numpy/x.py", venv / "bin/y.py", repo / "other/site-packages/z.py", tmp_path / "usr/json.py"]
    assert own_files([*ours, *theirs, None], repo, venv) == ["scripts/a.py", "src/quantagent/b.py"]
    with pytest.raises(RuntimeError, match="another checkout"):
        own_files([tmp_path / "elsewhere/src/quantagent/b.py"], repo, venv)


def test_a_message_keeps_stock_and_day_and_no_figure():
    from scripts import fund_value_book
    assert fund_value_book.blotted("600000.SH 2027-01-04 nav 1,234.5 -3% 5") == "600000.SH 2027-01-04 nav # # #"


def test_the_interval_and_the_looks_are_those_of_the_registration():
    """Section 7 gives the half-widths, section 8 the bounds and the verdicts."""
    flat = pd.Series(0.0, index=pd.period_range("2027-01", periods=60, freq="M"))
    for months, half in ((12, 15.2), (24, 10.2), (36, 8.3), (60, 6.5)):
        said = V.distance(flat[:months], months // 12 * V.SESSIONS_A_YEAR)
        assert said["half_width"] == pytest.approx(half, abs=0.05) and said["sigma"] == 5.2
    wild = pd.Series(np.tile([0.05, -0.05], 6), index=flat.index[:12])
    assert V.distance(wild, 244)["sigma"] == pytest.approx(wild.std() * 12 ** 0.5 * 100)
    assert V.distance(wild[:5], 100)["sigma"] == 5.2
    verdicts = {months: [V.look(flat[:months] + a / 1200)["verdict"] for a in values] for months, values in (
        (36, (-3.7, -3.5, 6.5, 6.7)), (60, (-1.0, -0.9, 3.9, 4.0)))}
    assert verdicts == {m: [V.CLOSED, V.CANNOT_TELL, V.CANNOT_TELL, V.PASSED] for m in (36, 60)}
    assert "ended" not in V.judge(flat[:36], 732, False) and V.judge(flat, 1220, False)["ended"] == V.CANNOT_TELL
    assert V.judge(flat[:36] - 1, 732, False)["ended"] == V.CLOSED and V.judge(flat[:36] + 1, 732, True)["ended"] == V.CANNOT_TELL
    assert V.judge(flat[:24] - 0.01, 488, False)["ended"] == V.CLOSED and "ended" not in V.judge(flat[:24] - 0.008, 488, False)
    before = V.look(flat[:36] - 1)
    again = V.judge(flat[:36], 732, False, before)
    assert again["look"] is before and again["ended"] == V.CLOSED and again["look_recomputed"]["verdict"] == V.CANNOT_TELL
    assert V.judge(flat[:36], 732, True, before)["ended"] == V.CANNOT_TELL


def test_the_worse_of_two_results_counts():
    def one(figure, **more):
        return {"distance": {"main_figure_pp_a_year": figure}} | more
    passed, closed = one(9.0, look={"verdict": V.PASSED}), one(1.0, look={"verdict": V.CLOSED}, ended=V.CLOSED)
    assert V.worse(passed, closed) is closed and V.worse(closed, passed) is closed
    assert V.worse(one(2.0), one(1.0))["distance"]["main_figure_pp_a_year"] == 1.0
    assert V.worse(one(1.0, look={"verdict": V.CANNOT_TELL}), one(2.0, ended=V.CANNOT_TELL, look={"verdict": V.CANNOT_TELL})).get("ended") == V.CANNOT_TELL
    assert V.worse(passed, one(9.5, ended=V.CANNOT_TELL)).get("ended") == V.CANNOT_TELL


def test_four_missing_lists_within_twelve_signals():
    signals = [SIGNALS["2024-10"] + pd.offsets.MonthEnd(i) for i in range(24)]
    assert not V.process_failed(signals, set(signals) - {signals[i] for i in (1, 4, 8, 13)})
    assert V.process_failed(signals, set(signals) - {signals[i] for i in (1, 4, 8, 12)})


def test_two_panels_are_compared_row_by_row():
    a = bars(NAMES[:3], "2025-08-28")
    b = a[a["trade_date"].eq("2025-08-29")].copy()
    assert not any(app.seam(a, b)[c] for c in ("close", "is_limit_up", "ca_cash_per_share")) and app.seam(a, b)["rows"] == 3
    b.loc[b["symbol"].eq(NAMES[1]), "ca_cash_per_share"] = 0.1
    assert app.seam(a, b)["ca_cash_per_share"] == [NAMES[1]]
