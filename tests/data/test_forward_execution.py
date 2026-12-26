"""Evidence joined at the certified end, and the checks of the forward execution panel."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import execution_panel, forward_execution as forward, gold_bridge
from quantagent.data.ashare.gold_bridge import MASK_FALSE, MASK_TRUE, MASK_UNKNOWN

DAYS = pd.DatetimeIndex(["2026-07-23", "2026-07-24", "2026-07-27", "2026-07-28", "2026-07-29"])
JOIN = DAYS[1]


def factors(*rows, read="2026-12-26T00:25:36+00:00"):
    return pd.DataFrame(rows, columns=["symbol", "effective_date", "hfq_factor"]).assign(
        effective_date=lambda t: pd.to_datetime(t["effective_date"]), retrieved_at=read)


def records(*rows):
    return pd.DataFrame(rows, columns=["symbol", "ex_date", "cash_dividend_per_share", "stock_dividend_ratio", "rights_ratio"]).assign(
        ex_date=lambda t: pd.to_datetime(t["ex_date"]))


def panel_of(closes, *, symbol="920002.BJ", steps=None, actions=None, st=MASK_FALSE, limit=MASK_FALSE):
    bars = pd.DataFrame({"symbol": symbol, "trade_date": DAYS[:len(closes)], "volume": 1000.0, "amount": 1000.0 * np.array(closes),
                         "serving_provider": "tickflow", "mask_is_suspended": MASK_FALSE, "mask_is_st": st,
                         "mask_limit_up": limit, "mask_limit_down": limit})
    for price in ("open", "high", "low", "close"):
        bars[price] = closes
    return execution_panel.build_execution_panel(bars, session_gaps=None, factors=steps, corporate_actions=actions)[0]


def test_a_restated_old_level_makes_no_step_at_the_join():
    certified = factors(("000089.SZ", "2019-07-26", 7.0), ("000089.SZ", "2026-06-26", 8.0), ("600000.SH", "2025-01-02", 2.0))
    newer = factors(("000089.SZ", "2019-07-26", 7.7), ("000089.SZ", "2026-06-26", 8.8), ("000089.SZ", "2026-12-01", 9.9),
                    ("600000.SH", "2025-01-02", 2.0), ("600000.SH", "2026-11-02", 2.1), ("688825.SH", "2026-10-09", 1.5))
    joined, moved, doubtful = forward.continue_factors(certified, newer, JOIN)
    assert doubtful.empty
    steps = joined.set_index(["symbol", "effective_date"])["hfq_factor"]
    assert steps["000089.SZ"].tolist() == pytest.approx([7.0, 8.0, 9.0])            # 9.9 / 8.8 of the certified level
    assert steps["600000.SH"].tolist() == [2.0, 2.1] and steps["688825.SH"].tolist() == [1.5]
    assert moved.index.tolist() == ["000089.SZ"] and moved.iloc[0] == pytest.approx(8.0 / 8.8)


def test_certified_steps_win_up_to_the_join_and_none_after_it():
    joined, _, _ = forward.continue_factors(factors(("600000.SH", "2026-07-24", 2.0), ("600000.SH", "2026-07-27", 9.0)),
                                         factors(("600000.SH", "2026-07-24", 2.0), ("600000.SH", "2026-07-28", 2.2)), JOIN)
    assert joined["effective_date"].tolist() == [DAYS[1], DAYS[3]]


def test_a_stock_without_a_certified_page_takes_only_the_later_ratio():
    newer = factors(("920001.BJ", "2024-01-02", 1.0), ("920001.BJ", "2025-06-02", 1.3), ("920001.BJ", "2026-07-28", 1.33))
    joined, moved, doubtful = forward.continue_factors(factors(("600000.SH", "2025-01-02", 2.0)), newer, JOIN)
    assert joined.set_index("symbol").loc["920001.BJ", "hfq_factor"] == pytest.approx(1.33 / 1.3) and doubtful.empty
    assert moved["920001.BJ"] == pytest.approx(1 / 1.3)


@pytest.mark.parametrize("newer,reason", [
    ([("000990.SZ", "2026-07-28", 2.02)], "no level"),                                                 # its history is gone: no false doubling
    ([("000990.SZ", "2020-01-02", 2.0), ("000990.SZ", "2026-07-27", 2.1)], "ex-days"),                 # the step of 07-23, moved to 07-27
    ([("000990.SZ", "2020-01-02", 2.0), ("000990.SZ", "2026-07-22", 2.1), ("000990.SZ", "2026-07-23", 2.2)], "ex-days"),
    ([("000990.SZ", "2020-01-02", 1.9), ("000990.SZ", "2021-06-01", 2.0), ("000990.SZ", "2026-07-23", 2.1)], "ex-days"),      # an old step the certified page lacks
    ([("000990.SZ", "2020-01-02", 2.0), ("000990.SZ", "2026-07-23", float("nan")), ("000990.SZ", "2026-07-28", 2.2)], "positive"),
    ([("000990.SZ", "2020-01-02", 2.0), ("000990.SZ", "2026-07-23", 2.1), ("000990.SZ", "2026-07-28", 0.0)], "positive")])
def test_pages_that_cannot_be_joined_give_no_step_and_no_buy(newer, reason):
    certified = factors(("000990.SZ", "2020-01-02", 2.0), ("000990.SZ", "2026-07-23", 2.1))
    joined, moved, doubtful = forward.continue_factors(certified, factors(*newer), JOIN)
    assert joined["hfq_factor"].tolist() == [2.0, 2.1] and moved.empty and reason in doubtful["000990.SZ"]


def test_a_false_step_shows_in_the_days_trades():
    good = forward.factor_steps(panel_of([50.0, 50.0, 49.9], steps=factors(("920002.BJ", "2026-07-27", 1.002))))
    assert good["fits"].tolist() == [True] and forward.large_steps_without_record(good).empty
    panel = panel_of([50.0, 50.0, 49.9], steps=factors(("920002.BJ", "2026-07-27", 2.0)))
    bad = forward.factor_steps(panel)
    assert bad["fits"].tolist() == [False] and forward.large_steps_without_record(bad)["step"].tolist() == [2.0]
    missing = forward.missing_evidence(panel, panel[forward.KEYS], pd.Series(dtype="datetime64[ns]"), pd.Series({"920002.BJ": DAYS[4]}), records())
    assert missing["what"].tolist() == ["step_outside_the_days_range"]


def test_a_dividend_row_without_an_amount_does_not_swallow_the_dividend():
    steps = factors(("920002.BJ", "2026-07-27", 1.002))
    empty = records(("920002.BJ", "2026-07-27", 0.0, 0.0, 0.0))
    lost = panel_of([50.0, 50.0, 49.9], steps=steps, actions=empty)
    assert lost["ca_cash_per_share"].sum() == 0.0                                     # what the row does when it is kept
    kept = forward.valued_records(empty, empty, JOIN)
    assert kept.empty
    panel = panel_of([50.0, 50.0, 49.9], steps=steps, actions=kept)
    assert panel["ca_cash_per_share"].tolist() == pytest.approx([0.0, 0.0, 50.0 - 50.0 / 1.002])
    assert panel["ca_basis"].iloc[2] == "factor_value_equivalent"


def test_records_come_from_one_table_on_each_side_of_the_join():
    old = records(("A", "2026-07-24", 0.1, np.nan, np.nan), ("A", "2026-08-03", 0.2, 0.0, 0.0))
    new = records(("A", "2026-07-24", 0.7, 0.0, 0.0), ("A", "2026-08-03", 0.3, 0.0, 0.0), ("B", "2026-09-01", 0.0, 0.0, 0.4))
    got = forward.valued_records(old, new, JOIN)
    assert list(zip(got["symbol"], got["cash_dividend_per_share"], got["rights_ratio"].fillna(0))) == [("A", 0.1, 0), ("A", 0.3, 0), ("B", 0.0, 0.4)]


def test_nothing_is_bought_on_a_day_after_the_factor_page_was_read():
    # Read on 07-27 in China, in the evening: that day is not known yet. After midnight there it is.
    assert forward.known_until(factors(("920002.BJ", "2026-01-01", 1.0), read="2026-07-27T15:59:00+00:00"))["920002.BJ"] == pd.Timestamp("2026-07-26")
    until = forward.known_until(factors(("920002.BJ", "2026-01-01", 1.0), read="2026-07-27T16:00:00+00:00"),
                                factors(("920002.BJ", "2026-01-01", 1.0), read="2026-07-01T00:00:00+00:00"))
    panel = forward.exclude_unknown_adjustment(panel_of([10.0] * 4), until)
    assert panel["buy_excluded"].tolist() == [False, False, False, True]
    assert panel["buy_excluded_reason"].tolist() == ["", "", "", forward.ADJUSTMENT_UNKNOWN]
    never_read = forward.exclude_unknown_adjustment(panel_of([10.0] * 2, symbol="688825.SH", st=MASK_UNKNOWN), until)
    assert never_read["buy_excluded"].all() and never_read["buy_excluded_reason"].eq("st_unknown").all()
    missing = forward.missing_evidence(never_read, never_read[forward.KEYS], pd.Series(dtype="datetime64[ns]"), until,
                                       records(("688825.SH", "2026-07-24", 1.2, 0.0, 0.0)))
    assert missing["what"].value_counts().to_dict() == {"st_unknown": 2, forward.ADJUSTMENT_UNKNOWN: 2, "distribution_not_credited": 1}


def test_a_stock_has_a_row_from_its_listing_to_the_session_after_its_delisting():
    names = pd.DataFrame({"symbol": ["OLD", "NEW", "GONE", "UNDATED"],
                          "listing_date": pd.to_datetime(["2010-01-04", "2026-07-28", "2010-01-04", None]),
                          "delisting_date": pd.to_datetime([None, None, "2026-07-25", None])})
    got = forward.expected_rows(names, DAYS).groupby("symbol")["trade_date"].agg(["min", "max", "size"])
    assert got.loc["OLD"].tolist() == [DAYS[0], DAYS[4], 5] and got.loc["NEW"].tolist() == [DAYS[3], DAYS[4], 2]
    assert got.loc["GONE"].tolist() == [DAYS[0], DAYS[2], 3]                         # delisted on a Saturday, written off on Monday
    assert "UNDATED" not in got.index


def test_missing_rows_and_rows_outside_the_life_are_named():
    panel = panel_of([10.0, 10.0, 10.0])
    expected = pd.DataFrame({"symbol": "920002.BJ", "trade_date": DAYS[1:4]})
    until = pd.Series({"920002.BJ": DAYS[4]})
    missing = forward.missing_evidence(panel, expected, pd.Series(dtype="datetime64[ns]"), until, records())
    assert list(zip(missing["what"], missing["trade_date"])) == [("no_row_while_listed", DAYS[3]), ("row_outside_the_life", DAYS[0])]


def capture(**changes):
    row = {"symbol": "920002.BJ", "trading_status": "TRADED", "prev_close": 49.9, "limit_up": 64.87, "limit_down": 34.93,
           "risk_warning": False, "delisting_period": False}
    return pd.DataFrame([{**row, **changes}])


def test_the_published_previous_close_finds_a_dividend_nobody_credited():
    steps = factors(("920002.BJ", "2026-07-27", 1.002))
    credited, bare = (panel_of([50.0, 50.0, 48.0], steps=s) for s in (steps, None))
    for evidence in (capture(), capture()[["symbol", "limit_up", "limit_down"]]):    # an evening capture; a list with limits only
        counts, found = forward.against_exchange(credited, evidence, DAYS[2], DAYS[1])
        assert found.empty and counts["previous_close_compared"] == counts["limit_up_compared"] == 1
        counts, found = forward.against_exchange(bare, evidence, DAYS[2], DAYS[1])
        assert counts["previous_close_differ"] == 1 and found["check"].tolist() == ["previous_close"]


@pytest.mark.parametrize("changes,check", [
    ({"trading_status": "HALTED"}, "halt"), ({"risk_warning": True}, "st"), ({"delisting_period": True}, "delisting_period"),
    ({"limit_down": 48.0}, "limit_down"), ({"limit_up": 48.0}, "limit_up"), ({"symbol": "920003.BJ"}, "only_one_side")])
def test_every_state_is_compared_with_the_capture(changes, check):
    panel = panel_of([50.0, 50.0, 48.0], steps=factors(("920002.BJ", "2026-07-27", 1.002)))
    _, found = forward.against_exchange(panel, capture(**changes), DAYS[2], DAYS[1])
    assert set(found["check"]) == {check}


def test_beijing_limits_are_the_last_cent_inside_the_band():
    # 920575.BJ closed at 2.06 on 2026-12-21; the exchange printed 2.67 and 1.45 for the next day and it closed at 1.45.
    frame = pd.DataFrame({"symbol": "920575.BJ", "trade_date": pd.to_datetime(["2026-12-21", "2026-12-22"]), "close": [2.06, 1.45],
                          "mask_is_st": MASK_FALSE})
    known = np.array([900.0, 901.0])
    _, nearest, _ = gold_bridge.price_limit_masks(frame, sessions_known=known, sessions_lower_bound=known)
    up, down, _ = gold_bridge.price_limit_masks(frame, sessions_known=known, sessions_lower_bound=known, limits_inside_band=("BSE",))
    assert nearest[1] == MASK_FALSE and down[1] == MASK_TRUE and up[1] == MASK_FALSE
    top, _, _ = gold_bridge.price_limit_masks(frame.assign(close=[2.06, 2.67]), sessions_known=known, sessions_lower_bound=known,
                                              limits_inside_band=("BSE",))
    assert top[1] == MASK_TRUE
    main = frame.assign(symbol="600000.SH", close=[2.05, 1.85])                      # Shanghai rounds 1.845 to the nearest cent
    _, down, _ = gold_bridge.price_limit_masks(main, sessions_known=known, sessions_lower_bound=known, limits_inside_band=("BSE",))
    assert down[1] == MASK_TRUE


# -- reading the panel ----------------------------------------------------------------------------------
def written(folder, *, missing=(), differences=(), status="INCOMPLETE", bars="COMPLETE", undated=()):
    folder.mkdir()
    panel_of([10.0, 10.0, 10.0]).to_parquet(folder / forward.PANEL_FILE)
    pd.DataFrame(missing, columns=["symbol", "trade_date", "what"]).astype({"trade_date": "datetime64[ns]"}).to_parquet(folder / forward.MISSING_FILE)
    pd.DataFrame(differences, columns=["symbol", "trade_date", "check"]).astype({"trade_date": "datetime64[ns]"}).to_parquet(
        folder / forward.DIFFERENCES_FILE)
    (folder / forward.MANIFEST_FILE).write_text(json.dumps({
        "dataset": forward.DATASET, "status": status, "bars_status": bars, "without_listing_date": list(undated), "window": ["2026-07-23", "2026-07-27"],
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}}))
    return folder


def test_a_complete_panel_is_read_and_an_incomplete_one_only_with_every_gap_named(tmp_path):
    panel, manifest = forward.load_forward_panel(written(tmp_path / "a", status="COMPLETE", missing=[("A", DAYS[0], "limit_undecided")]))
    assert len(panel) == 3 and manifest["status"] == "COMPLETE"
    folder = written(tmp_path / "b", bars="INCOMPLETE", undated=["U"], differences=[("A", DAYS[2], "previous_close")],
                     missing=[("A", DAYS[0], "st_unknown"), ("B", DAYS[2], "st_unknown")])
    every = {"st_unknown": ["A", "B"], "published_previous_close": ["A"], "without_listing_date": ["U"], "bars_status": ["INCOMPLETE"]}
    assert len(forward.load_forward_panel(folder, accepted=every)[0]) == 3
    with pytest.raises(ValueError, match="not accepted"):
        forward.load_forward_panel(folder)
    for kind in every:
        with pytest.raises(ValueError, match=kind):
            forward.load_forward_panel(folder, accepted={k: v for k, v in every.items() if k != kind})
    with pytest.raises(ValueError, match="'st_unknown': \\['B'\\]"):
        forward.load_forward_panel(folder, accepted={**every, "st_unknown": ["A"]})
    later, _ = forward.load_forward_panel(folder, accepted={**every, "st_unknown": ["B"]}, since="2026-07-27")   # A's gap is older
    assert later["trade_date"].tolist() == [DAYS[2]]
    old = written(tmp_path / "c", differences=[("A", DAYS[0], "previous_close")])
    assert len(forward.load_forward_panel(old, since="2026-07-27")[0]) == 1                                     # nor does an older difference count


@pytest.mark.parametrize("name", [forward.PANEL_FILE, forward.MISSING_FILE, forward.DIFFERENCES_FILE])
def test_a_file_the_manifest_does_not_describe_is_not_read(tmp_path, name):
    folder = written(tmp_path / "a", status="COMPLETE")
    (folder / name).write_bytes((folder / name).read_bytes() + b"x")
    with pytest.raises(ValueError, match="not the file its manifest describes"):
        forward.load_forward_panel(folder)


def test_a_status_its_own_tables_contradict_is_not_believed(tmp_path):
    with pytest.raises(ValueError, match="contradicts"):
        forward.load_forward_panel(written(tmp_path / "a", status="COMPLETE", missing=[("A", DAYS[0], "st_unknown")]))
