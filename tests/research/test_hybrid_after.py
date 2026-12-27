"""quantagent.research.hybrid_after: where the net excess of a judged book came from, on made-up prices."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from quantagent.research import alpha_result as result
from quantagent.research import hybrid_after as after

DAYS = pd.bdate_range("2019-01-02", periods=700)


class Prices(SimpleNamespace):
    def __getitem__(self, name):
        return self.x[name]


@pytest.fixture
def market():
    """60 stocks; the small ones rise by 0.1 per cent a day more than the large ones."""
    draw, stocks = np.random.default_rng(4), 60
    cap = np.repeat(np.arange(1.0, stocks + 1)[:, None], len(DAYS), 1)
    ret = draw.normal(0, 0.01, (stocks, len(DAYS))) + np.where(np.arange(stocks) < 20, 1e-3, 0)[:, None]
    close = 10 * np.exp(np.cumsum(ret, 1))
    x = {"close": close, "market_cap": cap, "universe": np.ones_like(cap, bool), "limit_up": np.zeros_like(cap), "amount": np.ones_like(cap)}
    return Prices(x=x, sessions=DAYS)


def test_a_list_is_bought_a_session_later_and_kept_until_the_next_purchase():
    assert after.periods([10, 15, 20], 40) == [(10, 11, 16), (15, 16, 21)]              # the evaluator's last value is that of the last purchase, 21
    assert after.periods([10, 15, 38], 40) == [(10, 11, 16), (15, 16, 39)] and after.periods([10, 15, 39], 40) == [(10, 11, 16)]      # nobody can buy after the last session


def test_what_a_yuan_became_by_hand():
    close = np.array([[1, 2, 3, np.nan], [4, np.nan, np.nan, np.nan], [9, 9, 9, 9.0]])
    np.testing.assert_allclose(after.worth(close, np.array([0, 1]), 1, 3), [[1, 1.5, 1.5], [1, 1, 1]])
    with pytest.raises(ValueError, match="no price"):
        after.worth(close, np.array([1]), 3, 3)


def test_the_returns_of_a_style_by_hand(market):
    days, cap = np.arange(20, 690, 5), market["market_cap"]
    values = {"small size": cap[:, days].copy(), "value": cap[:, days].copy()}
    values["value"][:10] = np.nan                                                        # ten without a value: fifths of fifty
    market.x["universe"][55:] = False
    got = after.style_returns(market, days, values)
    assert got.index.equals(DAYS[22:687]) and list(got) == ["small size", "value"]
    close = market["close"]

    def fifth(at, day):                          # held since the close of session 26, seen on session 29
        return close[at, day].__truediv__(close[at, 26]).mean() / close[at, day - 1].__truediv__(close[at, 26]).mean() - 1

    assert got["small size"].iloc[29 - 22] == pytest.approx(fifth(slice(0, 11), 29) - fifth(slice(44, 55), 29))
    assert got["value"].iloc[29 - 22] == pytest.approx(fifth(slice(46, 55), 29) - fifth(slice(10, 19), 29))
    assert got["small size"].mean() * 252 == pytest.approx(0.25, abs=0.12)
    values["value"][:] = np.nan
    with pytest.raises(ValueError, match="no values"):
        after.style_returns(market, days, values)


def test_the_styles_and_what_is_left_add_up(monkeypatch):
    draw = np.random.default_rng(1)
    styles = pd.DataFrame(draw.normal(2.5e-3, 5e-3, (690, 5)), DAYS[10:], list(after.STYLES))
    own = pd.Series(draw.normal(0, 1e-3, 700), DAYS) + 2e-4
    excess = own + 0.4 * styles["value"].reindex(DAYS).fillna(0) - 0.2 * styles["reversal"].reindex(DAYS).fillna(0)
    given, interval = [], result.interval
    monkeypatch.setattr(result, "interval", lambda daily: given.append(daily) or interval(daily))
    got = after.on_styles(excess, styles)
    slopes = {name: one["slope"] for name, one in got["styles"].items()}
    assert slopes["value"]["estimate"] == pytest.approx(0.4, abs=0.05) and slopes["reversal"]["estimate"] == pytest.approx(-0.2, abs=0.03) and abs(slopes["small size"]["estimate"]) < 0.05
    assert all(one["low"] < one["estimate"] < one["high"] and one["high"] - one["low"] < 0.06 for one in slopes.values())
    left = got["left without the styles, pp a year"]
    assert left["low"] < 5.04 < left["high"] and got["share of the variance explained"] > 0.7
    assert left["estimate"] + sum(one["explains, pp a year"] for one in got["styles"].values()) == pytest.approx(result.interval(excess)["estimate"])
    x = np.column_stack([np.ones(700), styles.reindex(DAYS).fillna(0)])
    np.testing.assert_allclose([left["estimate"] / 25_200, *(one["estimate"] for one in slopes.values())], np.linalg.lstsq(x, excess, rcond=None)[0])
    # the error of the slopes is in the interval of what is left: White's formula for the intercept, on days that do not depend on each other
    rest, turn = excess - x @ np.linalg.lstsq(x, excess, rcond=None)[0], np.linalg.inv(x.T @ x)
    white = np.sqrt((turn @ (x.T * rest.to_numpy() ** 2 @ x) @ turn)[0, 0]) * 25_200
    assert np.sqrt(((given[0] - given[0].mean()) ** 2).sum()) / 700 * 25_200 == pytest.approx(white) and left["standard_error"] == pytest.approx(white, rel=0.25)
    assert white > 1.25 * rest.std() / 700 ** 0.5 * 25_200                               # what it would be without the error of the slopes


@pytest.mark.parametrize("wrong", ["a gap", "another day"])
def test_days_that_do_not_fit_stop_it(wrong):
    styles = pd.DataFrame(np.random.default_rng(1).normal(size=(700, 5)), DAYS, list(after.STYLES))
    styles = styles.drop(DAYS[50]) if wrong == "a gap" else styles
    with pytest.raises(ValueError, match="a style has"):
        after.on_styles(pd.Series(0.001, DAYS if wrong == "a gap" else DAYS[:-1]), styles)


def test_the_thirds_add_up_and_name_the_right_one(market):
    days = np.arange(20, 690, 5)
    small_only = {int(t): np.arange(0, 20) for t in days}                               # the whole small third: nothing is chosen, all is weight
    close = market["close"]

    def excess_of(book, cost):
        parts = []
        for t, bought, last in after.periods(list(book), len(DAYS)):
            one, all_ = (after.worth(close, at, bought, last).mean(0) for at in (book[t], np.arange(60)))
            parts.append(pd.Series(one[1:] / one[:-1] - all_[1:] / all_[:-1] - cost, DAYS[bought + 1:last + 1]))
        return pd.concat(parts).reindex(DAYS[:687]).fillna(0.0)

    excess = excess_of(small_only, 1e-4)
    got = after.by_size(market, small_only, excess)
    parts = {name: one["estimate"] for name, one in got["parts, pp a year"].items()}
    assert all(abs(parts[f"chosen among the {name} third"]) < 1e-9 for name in after.SIZES) and parts["weights of the three thirds"] > 8
    assert parts["costs and all else"] == pytest.approx(-1e-4 * 665 / 687 * 25_200) and sum(parts.values()) == pytest.approx(excess.mean() * 25_200)
    assert got["mean share of the book"] == pytest.approx({"small": 1, "middle": 0, "large": 0})

    ends = {t: close[:, min(t + 6, len(DAYS) - 1)] / close[:, t + 1] for t in small_only}
    best = {t: np.concatenate([np.arange(0, 20), np.arange(20, 40), 40 + np.sort(np.argsort(ends[t][40:])[-10:])]) for t in small_only}      # it knows the winners among the large
    got = after.by_size(market, best, excess_of(best, 0))
    parts = {name: one["estimate"] for name, one in got["parts, pp a year"].items()}
    # the better half of normal numbers lies 0.8 of their spread, here 2.2 per cent in five days, above the mean
    assert parts["chosen among the large third"] == pytest.approx(0.2 * 0.8 * 2.2 * 50.4, abs=2) and abs(parts["chosen among the small third"]) < 1e-9 and abs(parts["costs and all else"]) < 1e-9
    assert got["mean share of the book"]["large"] == pytest.approx(0.2, abs=0.01)
    years = got["parts by year, pp of that year"]
    assert set(years) == {2019, 2020, 2021} and all(sum(v for k, v in one.items() if k != "net excess") == pytest.approx(one["net excess"]) for one in years.values())
    assert sum(one["net excess"] for one in years.values()) == pytest.approx(excess_of(best, 0).sum() * 100)
    market.x["universe"][3] = False
    with pytest.raises(ValueError, match="not eligible"):
        after.by_size(market, small_only, excess)


# -- known differences of the price steps ---------------------------------------------------------------------

LONG = pd.bdate_range("2019-01-02", periods=300)
STEP, OURS_RIGHT, NOT_HELD, OF_R0, UNKNOWN = "600001.SH", "600002.SH", "600003.SH", "600004.SH", "600005.SH"


def _panel(ratio=None, stocks=(STEP, OURS_RIGHT, NOT_HELD, OF_R0, UNKNOWN)):
    """Flat prices at 10. On session 50 of the first stock our panel gives one new share for each old one and the price halves."""
    rows = pd.MultiIndex.from_product([stocks, LONG], names=["symbol", "trade_date"]).to_frame(index=False).assign(close=10.0, volume=1e9, ca_share_ratio=0.0, ca_cash_per_share=0.0, delisting_writeoff=False)
    there = rows["symbol"].eq(STEP) & (rows["trade_date"] >= LONG[50])
    rows.loc[there, "close"] = 5.0
    rows.loc[there & (rows["trade_date"] == LONG[50]), "ca_share_ratio"] = 1.0 if ratio is None else ratio
    for name in ("is_suspended", "is_st", "is_limit_up", "is_limit_down"):
        rows[name] = False
    return rows.assign(amount=rows["close"] * rows["volume"])


def _list(**changes):
    rows = pd.DataFrame([(STEP, LONG[50], 2.0, 1.5, "second"), (OURS_RIGHT, LONG[60], 2.0, 1.0, "ours"), (NOT_HELD, LONG[70], 2.0, 1.0, "none"), (OF_R0, LONG[80], 1.0, 1.1, "none"), (UNKNOWN, LONG[90], 1.0, np.nan, "none")],
                        columns=list(after.STEP_COLUMNS))
    return rows.assign(**changes)


@pytest.fixture
def simulate(tmp_path):
    """The evaluator itself: signal on the first session, bought on the second. It values the book until the purchase of the last signal, here one that changes nothing."""
    from quantagent.backtest.ashare_execution_simulator import AShareExecutionSimulationConfig, simulate_ashare_target_weights

    def run(weights, panel, cash=1e6):
        plan = weights if isinstance(next(iter(weights)), pd.Timestamp) else {LONG[0]: weights}
        targets = pd.DataFrame({**plan, LONG[150]: plan[max(plan)]}).T
        targets.attrs["target_index_semantics"] = "signal_date"
        return simulate_ashare_target_weights(targets.fillna(0.0), panel, AShareExecutionSimulationConfig(initial_cash=cash, slippage_bps=8.0, audit_log_dir=str(tmp_path / f"audit{len(list(tmp_path.iterdir()))}")))

    return run


def _on(rows, book, panel):
    bonus = int(book.corporate_action_audit["bonus_shares"].sum()) if len(book.corporate_action_audit) else 0
    return after.on_steps(rows, book.nav, book.order_audit, panel, bonus)


def test_a_step_that_is_too_large_takes_from_the_book_and_only_there(simulate):
    panel, rows = _panel(), _list()
    main = simulate({STEP: 0.2, OURS_RIGHT: 0.2, UNKNOWN: 0.1}, panel)
    everyone = simulate({OURS_RIGHT: 0.2, OF_R0: 0.3, UNKNOWN: 0.1}, panel)
    of_main, of_all = _on(rows, main, panel), _on(rows, everyone, panel)
    (one,) = of_main["corrected"]
    assert (one["symbol"], one["trade_date"]) == (STEP, str(LONG[50].date())) and one["weight"] == pytest.approx(0.2, abs=2e-3) and one["correction"] == pytest.approx(one["weight"] * (1.5 / 2 - 1))
    assert of_main["correction, pp a year"] == pytest.approx(one["correction"] * 252 * 100 / len(main.nav)) and of_main["correction, pp a year"] < 0
    (theirs,) = of_all["corrected"]                                                      # held by the benchmark alone: its step is too small
    assert theirs["symbol"] == OF_R0 and theirs["correction"] == pytest.approx(0.3 * 0.1, abs=5e-4) and of_all["correction, pp a year"] > 0
    for found in (of_main, of_all):                                                      # no second step: named and counted, not in the number
        (open_,) = found["held, and the list lacks a step: not in the number"]
        assert open_["symbol"] == UNKNOWN and open_["weight"] == pytest.approx(0.1, abs=2e-3)
        assert found["rows"] == {"in the years of the book": 5, "the third source supports us": 1, "without one of the steps": 1, "with both steps, not held": 2, "corrected": 1}
    lacks = _on(rows.assign(step_ours=np.nan), main, panel)
    assert lacks["correction, pp a year"] == 0 and len(lacks["held, and the list lacks a step: not in the number"]) == 2
    # the evaluator with the smaller step loses what the correction says
    true = simulate({STEP: 0.2, OURS_RIGHT: 0.2, UNKNOWN: 0.1}, _panel(0.5))
    assert true.nav.iloc[-1] / main.nav.iloc[-1] - 1 == pytest.approx(one["correction"], abs=2e-4)


def test_the_book_must_hold_the_stock_over_the_night_of_the_step(simulate):
    panel = _panel()
    late = simulate({LONG[49]: {STEP: 0.2}, LONG[60]: {STEP: 0.2}}, panel)                 # bought at the close of the very day
    assert _on(_list(), late, panel)["corrected"] == []
    sold = simulate({LONG[0]: {STEP: 0.2}, LONG[49]: {STEP: 0.0}, LONG[60]: {STEP: 0.0}}, panel)      # sold at the close of the day: it was there
    assert len(_on(_list(), sold, panel)["corrected"]) == 1
    gone = simulate({LONG[0]: {STEP: 0.2}, LONG[48]: {STEP: 0.0}}, panel)
    assert _on(_list(), gone, panel)["corrected"] == []


def test_the_shares_are_those_of_the_evaluator(simulate):
    """Purchases, sales, bonus shares with a fraction, a stock that is struck off: every day of every stock."""
    panel = _panel()
    panel.loc[panel["symbol"].eq(OURS_RIGHT) & panel["trade_date"].isin(LONG[[20, 90]]), "ca_share_ratio"] = 0.137
    panel.loc[panel["symbol"].eq(OF_R0) & (panel["trade_date"] == LONG[120]), "delisting_writeoff"] = True
    plan = {LONG[0]: {STEP: 0.2, OURS_RIGHT: 0.3, OF_R0: 0.2}, LONG[30]: {STEP: 0.1, OURS_RIGHT: 0.4, OF_R0: 0.2}, LONG[70]: {STEP: 0.3, OURS_RIGHT: 0.1, OF_R0: 0.2}, LONG[100]: {OURS_RIGHT: 0.2, OF_R0: 0.2}}
    book = simulate(plan, panel)
    asked = pd.MultiIndex.from_product([[STEP, OURS_RIGHT, OF_R0], LONG[2:152]], names=["symbol", "trade_date"]).to_frame(index=False)
    shares, bonus = after.shares_brought(book.order_audit, panel, asked)
    at_close = book.position_history.assign(shares=lambda d: d["available_shares"] + d["frozen_shares"]).set_index(["symbol", "trade_date"])["shares"]
    fills = book.order_audit.assign(x=lambda d: d["filled_quantity"] * np.where(d["side"].str.lower() == "buy", 1, -1)).groupby(["symbol", "trade_date"])["x"].sum()
    keys = pd.MultiIndex.from_frame(asked)
    assert np.array_equal(shares.to_numpy(), (at_close.reindex(keys, fill_value=0) - fills.reindex(keys, fill_value=0)).to_numpy()) and len(fills) >= 8 and (shares > 0).sum() > 300
    audit = book.corporate_action_audit
    assert bonus == audit.loc[audit["basis"] != "delisting_writeoff", "bonus_shares"].sum() > 0
    refused = pd.concat([book.order_audit, pd.DataFrame({"symbol": [STEP], "trade_date": [LONG[10]], "side": [None], "filled_quantity": [0]})])
    assert after.shares_brought(refused, panel, asked)[0].equals(shares)                  # an order that was never filled says nothing
    later = panel.assign(ca_share_ratio=panel["ca_share_ratio"].mask(panel["trade_date"] == LONG[200], 1.0))
    assert after.on_steps(_list(), book.nav, book.order_audit, later, bonus) == after.on_steps(_list(), book.nav, book.order_audit, panel, bonus)     # after the last day of the book
    with pytest.raises(ValueError, match="evaluator wrote down"):
        after.on_steps(_list(), book.nav, book.order_audit, panel, bonus + 1)
    with pytest.raises(ValueError, match="more than it had"):
        after.shares_brought(book.order_audit.assign(side="SELL"), panel, asked)
    with pytest.raises(ValueError, match="no price"):
        after.on_steps(_list(), book.nav, book.order_audit, panel.assign(close=panel["close"].where(panel["trade_date"] != LONG[50])), bonus)
    with pytest.raises(ValueError, match="book has no value"):
        after.on_steps(_list(trade_date=pd.Timestamp("2019-03-02")).iloc[:1], book.nav, book.order_audit, panel, bonus)


def test_the_list_must_be_whole(tmp_path):
    path, manifest = tmp_path / "list.parquet", tmp_path / "manifest.json"

    def ask(rows, named=True):
        rows.to_parquet(path)
        manifest.write_text(after.hash_file(path) if named else "{}")
        return after.step_differences(path, manifest)

    assert ask(_list().iloc[::-1].assign(st=True)).equals(_list())                        # more columns are no harm; the order is ours
    with pytest.raises(ValueError, match="does not name this"):
        ask(_list(), named=False)
    for name in after.STEP_COLUMNS:
        with pytest.raises(ValueError, match=f"lacks .*{name}"):
            ask(_list().drop(columns=name))
    for wrong in (_list().iloc[:0], pd.concat([_list(), _list().iloc[:1]]), _list(third_supports="us"), _list(trade_date=pd.NaT)):
        with pytest.raises(ValueError, match="is empty, has a stock twice"):
            ask(wrong)
    assert ask(_list(step_ours=np.nan))["step_ours"].isna().all()                         # a day after the last one of our panel
    for wrong in (_list(step_ours=0.0), _list(step_second=-1.0), _list(step_second=np.inf)):
        with pytest.raises(ValueError, match="no positive number"):
            ask(wrong)
    for gone in (path, manifest):
        ask(_list())
        gone.unlink()
        with pytest.raises(OSError):
            after.step_differences(path, manifest)


@pytest.mark.parametrize(("verdict", "low", "high", "gap", "main", "everyone", "then"), [
    ("EFFECTIVE", 0.3, 9, 5, -0.5, -0.1, "CANNOT TELL"), ("EFFECTIVE", 0.3, 9, 5, -0.5, -0.3, None), ("EFFECTIVE", 0.3, 9, 5, 0.0, 0.4, "CANNOT TELL"), ("CANNOT TELL", -4, 3.2, 1, -0.3, 0.0, "CLOSED (this configuration)"),
    ("GOAL REACHED IN DEVELOPMENT", 2, 20, 10.1, -0.2, 0.0, "EFFECTIVE"), ("CANNOT TELL", -0.1, 9, 5, 0.5, 0.0, None), ("CLOSED (this configuration)", -5, 2.9, 0, 0.5, 0.0, None)])
def test_a_worse_verdict_must_be_said_and_a_better_one_is_not(verdict, low, high, gap, main, everyone, then):
    metrics = {"net excess a year, pp": {"estimate": gap, "low": low, "high": high}, "difference of yearly growth, pp": gap, "gates": {"one": {"pass": True}}}
    assert result.verdict(low, high, gap, True) == verdict and after.BEST_FIRST == ("GOAL REACHED IN DEVELOPMENT", "EFFECTIVE", "CANNOT TELL", "CLOSED (this configuration)")
    found = after.with_correction(verdict, metrics, _own(main), _own(everyone))
    assert found["correction of the net excess, pp a year"] == pytest.approx(main - everyone)
    assert found["the conclusion must say"] == (f"with this correction the verdict would be {then}, which is worse than {verdict}; the gates were not computed again" if then else None)
    assert "not computed again" in found["the gates"] and found["one row of the list is an exception"][0].startswith("600145.SH 2020-06-30: the panel books no share")


def _own(correction: float, held: list | None = None) -> dict:
    return {"correction, pp a year": correction, "held, and the formula does not apply": held or []}


def test_no_number_when_a_book_held_the_stock_without_an_entry_in_the_panel(simulate, monkeypatch):
    assert set(after.NOT_FOR_THE_FORMULA) == {("600145.SH", "2020-06-30")}
    stock, day = STEP, str(LONG[50].date())
    panel, rows = _panel(), _list()
    book, without = simulate({STEP: 0.2, OF_R0: 0.2}, panel), simulate({OF_R0: 0.2}, panel)
    assert _on(rows, book, panel)["held, and the formula does not apply"] == []
    monkeypatch.setattr(after, "NOT_FOR_THE_FORMULA", {(stock, day): "no entry in the panel"})
    found = _on(rows, book, panel)
    (held,) = found["held, and the formula does not apply"]
    assert (held["symbol"], held["trade_date"]) == (stock, day) and held["weight"] > 0
    metrics = {"net excess a year, pp": {"estimate": 5.0, "low": 1.0, "high": 9.0}, "difference of yearly growth, pp": 5.0, "gates": {"one": {"pass": True}}}
    for main, everyone, who in ((found, _own(0.0), "the main book"), (_own(0.0), found, "the benchmark")):
        said = after.with_correction("EFFECTIVE", metrics, main, everyone)
        assert said["correction of the net excess, pp a year"] is None and who in said["the conclusion must say"] and "no correction may be quoted" in said["the conclusion must say"]
    assert _on(rows, without, panel)["held, and the formula does not apply"] == []


def test_a_list_is_held_on_the_days_on_which_the_evaluator_values_the_book(simulate):
    """Its last value is that of the last purchase, so neither the styles nor the thirds may say anything about the sessions after it."""
    signals = [0, 5, 10, 150]
    nav = simulate({LONG[t]: {OURS_RIGHT: 0.3, OF_R0: 0.3} for t in signals}, _panel()).nav
    held = after.periods(signals, len(LONG))
    days = [day for _, bought, last in held for day in LONG[bought + 1:last + 1]]
    assert pd.DatetimeIndex([LONG[held[0][1]], *days]).equals(pd.DatetimeIndex(nav.index))
