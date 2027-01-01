"""The published trading characteristics: against a second, plain program, against truncated files, and against planted faults."""
from __future__ import annotations

import dataclasses
import math
import sys
import types
from math import isnan, log
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare.industry_sw import industry_codes
from quantagent.factors import fields
from quantagent.factors import published_items as pi
from scripts import u0_published_items as table
from scripts.u0_published_items import until
from scripts.u0_published_items_plain import NONE, Everyone, no_flows, same


@pytest.fixture
def torch_is_there() -> None:
    """The stocks that are scored come from the studies' own module, which loads torch. The file runs whole in the job that has it."""
    pytest.importorskip("torch")

# -- a made-up market ------------------------------------------------------------------------------

CALENDAR = pd.bdate_range("2009-01-01", "2016-12-30").drop("2016-01-01")
SESSIONS = CALENDAR[CALENDAR >= "2012-01-04"]
FIRST = int(SESSIONS.searchsorted(pd.Timestamp("2016-01-04")))
NAMES = [f"{n:06d}.SZ" for n in range(1, 10)] + [f"{n}.SH" for n in range(600010, 600018)]
PLAIN, SPLIT, OFTEN, LONG, YOUNG, WARNED, SMALL, HOLES, GONE, LATE, MOVED = NAMES[:11]              # what each of these is, see below
QUIET, RESTING, FILED, STEPPED, UNSEEN, SILENT = NAMES[11:]
IN_THE_HALT = "2016-06-08"                       # RESTING has a row on 2 March and the next one after this day
LISTED_LATE = int(SESSIONS.searchsorted(pd.Timestamp("2015-10-12")))


def _world() -> dict:
    """Seventeen stocks. ``SPLIT`` gives ten for ten and pays inside a halt, ``OFTEN`` is halted again and again, ``LONG`` for four months, ``YOUNG`` is listed late in
    2015, ``WARNED`` is ST for a while, ``SMALL`` trades few shares and on some days almost none, ``HOLES`` lacks rows and has a day nobody explains, ``GONE`` is
    delisted, of ``LATE`` the share capital is known late, of ``FILED`` new shares are known four weeks after they are there, ``MOVED`` changes its industry and that is known ten
    sessions later, ``OFTEN`` changes it on a day known for years, ``SILENT`` has no amounts for six weeks and, like ``LATE``, a step of the factor that nobody explains, ``STEPPED`` has no rows around the start
    of 2016 and another factor after them, ``LONG`` and ``QUIET`` have a dividend on record that the panel does not enter (in a halt, and where rows are missing), ``UNSEEN`` was listed
    long before its first row, ``RESTING`` is halted for 75 sessions of 2016 and the panels lack the rows 1088 to 1157 of them, ``SMALL`` is at its limit for some days. Dividends: ``PLAIN`` every year, two begin, two stop, ``YOUNG`` pays a hundred sessions
    after its listing."""
    g, size = np.random.default_rng(7), len(SESSIONS)
    common = g.normal(0.0004, 0.012, size) * np.where(g.random(size) < 0.05, 2.5, 1)
    cash = {PLAIN: {t: 0.3 for t in range(110, size, 250)}, SPLIT: {1105: 0.5}, WARNED: {600: 0.1, 1210: 0.2}, MOVED: {840: 0.4}, RESTING: {900: 0.2, 1000: 0.1}, HOLES: {1120: 0.1}, YOUNG: {LISTED_LATE + 100: 0.2}}
    panel, shares = [], []
    for n, symbol in enumerate(NAMES):
        slow = np.r_[0.0, common[:-1]]
        r = (0.5 + 0.08 * n) * common + 0.2 * (n % 3) * slow + g.standard_t(5, size) * 0.013
        volume = np.exp(g.normal(np.log(3e6 if symbol != SMALL else 1.6e5), 0.5, size)).round()
        if symbol == SMALL:
            volume[1005:1018] = 1
        start, stop = (int(SESSIONS.searchsorted(pd.Timestamp("2015-10-12"))) if symbol == YOUNG else 0), size
        halts = {SPLIT: [(1100, 1110)], LONG: [(1090, 1175)], RESTING: [(1085, 1160)], OFTEN: [(a, a + int(g.integers(1, 9))) for a in g.integers(5, size - 10, 50)]}.get(symbol, [(int(g.integers(300, 1200)), 0)])
        for a, b in halts:
            volume[a:max(b, a + 3)] = 0
        volume[start] = 2e6
        factor, moved = np.ones(size), 0.0
        price, close = 10.0 + n, np.zeros(size)
        ex = {SPLIT: {1105: 2.0}, OFTEN: {700: 1.3}, PLAIN: {1150: 1.5, 400: 1.1}, SMALL: {1130: 1.6}}.get(symbol, {})
        for t in range(size):                    # what a halt holds back comes on the first day after it
            moved += r[t]
            if t in ex:
                price, factor[t:] = price / ex[t], factor[t:] * ex[t]
            if volume[t] > 0:
                price, moved = max(price * math.exp(moved), 0.5), 0.0
            close[t] = round(price, 2)
        wide = np.abs(g.normal(0, 0.01, (2, size)))
        f = pd.DataFrame({"symbol": symbol, "trade_date": SESSIONS, "open": close, "high": (close * (1 + wide[0])).round(2), "low": (close * (1 - wide[1])).round(2), "close": close,
                          "volume": volume, "adjust_factor": factor, "is_st": False, "is_limit_up": False, "is_limit_down": False, "is_suspended": volume == 0,
                          "suspension_status": np.where(volume == 0, "TRUE", "FALSE"), "delisting_writeoff": False, "buy_excluded": False, "ca_cash_per_share": 0.0, "ca_basis": ""})
        f["amount"] = f["volume"] * (f["high"] + f["low"]) / 2
        for t, paid in cash.get(symbol, {}).items():
            f.loc[t, ["ca_cash_per_share", "ca_basis"]] = [paid, "corporate_action"]
        if symbol == LATE:
            f.loc[1100, ["ca_cash_per_share", "ca_basis"]] = [1.7, "factor_value_equivalent"]
        f.loc[list(ex), "ca_basis"] = "corporate_action"                               # new shares, with cash or without
        if symbol == WARNED:
            f.loc[1080:1200, "is_st"] = True
        if symbol == HOLES:
            f.loc[1120, ["volume", "amount", "is_suspended", "suspension_status"]] = [0.0, 0.0, True, "UNKNOWN"]
            f = f.drop(range(900, 905))
        if symbol == GONE:
            f.loc[1130:1159, "buy_excluded"], f.loc[1160:1170, "delisting_writeoff"] = True, True
            stop = 1171
        if symbol == SILENT:
            f.loc[1180:1209, "amount"] = np.nan
            f.loc[800, ["ca_cash_per_share", "ca_basis"]] = [0.9, "factor_value_equivalent"]
        if symbol == SMALL:
            f.loc[1190:1194, "is_limit_up"] = True
        if symbol == STEPPED:
            f.loc[1047:, "adjust_factor"] *= 1.25
        f = f.drop({STEPPED: range(1036, 1047), QUIET: range(800, 806), RESTING: range(1088, 1158), UNSEEN: range(800)}.get(symbol, []))
        panel.append(f.iloc[start:stop] if symbol != HOLES else f)
        count, tradable = 1e8 * (1 + n % 4), 4e7 * (1 + n % 3)
        steps = [(SESSIONS[1060] if symbol == LATE else CALENDAR[0], 1.0), *((SESSIONS[t], factor[t]) for t in ex)]
        shares.append(pd.DataFrame({"symbol": symbol, "effective_date": [d for d, _ in steps], "notice_date": [d for d, _ in steps], "available_at": [d for d, _ in steps],
                                    "total_shares": [count * x for _, x in steps], "listed_a_shares": [tradable * x for _, x in steps], "quality_status": "OK"}))
        if symbol == FILED:
            shares.append(shares[-1].assign(effective_date=SESSIONS[1200], notice_date=SESSIONS[1219], available_at=SESSIONS[1220], total_shares=1.5 * count, listed_a_shares=1.5 * tradable))
    industry = {s: "SW:A" if n < 9 else "SW:B" if n < 15 else "SW:C" for n, s in enumerate(NAMES)}
    rows = [(s, name, SESSIONS[0], pd.NaT, SESSIONS[0]) for s, name in industry.items() if s not in (MOVED, OFTEN)]
    rows += [(OFTEN, "SW:A", SESSIONS[0], SESSIONS[1239], SESSIONS[0]), (OFTEN, "SW:B", SESSIONS[1240], pd.NaT, SESSIONS[0])]
    rows += [(MOVED, "SW:B", SESSIONS[0], SESSIONS[1149], SESSIONS[0]), (MOVED, "SW:A", SESSIONS[1150], pd.NaT, SESSIONS[1160])]
    listed = pd.Series({s: SESSIONS[0] - pd.Timedelta(days=40 * n + 200) for n, s in enumerate(NAMES)})
    listed[YOUNG] = pd.Timestamp("2015-10-12")
    panel = pd.concat(panel, ignore_index=True)
    records = [(s, SESSIONS[t], x) for s, days in cash.items() for t, x in days.items()]
    records += [(LONG, SESSIONS[1130], 0.05), (QUIET, SESSIONS[803], 0.05), (YOUNG, SESSIONS[900], 0.05), (OFTEN, SESSIONS[700], 0.0), (NAMES[8], SESSIONS[1200], 0.05)]
    return dict(dividends=pd.DataFrame(records, columns=["symbol", "ex_date", "cash_dividend_per_share"]), panel=panel.assign(available_at=panel["trade_date"] + pd.Timedelta(hours=15)), shares=pd.concat(shares, ignore_index=True),
                membership=pd.DataFrame(rows, columns=["symbol", "industry", "start_date", "end_date", "available_at"]), listed=listed, calendar=CALENDAR)


@pytest.fixture(scope="module")
def world():
    return _world()


def _built(world, module=pi):
    p = module.trading(**world)
    return p, module.compute(p, FIRST)


@pytest.fixture(scope="module")
def built(world):
    return _built(world)


@pytest.fixture(scope="module")
def truth(world):
    """{(stock, session): its items} by the plain program, for the sessions that matter and some drawn at random."""
    everyone, g, of = Everyone(**world), np.random.default_rng(3), {s: n for n, s in enumerate(NAMES)}
    cells = {(i, j) for i in range(len(NAMES)) for j in (FIRST, len(SESSIONS) - 1)}
    cells |= {(of[s], j) for s, days in {SPLIT: (1099, 1104, 1105, 1110, 1118), WARNED: (1100, 1209, 1210),
                                         HOLES: (1120, 1125, 1132, 1142, 1152), GONE: (1159, 1165), LATE: (1059, 1070, 1080, 1101), MOVED: (1089, 1090, 1155, 1160), PLAIN: (1109, 1110, 1111, 1155), SMALL: (1140, 1160),
                                         FILED: (1205, 1214, 1225), SILENT: (1049, 1050, 1299, 1300), LONG: (1089, 1100, 1129, 1130, 1174, 1175, 1200, 1250),
                                         QUIET: (1052, 1055, 1056), STEPPED: (1047, 1064, 1292, 1296, 1297), UNSEEN: (1049, 1050, 1299, 1300), YOUNG: (1050, 1100, 1180, LISTED_LATE + 248, LISTED_LATE + 249), OFTEN: (1239, 1240),
                                         RESTING: (1087, 1158, 1160, 1161, 1175, 1200, 1237, 1299)}.items() for j in days}
    cells |= {(int(g.integers(len(NAMES))), int(g.integers(FIRST, len(SESSIONS)))) for _ in range(70)}
    return {cell: everyone.items(*cell) for cell in sorted(cells)}


def _wrong(out, truth) -> set[str]:
    return {name for (i, j), items in truth.items() for name, x in items.items() if not same(name, float(out[name][i, j - FIRST]), x)}


# -- the tests ----------------------------------------------------------------------------------------

def test_there_are_71_items_each_with_its_paper_and_its_unit(built):
    assert len(pi.ITEMS) == 71 and set(built[1]) == set(pi.ITEMS) and all(x.formula and x.unit and x.paper for x in pi.ITEMS.values())
    assert all(x.dtype == np.float32 and x.shape == (17, len(SESSIONS) - FIRST) and not np.isinf(x).any() for x in built[1].values())


def test_the_arrays_are_those_of_the_plain_program(built, truth):
    assert _wrong(built[1], truth) == set()
    values = {name: [x[name] for x in truth.values()] for name in pi.ITEMS}
    assert {name for name, x in values.items() if sum(not isnan(v) for v in x) < 60 or not any(map(isnan, x))} == set()
    assert all({0.0, 1.0} <= set(values[name]) for name in ("dividend_start", "dividend_stop")) and max(values["lm_20"]) > 5


def test_the_highest_close_is_also_that_of_a_halted_day(built):
    """The halt at the start of the window carries a price from before it."""
    i, j = NAMES.index(PLAIN), 1200
    close, traded = built[0].kept_close.copy(), built[0].traded.copy()
    close[i, j - 249:j - 239], traded[i, j - 249:j - 239] = 1000.0, False
    p = dataclasses.replace(built[0], close=close, kept_close=close, traded=traded)
    assert pi.of_stock(p, i, FIRST, pi.market(built[0], FIRST))["high_250"][j - FIRST] == close[i, j] / 1000.0


def _both(world, name: str, cells: dict) -> None:
    """Both programs have these figures, worked out by hand."""
    out, everyone = _built(world)[1], Everyone(**world)
    for (symbol, t), x in cells.items():
        i = NAMES.index(symbol)
        assert float(out[name][i, t - FIRST]) == pytest.approx(x, rel=1e-6, nan_ok=True), (name, symbol, t)
        assert everyone.items(i, t)[name] == pytest.approx(x, rel=1e-6, nan_ok=True), (name, symbol, t)


def _closes(panel: pd.DataFrame, symbol: str) -> dict[int, float]:
    """Session -> adjusted close, for the rows that there are."""
    rows = panel[panel["symbol"] == symbol]
    return dict(zip(SESSIONS.get_indexer(rows["trade_date"]).tolist(), (rows["close"] * rows["adjust_factor"]).tolist()))


def test_a_halt_without_rows_keeps_the_last_close(world):
    """RESTING traded last on 1084, has rows without a trade up to 1087 and from 1158 on, and trades again on 1160. The start of a span may fall between."""
    close = _closes(world["panel"], RESTING)
    last = close[1084]
    assert set(close) == {*range(1088), *range(1158, len(SESSIONS))} and close[1087] == close[1158] == last != close[1160]
    _both(world, "r_20_0", {(RESTING, 1177): close[1177] / last - 1, (RESTING, 1174): close[1174] / last - 1, (RESTING, 1173): NONE, (RESTING, 1158): NONE})     # 1160 to 1174: 15 trades
    _both(world, "r_80_20", {(RESTING, 1237): close[1217] / last - 1, (RESTING, 1224): close[1204] / last - 1, (RESTING, 1223): NONE, (RESTING, 1250): close[1230] / close[1170] - 1})


def test_the_highest_close_of_a_window_may_be_that_of_a_halt_without_rows(world):
    """PLAIN closes far above everything on 1039, and the panels lack its rows of 1040 to 1061: the windows that begin there have that close, those that begin with 1062 do not."""
    panel = world["panel"].copy()
    own = panel["symbol"].eq(PLAIN)
    panel.loc[own & panel["trade_date"].eq(SESSIONS[1039]), ["high", "close"]] = 500.0
    panel = panel[~(own & panel["trade_date"].isin(SESSIONS[1040:1062]))]
    close, world = _closes(panel, PLAIN), {**world, "panel": panel}
    assert close[1039] == 550.0 > max(x for t, x in close.items() if t != 1039)                    # 500 and one new share for ten in 400
    _both(world, "high_250", {(PLAIN, t): close[t] / 550.0 for t in (1289, 1300)})                 # from 1040 and from 1051 on
    _both(world, "r_250_20", {(PLAIN, t): close[t - 20] / 550.0 - 1 for t in (1289, 1290, 1300)})
    _both(world, "season_1", {(PLAIN, 1300): NONE})                                                # nine trades between 1050 and 1070


def test_the_first_return_after_a_halt_without_rows_is_not_known(world, built):
    i = NAMES.index(RESTING)
    assert np.isnan(built[0].ret1[i, 1158]) and np.isnan(built[0].close[i, 1088:1158]).all() and np.isfinite(built[0].kept_close[i, 1088:1158]).all()
    gone = NAMES.index(GONE)
    assert np.isnan(built[0].kept_close[gone, 1171:]).all() and np.isnan(built[0].kept_cap[NAMES.index(UNSEEN), :800]).all()          # nothing after the last row, or before the first


def test_the_market_counts_a_halt_without_rows_once_its_end_is_known(built):
    """P of the liquidity betas by hand. The block before the newest one ends on 1100 for the signal day 1120, and before the third newest for 1160."""
    p, size, i = built[0], pi.market(built[0], FIRST).size, NAMES.index(RESTING)
    then = {t: math.fsum(x for x in p.market_cap[:, t] if x == x) for t in (19, 1100, 1137)}
    halted = p.market_cap[i, 1084]
    assert size[1120 - FIRST, -1] == pytest.approx(then[1100] / then[19]) and size[1157 - FIRST, -1] == pytest.approx(then[1137] / then[19])     # nobody knows yet
    assert size[1158 - FIRST, -2] == pytest.approx((math.fsum(x for x in p.market_cap[:, 1118] if x == x) + halted) / then[19])
    assert size[1160 - FIRST, -3] == pytest.approx((then[1100] + halted) / then[19])


def test_the_three_day_returns_lie_inside_the_window(built):
    """748 of them, of which 563 must be usable. A session without a trade costs three, two in a row cost four."""
    i, j = NAMES.index(PLAIN), 1299
    first, whole = j - 749, built[0].traded[i]
    single = [d for d in range(first + 5, j, 5) if whole[d - 4:d + 5].all()]
    halts = np.flatnonzero(~whole[first + 2:j - 2])
    assert len(halts) == 3 and halts[2] - halts[0] == 2                                            # 743 are left, and 59 single days make it 566
    for more, usable in ((0, 563), (1, 562)):
        traded = whole.copy()
        traded[single[:60]] = False
        traded[single[0] + 1:single[0] + 1 + more] = False
        assert sum(traded[d - 2:d + 1].all() for d in range(first + 2, j + 1)) == usable and traded[first - 2:first + 2].all()
        everyone = np.array(built[0].traded)
        everyone[i] = traded
        found = pi.of_stock(dataclasses.replace(built[0], traded=everyone), i, FIRST, pi.market(built[0], FIRST))["beta_fp"][j - FIRST]
        assert np.isfinite(found) == (usable == 563)


def _dividend_items(world, expected: dict) -> None:
    """Of both programs. ``expected``: stock and session -> yield, start, stop."""
    p, out = _built(world)
    everyone = Everyone(**world)
    for (symbol, t), values in expected.items():
        i = NAMES.index(symbol)
        plain = everyone.items(i, t)
        for name, x in zip(("dividend_yield", "dividend_start", "dividend_stop"), values):
            assert float(out[name][i, t - FIRST]) == pytest.approx(x, rel=1e-6, nan_ok=True), (symbol, t, name)
            assert plain[name] == pytest.approx(x, rel=1e-6, nan_ok=True), (symbol, t, name)


def test_an_unexplained_step_of_the_factor_leaves_no_dividend_item(world, built):
    """By hand, for both programs. Signal days are the sessions 1299 and 1300. PLAIN paid 0.3 a share at 610, 860 and 1110 and has such a step at 1050:
    249 and 250 sessions before. SILENT paid nothing and has one at 800: 499 and 500 sessions before. FILED has one on the signal day itself."""
    panel, last = world["panel"].copy(), 1299
    for symbol, t in ((PLAIN, 1050), (FILED, 1300)):                                  # that of SILENT is there already
        panel.loc[(panel["symbol"] == symbol) & (panel["trade_date"] == SESSIONS[t]), ["ca_basis", "ca_cash_per_share"]] = ["factor_value_equivalent", 0.9]
    paid = 0.3 * 1.1e8 / built[0].market_cap[NAMES.index(PLAIN), last + 1]             # that of 1110, on the shares of then: a hundred million and one new for ten at 400
    _dividend_items({**world, "panel": panel}, {
        (PLAIN, last): (NONE, NONE, NONE), (PLAIN, last + 1): (paid, NONE, NONE),      # a dividend on record in both windows
        (SILENT, last): (0.0, NONE, NONE), (SILENT, last + 1): (0.0, 0.0, 0.0), (FILED, last): (0.0, 0.0, 0.0), (FILED, last + 1): (NONE, NONE, NONE)})


def test_a_day_that_the_panel_does_not_mark_leaves_no_dividend_item_either(world, built):
    """By hand, for both programs: the three cases A, B and C of ALPHA_C37 section 12."""
    none, nothing = (NONE, NONE, NONE), (0.0, 0.0, 0.0)
    _dividend_items(world, {
        (STEPPED, 1047): none, (STEPPED, 1296): none, (STEPPED, 1297): (0.0, NONE, NONE),          # A: the last row of the early panel is 1035, the next one 1047
        (LONG, 1129): nothing, (LONG, 1130): none, (LONG, 1250): none,                             # B: on record at 1130, in a halt, and the factor stays
        (QUIET, 1055): none, (QUIET, 1056): (0.0, NONE, NONE),                                     # B: ex-day 803, no row before 806
        (UNSEEN, 1049): none, (UNSEEN, 1050): (0.0, NONE, NONE),                                   # C: the first row is 800, 249 and 250 sessions before
        (UNSEEN, 1299): (0.0, NONE, NONE), (UNSEEN, 1300): nothing,                                # 499 and 500 sessions before
        })
    cap = built[0].market_cap[NAMES.index(YOUNG)]
    _dividend_items(world, {                                                                       # the first row is the listing day: what was paid since then, whatever the age
        **{(YOUNG, LISTED_LATE + k): (0.0, NONE, NONE) for k in (60, 99)}, **{(YOUNG, LISTED_LATE + k): (0.2 * 1e8 / cap[LISTED_LATE + k], NONE, NONE) for k in (100, 248, 249, 300)}})
    _dividend_items({**world, "listed": world["listed"].where(world["listed"].index != FILED)}, {(FILED, 1100): none, (FILED, 1299): none})       # nobody knows since when
    _dividend_items(world, {(FILED, 1299): nothing})
    found = table.unknown_payments(built[0])
    assert found["moved"] == [[STEPPED, str(SESSIONS[1047].date())]] and found["record only"] == [[LONG, str(SESSIONS[1130].date())], [QUIET, str(SESSIONS[806].date())]]
    assert found["marked"] == [[LATE, str(SESSIONS[1100].date())], [SILENT, str(SESSIONS[800].date())]]
    assert [x for x in found["first row"] if x[1] != str(SESSIONS[0].date())] == [[UNSEEN, str(SESSIONS[800].date())]] and YOUNG not in dict(found["first row"])


@pytest.mark.parametrize("program", [lambda world: pi.trading(**world), lambda world: Everyone(**world)])
def test_a_record_with_another_cash_than_the_panel_stops_both_programs(world, program):
    with pytest.raises(ValueError, match="does not say|does not know"):
        program({**world, "dividends": world["dividends"].replace({"cash_dividend_per_share": {0.4: 0.41}})})


def test_a_case_that_the_text_does_not_know_stops_the_run(files, monkeypatch):
    monkeypatch.setattr(table, "NO_MARK", {**table.NO_MARK, "record only": set()})
    with pytest.raises(SystemExit, match="stop and ask.*record only"):
        table.cmd_build(files)
    assert not files.out.exists()


@pytest.mark.parametrize("reason", ["moved", "record only"])
def test_a_registered_day_that_is_no_longer_found_stops_the_run(files, monkeypatch, reason):
    monkeypatch.setattr(table, "NO_MARK", {**table.NO_MARK, reason: table.NO_MARK[reason] | {(PLAIN, "2016-03-01")}})
    with pytest.raises(SystemExit, match=rf"stop and ask.*'{reason}'.*\[\('{PLAIN}', '2016-03-01'\)\]"):
        table.cmd_build(files)
    assert not files.out.exists()


def test_another_number_of_days_without_a_row_stops_the_run(files, monkeypatch):
    monkeypatch.setattr(table, "NO_ROWS", (table.NO_ROWS[0], 5))
    with pytest.raises(SystemExit, match="stop and ask.*2016: 7"):
        table.cmd_build(files)
    assert not files.out.exists()


@pytest.mark.usefixtures("torch_is_there")
def test_the_check_too_stops_at_another_number_of_days_without_a_row(files, monkeypatch):
    table.cmd_build(files)
    monkeypatch.setattr(table, "NO_ROWS", (table.NO_ROWS[0], 5))
    with pytest.raises(SystemExit, match="stop and ask.*2016: 7"):
        table.cmd_check(files)
    assert _nothing_is_left(files)


def test_the_plain_program_looks_at_young_stocks_and_at_halts_without_rows(built, world):
    p, everywhere = built[0], np.ones((len(NAMES), len(SESSIONS) - FIRST), bool)
    young, near, far = table.harder(p, FIRST, everywhere).values()
    of = {name: NAMES.index(name) for name in (YOUNG, RESTING, HOLES, STEPPED)}
    assert set(np.flatnonzero(young.any(axis=1))) == {of[YOUNG]} and young[of[YOUNG]].sum() == LISTED_LATE + 249 - FIRST                # the listing day is number 0
    for i, first, last in ((RESTING, 1088, 1157), (HOLES, 900, 904), (STEPPED, 1036, 1046)):
        here = [t for t in range(FIRST, len(SESSIONS)) if any(first <= d <= last for d in range(t - 249, t + 1))]
        assert (np.flatnonzero(near[of[i]]) + FIRST).tolist() == here
        here = [t for t in range(FIRST, len(SESSIONS)) if any(first <= d <= last for d in range(t - 749, t - 249))]
        assert (np.flatnonzero(far[of[i]]) + FIRST).tolist() == here
    assert not table.harder(p, FIRST, ~everywhere)["listed fewer than 250 sessions"].any()
    items = pi.Items(p.symbols, SESSIONS[FIRST:], built[1], {})
    few = {"one": young & (np.cumsum(young, axis=1) <= 3)}
    unknown = table.unknown_payments(p)
    assert table.against_the_plain_program(items, world, p.universe[:, FIRST:], unknown, 20, few, 3)["passed"] and not table.against_the_plain_program(items, world, p.universe[:, FIRST:], unknown, 20, few, 4)["passed"]


def test_the_cost_of_a_stock_that_hardly_trades_is_cut(built):
    market = pi.market(built[0], FIRST)
    assert 0 < market.capped.sum() < market.counted.sum() / 50


def test_the_prices_and_the_universe_are_those_of_the_fields(built, world):
    p, found = built[0], fields.build(**{name: x for name, x in world.items() if name != "dividends"}, flows=no_flows())
    np.testing.assert_array_equal(found.universe, p.universe)
    np.testing.assert_array_equal(found.industry, p.industry)
    for name in ("close", "high", "low", "ret1", "market_cap"):
        np.testing.assert_array_equal(found.values[name], getattr(p, name).astype(np.float32), err_msg=name)
    for name in ("turnover", "amount"):          # on a day without a trade they are not used
        np.testing.assert_array_equal(found.values[name][p.traded], getattr(p, name).astype(np.float32)[p.traded], err_msg=name)


def _changed_by_the_future(world, module, whole, cuts=("2016-08-31",)) -> set[str]:
    (p, out), found = whole, set()
    for day in map(pd.Timestamp, cuts):
        then, items = _built(until(world, day), module)
        rows, n = p.symbols.get_indexer(then.symbols), len(then.sessions) - FIRST
        found |= {name for name in out if not np.array_equal(out[name][rows, :n], items[name], equal_nan=True)}
    return found


def test_nothing_changes_when_the_later_days_are_not_on_file(world, built):
    assert _changed_by_the_future(world, pi, built, ("2016-01-29", IN_THE_HALT, "2016-08-31")) == set()
    assert not np.isfinite(built[0].close[NAMES.index(RESTING), SESSIONS.get_loc(IN_THE_HALT)])


def test_several_processes_give_the_same_arrays(built):
    again = pi.compute(built[0], FIRST, workers=3, at_once=4)
    assert all(np.array_equal(again[name], x, equal_nan=True) for name, x in built[1].items())


#: name -> (text of the module, what a careless hand writes instead, items that must come out wrong, whether later days change earlier values too, or the cut on which they do)
FAULTS = {
    "shares from the day they are there, not from the day they are known": (
        '    panel = panel[~panel["delisting_writeoff"]', '    shares = shares.assign(available_at=shares["effective_date"])\n    panel = panel[~panel["delisting_writeoff"]', {"size", "turn_60_now", "turn_20"}, True),
    "windows one session too long": ("return sliding_window_view(np.concatenate([before, x]), length)[first:]",
                                     "return sliding_window_view(np.concatenate([before, before[:1], x]), length + 1)[first:]", {"turn_20", "beta_250", "iv_20", "beta_fp", "high_250"}, False),
    "windows end one session later": ("length)[first:]\n\n\ndef _blocks", "length)[np.minimum(np.arange(first, len(x)) + 1, len(x) - 1)]\n\n\ndef _blocks",
                                      {"turn_20", "ami_250", "max5_20", "iv_w3", "beta_m36"}, True),
    "past returns end one session later": ("    known = _shift(days, b)", "    close = np.concatenate([close[..., 1:], close[..., -1:]], axis=-1)\n    known = _shift(days, b)",
                                           {"r_20_0", "r_750_250", "industry_120"}, True),
    "a halted day is a return of zero": ("known = traded & np.isfinite(ret)", "known = np.isfinite(ret)", {"iv_20", "tv_20", "beta_250", "ts_20", "beta_fp"}, False),
    "a halted day is a turnover of zero": ("usable, x = window(traded & np.isfinite(x), k), window(x, k)", "usable, x = window(np.isfinite(x), k), window(x, k)",
                                           {"turn_20", "vturn_120", "cvdtv_250", "dtv_20"}, False),
    "raw instead of adjusted prices": ("_carry(np.where(traded, raw * factor, np.nan))", "_carry(np.where(traded, raw, np.nan))", {"r_20_0", "r_250_20", "high_250", "iv_250"}, False),
    "the adjusted price for the raw one": ('out["price"] = p.raw_close[i, first:]', 'out["price"] = p.close[i, first:]', {"price"}, False),
    "the market weighted by the value of the same day": ("w = p.market_cap[:, j - 1]", "w = p.market_cap[:, j]", {"beta_250", "iv_20", "cs_20", "price_delay", "beta_m36"}, False),
    "the market weighted equally": ("w = p.market_cap[:, j - 1]", "w = np.ones(len(r))", {"beta_250", "iv_20", "beta_w3", "beta_ret"}, False),
    "the market of all stocks": ("w = p.market_cap[:, j - 1]\n                inside = p.universe[:, j] & ", "w = p.market_cap[:, j - 1]\n                inside = ", {"beta_250", "iv_20"}, False),
    "deviations divide by n": ("return np.sqrt(_sum(d * d) / (n - 1))", "return np.sqrt(_sum(d * d) / n)", {"vturn_20", "tv_20", "iv_250", "cvdtv_120"}, False),
    "no least number of days": ("return np.where(n >= USABLE * length, n, np.nan)", "return np.where(n >= 8, n, np.nan)", {"turn_250", "iv_20", "beta_250", "max5_20", "lm_120", "beta_m36"}, False),
    "no least number of days in past returns": ("return np.where(known, _shift(close, b)", "return np.where(days >= 0, _shift(close, b)", {"r_20_0", "r_80_20", "industry_leaders_20"}, False),
    "no least number of weeks": ("LEAST_BLOCKS, LAGS = 5, 150, 52, 4", "LEAST_BLOCKS, LAGS = 5, 150, 8, 4", {"beta_w3", "iv_w3", "price_delay"}, False),
    "a week of one trading day counts": (">= USABLE * BLOCK)", ">= 1)", {"beta_w3", "price_delay"}, False),
    "industry means over all stocks": ("np.isfinite(value) & p.universe[:, j] & (p.industry[:, j] >= 0)", "np.isfinite(value) & (p.industry[:, j] >= 0)", {"size_ia", "industry_120"}, False),
    "industries of a few stocks": ("PEERS, LEADERS = 5,", "PEERS, LEADERS = 1,", {"size_ia", "industry_120", "industry_leaders_20"}, False),
    "industries weighted by the value of today": ("then = p.kept_cap[:, j - k] if j >= k", "then = p.market_cap[:, j] if j >= k", {"industry_120", "industry_leaders_20"}, False),
    "the smallest stocks lead": ("np.lexsort((-weight, of))", "np.lexsort((weight, of))", {"industry_leaders_20"}, False),
    "the lead of Dimson's beta reaches past the signal day": (
        "inner = usable[:, :-1] &", "before, after = window(_shift(m, 1), MONTH)[:, 1:], window(np.r_[m[1:], np.nan], MONTH)[:, 1:]\n"
        "    x, y, usable = (np.c_[z[:, 1:], z[:, -1:]] for z in (x, y, usable))\n    inner = usable[:, :-1] &", {"beta_dm_20"}, True),
    "Dimson's beta without its lead": ("for z in (before, x[:, :-1], after)))[0])", "for z in (before, x[:, :-1])))[0])", {"beta_dm_20"}, False),
    "running sums in float32": ("def _sum(x: np.ndarray) -> np.ndarray:\n    return x.sum(axis=1)",
                                "def _sum(x: np.ndarray) -> np.ndarray:\n    whole = np.cumsum(x.ravel(), dtype=np.float32).reshape(x.shape)[:, -1].astype(float)\n    return np.diff(whole, prepend=0.0)",
                                {"dtv_250", "vturn_120", "beta_250", "ts_20"}, False),
    "adjusted shares are counted as few": ("volume=volume, tradable", "volume=volume / factor, tradable", {"lm_20"}, False),
    "a halted day counts as one with few shares": ("_sum(usable & (window(p.volume[i], k) < FEW_SHARES))", "_sum(window(p.volume[i], k) < FEW_SHARES)", {"lm_20", "lm_250"}, False),
    "the deflator is that of the stock itself": ('parts[f"_rest_{k}"] / (most + 1)', 'parts[f"_rest_{k}"] / (parts[f"_rest_{k}"] + 1)', {"lm_20", "lm_120"}, False),
    "the lower half of all days": ("low = usable & (x < market.mean[first:, None])", "low = usable & (x < 0)", {"beta_down_250"}, False),
    "skewness of the return for that of the residual": ("_skewness(e, n), _skewness(dy, n)", "_skewness(dy, n), _skewness(dy, n)", {"isc_20"}, False),
    "the tail risk of the same block": ("_shift(market.tail, MONTH)", "market.tail", {"beta_tail"}, False),
    "the tail of all stocks": ("returns.append(r[p.universe[:, j] & ", "returns.append(r[", {"beta_tail"}, False),
    "innovations of the first order": ("- b[:, :1] * dx[0] - b[:, 1:] * dx[1], np.nan)", "- b[:, :1] * dx[0], np.nan)", {"beta_ret", "beta_lcc", "beta_lrc", "beta_lcr", "beta_net"}, False),
    "innovations fitted to the whole sample": ("    b = _slopes(dy, *dx)[0]\n    return", "    b = _slopes(dy, *dx)[0][-1:]\n    return", {"beta_ret", "beta_lcc", "beta_net"}, True),
    "costs without the size of the market": ("return out / _total(p, min(MONTH, count) - 1, first)", "return out * 0 + 1", {"beta_lcc", "beta_lrc", "beta_net"}, False),
    "no cap on the cost": ("MOST_COST, MILLION = 0.25, 0.30, 30.0,", "MOST_COST, MILLION = 0.25, 0.30, 3e9,", {"beta_lcc", "beta_lcr", "beta_net"}, False),
    "the market's illiquidity over the stocks of another day": ("inside = p.universe[:, j] & np.isfinite(w) & np.isfinite(x)", "inside = p.universe[:, j - MONTH] & np.isfinite(w) & np.isfinite(x)",
                                                               {"beta_lcc", "beta_lrc", "beta_net"}, False),
    "a step that nobody explains is no dividend": ("return ~window(p.not_known[i] > 0, k).any(axis=1)", "return np.ones(len(on_list), bool)", {"dividend_yield", "dividend_start", "dividend_stop"}, False),
    "a factor that moved without a mark": ("(paid > 0) & ~entered], [NOT_SEEN, MARKED, MOVED, NOT_ENTERED]", "(paid > 0) & ~entered], [NOT_SEEN, MARKED, 0, NOT_ENTERED]", {"dividend_yield"}, False),
    "a dividend on record that the panel does not enter": ("[NOT_SEEN, MARKED, MOVED, NOT_ENTERED]", "[NOT_SEEN, MARKED, MOVED, 0]", {"dividend_yield", "dividend_start"}, False),
    "a record of an ex-day without a row is lost": ("days[place[place < len(days)]], records", "days[place[place < len(days)]] * there[i][sessions.get_indexer(records['ex_date'])[place < len(days)]], records",
                                                   {"dividend_yield"}, False),
    "the window begins with the first row": ("np.arange(len(sessions)) <= np.where", "np.arange(len(sessions)) < np.where", {"dividend_yield", "dividend_start"}, False),
    "a new listing was not seen before": ("np.where(since < sessions.to_numpy()[first], first, -1)", "np.where(since <= sessions.to_numpy()[first], first, -1)", {"dividend_yield"}, False),
    "an unexplained step spoils the yield for two years": ("(on_list >= 0) & every_day_known(YEAR)", "(on_list >= 0) & every_day_known(2 * YEAR)", {"dividend_yield"}, False),
    "an unexplained step spoils start and stop for one year": ("(on_list >= 2 * YEAR - 1) & every_day_known(2 * YEAR)", "(on_list >= 2 * YEAR - 1) & every_day_known(YEAR)",
                                                               {"dividend_start", "dividend_stop"}, False),
    "dividends on the shares after the ex-day": ("cash * _before(total)", "cash * total", {"dividend_yield"}, False),
    "the size of the universe for that of the market": ("return now[np.isfinite(now) & (", "return now[np.isfinite(now) & p.universe[:, j] & (", {"beta_lcc", "beta_lrc", "beta_net"}, False),
    "the median of the industry": (
        "= _of_industry(p, j, months[:, j])", "= [np.median(v) if c >= 0 and len(v := months[(p.industry[:, j] == c) & p.universe[:, j] & np.isfinite(months[:, j]), j]) >= 5 else np.nan "
        "for c in p.industry[:, j]]", {"industry_250_20"}, False),
    "the year of an industry weighted by value": ("_of_industry(p, j, months[:, j])", "_of_industry(p, j, months[:, j], p.market_cap[:, j - 250])", {"industry_250_20"}, False),
    "the year of an industry with the newest month": ('_past(p.kept_close, p.traded, *PAST["r_250_20"])', "_past(p.kept_close, p.traded, 250, 0)", {"industry_250_20"}, False),
    "twelve months of 240 sessions": ('"r_250_20": (250, 20)', '"r_250_20": (240, 20)', {"r_250_20", "industry_250_20"}, False),
    "three years of 720 sessions": ('"r_750_250": (750, 250)', '"r_750_250": (720, 240)', {"r_750_250"}, False),
    "the share of an industry that leads is rounded down": ("lead = place < -(-LEADERS[0] * count[of] // LEADERS[1])", "lead = place < LEADERS[0] * count[of] // LEADERS[1]", {"industry_leaders_20"}, False),
    "the leaders are a share of the stocks without a value too": ("lead = place < -(-LEADERS[0] * count[of]", "lead = place < -(-LEADERS[0] * np.bincount(code[p.universe[:, j] & (code >= 0)], minlength=size)[of]",
                                                                  {"industry_leaders_20"}, False),
    "a three-day return with a day that is not usable": (" & (_shift(known.astype(float), 1) == 1) & (_shift(known.astype(float), 2) == 1)", "", {"beta_fp"}, False),
    "Dimson's beta on fourteen days": ("    n = _enough(inner, MONTH)\n", "    n = np.where(_sum(inner) >= 14, _sum(inner), np.nan)\n", {"beta_dm_20"}, False),
    "the delay by adjusted R2": ("1 - _slopes(dy, dx[0])[1] / _slopes(dy, *dx)[1]", "1 - ((1 - (1 - _slopes(dy, dx[0])[1] / _sum(dy * dy)) * (n - 1) / (n - 2)) / "
                                 "(1 - (1 - _slopes(dy, *dx)[1] / _sum(dy * dy)) * (n - 1) / (n - 6)))", {"price_delay"}, False),
    "skewness with the variance of n - 1": ("(_sum(d * d) / n) ** 1.5", "(_sum(d * d) / (n - 1)) ** 1.5", {"ts_20", "isc_20"}, False),
    "the shares of the start of the window": ("/ p.tradable[i, first:]", "/ _shift(p.tradable[i], QUARTER - 1)[first:]", {"turn_60_now"}, False),
    "mean turnover for volume over the shares of today": ("window(p.volume[i], QUARTER), 0.0)) / _enough(usable, QUARTER) / p.tradable[i, first:]",
                                                          "window(turnover, QUARTER), 0.0)) / _enough(usable, QUARTER)", {"turn_60_now"}, False),
    "the return of the other months together over their number": ("np.sum(spans, axis=0)[first:]", "past(ends[-1], b)", {"season_other_1", "season_other_23"}, False),
    "the short month is the newest": ("*(b + OTHER_MONTH * n for n in range(OTHER_MONTHS)), b + YEAR - MONTH]", "b, *(b + MONTH + OTHER_MONTH * n for n in range(OTHER_MONTHS))]",
                                      {"season_other_1", "season_other_23"}, False),
    "a young stock has no yield": ("np.where((on_list >= 0) &", "np.where((on_list >= YEAR - 1) &", {"dividend_yield"}, False),
    "a halt without rows has no close": ("kept_close=np.where(next_row < count, kept, np.nan)", "kept_close=close", {"r_20_0", "r_80_20"}, False),
    "past returns without the close of a halt": ("return _past(kept, traded, a, b)[first:]", "return _past(close, traded, a, b)[first:]", {"r_80_20", "season_1", "momentum_change"}, False),
    "the other months without the close of a halt": ("_shift(kept, late) / _shift(kept, early) - 1", "_shift(close, late) / _shift(close, early) - 1", {"season_other_1"}, False),
    "the highest close without that of a halt": ("window(kept, YEAR)", "window(close, YEAR)", set(), False),
    "a halt without rows has no value": ("kept_cap=np.where(next_row < count, kept_cap, np.nan)", "kept_cap=np.where(there, kept_cap, np.nan)", {"beta_lcc", "beta_lrc", "beta_lcr", "beta_net", "industry_leaders_20"}, False),
    "a halt is seen before its end is known": ("(p.next_row[:, j] <= known)", "(p.next_row[:, j] < len(p.sessions))", {"beta_lcc", "beta_lrc", "beta_net"}, IN_THE_HALT),
    "the return after a halt without rows": ("ret1=close / _before(close) - 1", "ret1=close / _before(kept) - 1", {"iv_20", "max5_20"}, False),
    "a stock that is gone keeps its value": ("(p.next_row[:, j] <= known)", "(p.next_row[:, j] <= len(p.sessions))", {"beta_lcc"}, IN_THE_HALT),
    "beta_fp looks two days further back": ("inside = THREE_YEARS - THREE_DAYS + 1", "inside = THREE_YEARS", {"beta_fp"}, False),
}


def _module(old: str, new: str) -> types.ModuleType:
    text = Path(pi.__file__).read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{text.count(old)} times in the module: {old}"
    module = types.ModuleType("published_items_with_a_fault")
    module.__file__ = pi.__file__
    sys.modules[module.__name__] = module        # dataclasses look their module up
    exec(compile(text.replace(old, new), "published_items_with_a_fault", "exec"), module.__dict__)
    return module


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_planted_fault_is_seen(fault, world, truth):
    old, new, items, ahead = FAULTS[fault]
    module = _module(old, new)
    found = _built(world, module)
    assert items <= _wrong(found[1], truth)
    assert bool(_changed_by_the_future(world, module, found, (ahead if isinstance(ahead, str) else "2016-08-31",))) == bool(ahead)


# -- the program that writes and checks the table --------------------------------------------------------

@pytest.fixture
def files(tmp_path, world, monkeypatch):
    """The made-up market as the files that the program reads."""
    data, panel = tmp_path / "data", world["panel"]
    early = panel["trade_date"] < "2016-01-01"
    master = world["listed"].rename_axis("symbol").rename("listing_date").reset_index()
    for name, frame in {fields.PANELS["2012-01-04"]: panel[early].drop(columns="buy_excluded"), fields.PANELS["2016-01-04"]: panel[~early], table.SHARES: world["shares"],
                        table.INDUSTRIES: world["membership"], table.CALENDAR: pd.DataFrame({"trade_date": CALENDAR, "is_open": True}), table.MASTER: master,
                        table.DIVIDENDS: world["dividends"].assign(rights_ratio=0.0)}.items():
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(data / name, index=False)
    monkeypatch.setattr(table, "INPUTS", {name: table.hash_file(data / name) for name in table.INPUTS})
    monkeypatch.setattr(table, "LAST_DAY", str(SESSIONS[-1].date()))
    monkeypatch.setattr(table.read, "__defaults__", (table.LAST_DAY, pi.COLUMNS))
    monkeypatch.setattr(table.cut_days, "CUTS", ("2016-08-31",))
    monkeypatch.setattr(table, "NO_MARK", {"moved": {(STEPPED, str(SESSIONS[1047].date()))}, "record only": {(LONG, str(SESSIONS[1130].date())), (QUIET, str(SESSIONS[806].date()))}})
    monkeypatch.setattr(table, "NO_ROWS", ({2015: 5 + 6 + FIRST - 1036, 2016: 1047 - FIRST + 70}, 4))                       # HOLES, QUIET, STEPPED and RESTING
    monkeypatch.setattr(table, "code_state", lambda: {"commit": "none"})
    return types.SimpleNamespace(data=data, out=data / pi.FOLDER, workers=1, cuts=("2016-08-31",), pairs=25, more=5, catalogue=_catalogue(tmp_path / "table.csv", pi.ITEMS))


def _catalogue(path: Path, names) -> Path:
    path.write_text("\n".join(["verdict,group,columns,formula,changed", f"in,乙,{' '.join(names)},f,c", "out,乙,no_item,,", "in,甲,another_group,,"]), encoding="utf-8")
    return path


@pytest.mark.usefixtures("torch_is_there")
def test_the_table_is_written_checked_and_loaded(files, world, built, monkeypatch):
    from quantagent.research.alpha_books import eligible

    table.cmd_build(files)
    with pytest.raises(ValueError, match="manifest.json"):                             # not checked, so there is nothing to load
        pi.load(files.out)
    table.cmd_check(files)
    items = pi.load(files.out, table.hash_file(files.out / "manifest.json"))
    assert items.sessions.equals(SESSIONS[FIRST:]) and items.symbols.tolist() == NAMES and dict(items.inputs) == table.INPUTS
    assert all(np.array_equal(items.values[name], x, equal_nan=True) for name, x in built[1].items())
    checks = table.json.loads((files.out / "checks.json").read_text())
    kept, last = pd.read_parquet(files.out / table.REBUILT), SESSIONS[FIRST:].get_loc("2016-08-31")
    assert checks["P2"]["rebuilt_values"] == {"file": table.REBUILT, "sha256": table.hash_file(files.out / table.REBUILT), "rows": 17} and kept.columns.tolist() == ["symbol", "trade_date", *pi.ITEMS]
    assert (kept["trade_date"] == "2016-08-31").all() and all(np.array_equal(kept[name], x[:, last], equal_nan=True) for name, x in built[1].items())
    proof = table.json.loads((files.out / table.PROOF).read_text())
    assert list(proof) == ["passed", "days", "columns", "inputs", "outputs", "code", "values"] and proof["passed"] is True and proof["days"] == ["2016-08-31"]
    assert proof["columns"] == {name: {"cells": 17 * (last + 1)} for name in pi.ITEMS} and proof["inputs"] == table.INPUTS and proof["code"] == checks["code_sha256"]
    assert list(proof["outputs"]) == [f"{pi.FOLDER}/manifest.json"] and all(table.hash_file(files.data / path) == sha for path, sha in proof["outputs"].items())
    assert proof["values"] == {"file": table.REBUILT, "sha256": table.hash_file(files.out / table.REBUILT)}
    assert list(checks)[-1] == "limit" and {"scripts/u0_published_items.py", "src/quantagent/factors/published_items.py"} <= set(checks["code_sha256"])
    assert checks["P0"]["different_cells"]["close"] == 0 and checks["P1"]["pairs"] == 25 and list(checks["P1"]["beside"].values()) == [5, 5, 5] and checks["P2"]["cuts"]["2016-08-31"]["sessions"] > 100
    assert "scripts/u0_published_items_plain.py" in checks["code_sha256"] and 0 < checks["cells"]["scored"] < checks["cells"]["study_universe"]
    small = table.scored(built[0], world["panel"], FIRST, eligible)
    assert checks["P3"]["dtv_20"]["by_year"]["2016"] == round(float(np.isfinite(built[1]["dtv_20"])[small].mean()), 4)           # not that of the study's universe
    assert checks["P3"]["turn_20"]["by_year"]["2016"] > 0.9 and len(checks["P4"]["price"]["extremes"]) == 17 and checks["cost_cap"]["cut"] > 0
    for again in (table.cmd_build, table.cmd_check):
        with pytest.raises(SystemExit, match="refusing"):
            again(files)
    with (files.out / "turn_20.npy").open("r+b") as f:
        f.seek(-4, 2)
        f.write(b"\x00\x00\x80\x3f")
    with pytest.raises(ValueError, match="turn_20"):
        pi.load(files.out, table.hash_file(files.out / "manifest.json"))
    (files.data / table.SHARES).write_bytes(b"another")
    with pytest.raises(SystemExit, match="share_capital"):
        table.pinned(files.data)


def test_a_program_with_other_items_than_the_table_builds_nothing(files, tmp_path):
    files.catalogue = _catalogue(tmp_path / "other.csv", [*list(pi.ITEMS)[1:], "industry_240_20"])
    with pytest.raises(SystemExit, match="industry_240_20"):
        table.cmd_build(files)
    assert not files.out.parent.exists() or not files.out.exists()


def test_what_was_not_known_at_22_o_clock_of_the_day_is_cut_off(world):
    day, hours = pd.Timestamp("2016-08-31"), pd.to_timedelta([15, 22, 23], unit="h")
    some = world["panel"][world["panel"]["trade_date"] == day].iloc[:3]
    late = {**world, "panel": some.assign(available_at=day + hours), "shares": world["shares"].iloc[:3].assign(available_at=day + hours),
            "membership": world["membership"].iloc[:3].assign(available_at=day + hours)}
    assert [len(until(late, day)[name]) for name in ("panel", "shares", "membership")] == [2, 2, 2]


def test_nothing_later_than_the_day_is_in_the_world_of_the_day(world):
    day = pd.Timestamp("2015-09-30")             # YOUNG is listed twelve days later
    known = until(world, day)
    assert pd.isna(known["listed"][YOUNG]) and known["listed"].drop(YOUNG).notna().all() and known["calendar"].max() == day == known["panel"]["trade_date"].max()
    assert max(known[name]["available_at"].max() for name in ("shares", "membership")) <= day
    ends = known["membership"].set_index(["symbol", "industry"])["end_date"]
    assert pd.isna(ends[MOVED, "SW:B"]) and ends[OFTEN, "SW:A"] == SESSIONS[1239]       # the next one is known already, though it begins in 2016


def test_the_industries_of_the_past_do_not_change():
    """Made-up memberships with and without gaps, over weekends, known early, late and in another order than they begin: at every cut the codes are those
    that all rows together give, and a rule that takes the end from a row nobody knew yet would give others."""
    g, days = np.random.default_rng(11), pd.bdate_range("2020-01-01", periods=60)
    rows = []
    for n in range(300):
        start = days[int(g.integers(0, 10))]
        while start < days[-1]:
            end = start + pd.Timedelta(days=int(g.integers(3, 25)))
            rows.append((f"{n:06d}.SZ", f"SW:{g.integers(4)}", start, end if end < days[-1] else pd.NaT, start + pd.Timedelta(days=int(g.choice([-400, -9, 0, 6, 20])), hours=int(g.choice([0, 21, 23])))))
            start = end + pd.Timedelta(days=int(g.choice([1, 1, 1, 3, 9])))
    rows = pd.DataFrame(rows, columns=["symbol", "industry", "start_date", "end_date", "available_at"]).sample(frac=1, random_state=1)
    names, moved, third = pd.Index(sorted(rows["symbol"].unique())), 0, 0
    whole, industries = industry_codes(rows, days, names)
    whole = np.array([*industries, None], dtype=object)[whole]
    for cut in days[:-1]:
        known = table.known_memberships(rows, days, cut)
        assert known["available_at"].max() <= cut + fields.DECISION
        codes, industries = industry_codes(known, days[days <= cut], names)
        np.testing.assert_array_equal(np.array([*industries, None], dtype=object)[codes], whole[:len(codes)])
        moved += int((known["end_date"] > cut).sum())
        third += int((known.merge(rows, on=["symbol", "start_date"])["end_date_x"] != known.merge(rows, on=["symbol", "start_date"])["end_date_y"]).sum())
    assert moved > 100 and third > 100


@pytest.mark.usefixtures("torch_is_there")
def test_a_table_that_fails_a_check_gets_no_manifest(files, monkeypatch):
    table.cmd_build(files)
    path = files.out / "beta_250.npy"
    x = np.load(path)
    x[0, 3] = np.nextafter(x[0, 3], np.float32(9))                                      # the last bit
    np.save(path, x)
    unchecked = files.out / table.UNCHECKED
    about = table.json.loads(unchecked.read_text())
    about["extra"]["file_sha256"]["beta_250.npy"] = table.hash_file(path)
    unchecked.write_text(table.json.dumps(about))
    with pytest.raises(SystemExit) as stopped:
        table.cmd_check(files)
    assert table.json.loads((files.out / table.PROOF).read_text())["passed"] is False
    assert stopped.value.code == 3 and not (files.out / "manifest.json").exists()
    assert table.json.loads((files.out / "checks.json").read_text())["P2"]["cuts"]["2016-08-31"]["different_cells"] == {"beta_250": 1}


def test_every_cell_that_is_not_the_same_bit_for_bit_is_counted():
    whole = np.array([[1, 2, np.nan], [np.nan, np.nan, np.nan], [3, 0, 4]], np.float32)
    again, rows = whole[[0, 2]].copy(), np.array([0, 2])
    assert table.differing(whole, again, rows) == (9, 0)
    again[1] = [np.nextafter(np.float32(3), np.float32(4)), -0.0, np.nan]
    assert table.differing(whole, again, rows) == (9, 3)
    whole[1, 1] = 5                              # a stock that had no row by the cut has a value all the same
    assert table.differing(whole, whole[[0, 2]], rows) == (9, 1)


@pytest.fixture
def cut(world, built, tmp_path, monkeypatch):
    """P2 on one cut, with the arrays that are there instead of computing them again; ``change`` spoils those of the cut, ``both`` those of the table too."""
    def run(change=lambda out: None, both=lambda values: None, sessions=SESSIONS[FIRST:]):
        values = {name: x.copy() for name, x in built[1].items()}
        both(values)

        def compute(p, first, make, workers):
            out = {name: make(name, (len(p.symbols), len(p.sessions) - first)) for name in values}
            for name, x in out.items():
                x[:] = values[name][:, :x.shape[1]]
            change(out)
            return out
        monkeypatch.setattr(pi, "compute", compute)
        folder = tmp_path / "p2"
        folder.mkdir()
        return table.from_truncated_files(pi.Items(built[0].symbols, sessions, values, {}), lambda day: until(world, pd.Timestamp(day)), ("2016-08-31",), 1, folder)
    return run


def test_the_check_on_truncated_files_sees_a_hole_on_the_day_and_other_sessions(cut):
    last = SESSIONS[FIRST:].get_loc("2016-08-31")

    def empty(values):
        values["turn_20"][:, last] = np.nan      # in the table and in what is made again: they agree, and still nothing was shown for the day
    found = cut(both=empty)
    assert not found["passed"] and found["cuts"]["2016-08-31"]["different_cells"] == {} and found["cuts"]["2016-08-31"]["filled_on_the_day"]["turn_20"] == 0


def test_the_check_on_truncated_files_passes_as_it_is(cut):
    assert cut()["passed"]


def test_the_check_on_truncated_files_compares_the_same_days(cut):
    with pytest.raises(SystemExit, match="other sessions"):
        cut(sessions=SESSIONS[FIRST:].delete(5).insert(len(SESSIONS) - FIRST - 1, pd.Timestamp("2016-12-31")))   # as many, but not the same


def _nothing_is_left(files) -> bool:
    return not any((files.out / name).exists() for name in (table.REBUILT, "checks.json", "manifest.json", table.PROOF)) and not [x for x in files.out.iterdir() if x.name.startswith(".")]


@pytest.mark.usefixtures("torch_is_there")
def test_a_check_that_was_stopped_can_be_done_again(files, monkeypatch):
    table.cmd_build(files)
    honest = table.from_truncated_files

    def stopped(*words):
        honest(*words)
        raise KeyboardInterrupt
    monkeypatch.setattr(table, "from_truncated_files", stopped)
    with pytest.raises(KeyboardInterrupt):
        table.cmd_check(files)
    assert _nothing_is_left(files)
    monkeypatch.setattr(table, "from_truncated_files", honest)
    (files.out / ".checks.unfinished" / "arrays").mkdir(parents=True)                 # as after a kill, and between the last renames
    (files.out / "checks.json").write_text("{}")
    table.cmd_check(files)
    assert table.json.loads((files.out / table.PROOF).read_text())["passed"] is True and not (files.out / ".checks.unfinished").exists()


@pytest.mark.usefixtures("torch_is_there")
@pytest.mark.parametrize("command", ["cmd_build", "cmd_check"])
@pytest.mark.parametrize("what", ["an input", "the code"])
def test_what_changes_during_a_run_leaves_nothing(files, monkeypatch, command, what):
    if command == "cmd_check":
        table.cmd_build(files)
    code, late = table.code_files, []

    def and_then_it_changes(honest):
        def run(*words):
            found = honest(*words)
            late.append(True)
            if what == "an input":
                with (files.data / table.MASTER).open("ab") as f:
                    f.write(b" ")
            return found
        return run
    where, step = (pi, "compute") if command == "cmd_build" else (table, "from_truncated_files")
    monkeypatch.setattr(where, step, and_then_it_changes(getattr(where, step)))
    if what == "the code":
        monkeypatch.setattr(table.cut_days, "code_files", lambda: code() | ({"scripts/u0_published_items.py": "another"} if late else {}))
    with pytest.raises(SystemExit, match="the code changed during the run" if what == "the code" else "not the pinned inputs.*security_master"):
        getattr(table, command)(files)
    assert late and (_nothing_is_left(files) if command == "cmd_check" else not files.out.exists() and list(files.out.parent.glob(".*")) == [])


@pytest.mark.usefixtures("torch_is_there")
@pytest.mark.parametrize("gate", ["same_inputs", "against_the_plain_program"])
def test_the_proof_does_not_pass_when_another_gate_fails(files, monkeypatch, gate):
    table.cmd_build(files)
    honest = getattr(table, gate)
    monkeypatch.setattr(table, gate, lambda *words: {**honest(*words), "passed": False})
    with pytest.raises(SystemExit):
        table.cmd_check(files)
    assert table.json.loads((files.out / table.PROOF).read_text())["passed"] is False and not (files.out / "manifest.json").exists()


@pytest.mark.usefixtures("torch_is_there")
@pytest.mark.parametrize("reason", ["marked", "moved", "record only", "first row"])
def test_the_two_programs_must_find_the_same_unknown_days(files, monkeypatch, reason):
    """P1 fails on one day that only the plain program finds, although no value differs."""
    table.cmd_build(files)
    honest = table.against_the_plain_program
    monkeypatch.setattr(table, "against_the_plain_program", lambda items, world, universe, unknown, *more: honest(items, world, universe, {**unknown, reason: unknown[reason][1:]}, *more))
    with pytest.raises(SystemExit):
        table.cmd_check(files)
    found = table.json.loads((files.out / "checks.json").read_text())["P1"]
    assert found["passed"] is False and found["unknown_payments"]["both_programs_agree"] is False and found["disagreements"] == []
    assert not (files.out / "manifest.json").exists()


@pytest.mark.usefixtures("torch_is_there")
@pytest.mark.parametrize("skip", ["an item", "a stock"])
def test_what_was_not_compared_makes_the_proof_fail(files, monkeypatch, skip):
    """The number of cells to compare is counted on the inputs beforehand, not taken from the comparison."""
    table.cmd_build(files)
    if skip == "a stock":
        honest = table.differing
        monkeypatch.setattr(table, "differing", lambda whole, again, rows: honest(whole[:-1], again[:-1], rows[:-1]))
    else:
        honest = table.from_truncated_files

        def careless(*words):
            found = honest(*words)
            for day in found["cuts"].values():
                del day["cells_compared"]["price"]
            return {**found, "columns": [name for name in found["columns"] if name != "price"]}
        monkeypatch.setattr(table, "from_truncated_files", careless)
    with pytest.raises(SystemExit):
        table.cmd_check(files)
    checks, proof = (table.json.loads((files.out / name).read_text()) for name in ("checks.json", table.PROOF))
    assert checks["P2"]["passed"] is True and proof["passed"] is False


@pytest.mark.usefixtures("torch_is_there")
def test_the_coverage_is_that_of_the_stocks_that_are_scored(world, built):
    from quantagent.research.alpha_books import eligible

    p, rows = built[0], {(s, d): (up, amount) for s, d, up, amount in world["panel"][["symbol", "trade_date", "is_limit_up", "amount"]].itertuples(index=False)}
    found = table.scored(p, world["panel"], FIRST, eligible)
    for i, j in ((i, j) for i in range(len(NAMES)) for j in range(FIRST, len(SESSIONS))):
        up = rows.get((NAMES[i], SESSIONS[j]), (False, 0))[0]
        measured = any(rows.get((NAMES[i], SESSIONS[d]), (False, 0))[1] > 0 for d in range(j - 19, j + 1))
        assert found[i, j - FIRST] == (p.universe[i, j] and not up and measured), (NAMES[i], SESSIONS[j])
    lost = p.universe[:, FIRST:] & ~found
    assert lost[NAMES.index(SMALL)].sum() == 5 and lost[NAMES.index(SILENT)].sum() == 11
    items = pi.Items(p.symbols, SESSIONS[FIRST:], built[1], {})
    coverage, _ = table.described(items, p, FIRST, found)
    assert coverage["dtv_20"]["by_year"][2016] == round(float(np.isfinite(built[1]["dtv_20"])[found].mean()), 4) != round(float(np.isfinite(built[1]["dtv_20"])[p.universe[:, FIRST:]].mean()), 4)


@pytest.mark.usefixtures("torch_is_there")
def test_the_result_of_the_gates(files, built, monkeypatch):
    table.cmd_build(files)
    table.cmd_check(files)
    day, i, j = "2016-08-31", NAMES.index(PLAIN), SESSIONS[FIRST:].get_loc("2016-08-31")
    forms = {"P1": {"both_programs_agree": True, "marked": 2, "moved": [[STEPPED, str(SESSIONS[1047].date())]], "stocks_first_seen_after_their_listing": 1}}
    right = {(PLAIN, day): {"price": float(built[1]["price"][i, j]), "turn_20": float(built[1]["turn_20"][i, j])}}
    monkeypatch.setattr(table, "BY_HAND", right)
    files.causes = None
    with pytest.raises(SystemExit):              # nobody has read the extremes yet
        table.cmd_gates(files)
    waits = table.json.loads((files.out / table.GATES).read_text())
    assert waits["passed"] is False and {name for name, x in waits["gates"].items() if x["passed"] is not True} == {"P4"} and waits["gates"]["P4"]["passed"] is None
    files.causes, path = files.out.parent / "causes.json", files.out / table.GATES
    causes = {"checks_sha256": table.hash_file(files.out / "checks.json"), "items": {name: {"cause": "made up", "fault": False} for name in pi.ITEMS}}

    right_comparison = {"passed": True, "old": table.OLD_SHA256, "new": table.hash_file(files.out / "manifest.json")}
    files.causes.write_text(table.json.dumps(causes))
    path.unlink()
    for wrong in (None, {**right_comparison, "passed": False}, {**right_comparison, "old": "0"}, {**right_comparison, "new": "0"}, {}):
        if wrong is not None:
            (files.out / table.COMPARED).write_text(table.json.dumps(wrong))
        with pytest.raises(SystemExit, match="compared with the first one and passed"):
            table.cmd_gates(files)
        assert not path.exists()
    (files.out / table.COMPARED).write_text(table.json.dumps(right_comparison))

    def run(causes=causes, by_hand=right) -> dict:
        path.unlink(missing_ok=True)
        files.causes.write_text(table.json.dumps(causes))
        monkeypatch.setattr(table, "BY_HAND", by_hand)
        try:
            table.cmd_gates(files)
        except SystemExit as stopped:
            assert stopped.code == 3, stopped.code
        return table.json.loads(path.read_text())
    found = run()
    assert found["compared"] == {"file": "compared.json", "sha256": table.hash_file(files.out / "compared.json")} and waits["compared"] is None
    assert list(found) == ["passed", "table", "compared", "gates", "checked_at_commit", "commit"] and found["passed"] is True and list(found["gates"]) == [f"P{n}" for n in range(7)] and all(x["passed"] is True for x in found["gates"].values())
    assert found["table"] == {"file": "manifest.json", "sha256": table.hash_file(files.out / "manifest.json")}
    assert forms["P1"].items() <= found["gates"]["P1"]["unknown_payments"].items() and len(found["gates"]["P1"]["unknown_payments"]["record_only"]) == 2
    assert found["gates"]["P1"]["stock_days"] == 25 and list(found["gates"]["P1"]["beside"].values()) == [5, 5, 5] and found["gates"]["P1"]["disagree"] == 0 and found["gates"]["P5"]["figures"] == 2
    assert found["gates"]["P2"]["days"][day]["different_cells"] == 0 and found["gates"]["P2"]["days"][day]["cells_compared"] == 71 * 17 * (j + 1)
    assert found["gates"]["P3"]["drop_out"] == table.json.loads((files.out / "checks.json").read_text())["below_least_coverage"] and set(found["gates"]["P3"]["by_year"]) == set(pi.ITEMS)
    with pytest.raises(SystemExit, match="refusing"):
        table.cmd_gates(files)
    wrong = run(by_hand={(PLAIN, day): {"price": 1.0}})
    assert (wrong["passed"], wrong["gates"]["P5"]["passed"], wrong["gates"]["P0"]["passed"]) == (False, False, True)
    fault = run({**causes, "items": {**causes["items"], "size": {"cause": "shares a hundredfold", "fault": True}}})
    assert (fault["passed"], fault["gates"]["P4"]["passed"], fault["gates"]["P4"]["faults"]) == (False, False, ["size"])
    for bad in ({**causes, "checks_sha256": "0"}, {**causes, "items": {"size": causes["items"]["size"]}}, {**causes, "items": {**causes["items"], "size": {"cause": " ", "fault": False}}}):
        with pytest.raises(AssertionError, match="other extremes|no cause"):
            run(bad)
        assert not path.exists()
    files.causes.write_text(table.json.dumps(causes))
    _the_study_takes_them(files, monkeypatch, right)
    _only_files_of_one_run(files, path)


def _the_study_takes_them(files, monkeypatch, right) -> None:
    """The proof and the gates, by the reader of ALPHA_C37 itself where the repository has it."""
    try:
        from quantagent.research import hybrid_sources as sources
    except ImportError:
        return
    monkeypatch.setattr(table, "BY_HAND", right)
    table.cmd_gates(files)
    proof, gates = (table.json.loads((files.out / name).read_text()) for name in (table.PROOF, table.GATES))
    manifest = files.out / "manifest.json"
    registered = {f"{pi.FOLDER}/manifest.json": table.hash_file(manifest)}
    how, names = (registered, registered, table.cut_days.CUTS, sources.BUILDERS["published"], proof["code"].get), sources.GATES["published"]
    assert sources.proof(proof, files.out, list(pi.ITEMS), *how) == files.out / table.REBUILT
    assert sources.gates_open(gates, manifest, names) == [] and sources.gates_open(gates, files.out / "symbols.parquet", names)
    for wrong in ({"columns": {}}, {"outputs": {f"{pi.FOLDER}/manifest.json": "0"}}, {"values": {"file": table.REBUILT, "sha256": "0"}}):
        with pytest.raises(ValueError):
            sources.proof({**proof, **wrong}, files.out, list(pi.ITEMS), *how)
    waits = {**gates, "passed": False, "gates": {**gates["gates"], "P4": {"passed": None}}}
    assert len(sources.gates_open(waits, manifest, names)) == 2


def _only_files_of_one_run(files, path) -> None:
    """Each file for itself looks right; ``gates`` holds them against each other."""
    path.unlink(missing_ok=True)
    checks, proof = files.out / "checks.json", files.out / table.PROOF
    said, proven = table.json.loads(checks.read_text()), table.json.loads(proof.read_text())
    empty = {**said, "P1": {**said["P1"], "pairs": 0}, "P2": {**said["P2"], "cuts": {}}}
    causes = table.json.loads(files.causes.read_text())
    for file, content, what in [
            (checks, empty, "checks.json, by the manifest; the days of checks.json; the stock-days of P1"), (checks, {**said, "runtime": 0}, "checks.json, by the manifest"),
            *((checks, {**said, "P1": {**said["P1"], "beside": beside}}, "checks.json, by the manifest; the stock-days of P1 in checks.json$") for beside in (
                {}, {**said["P1"]["beside"], "listed fewer than 250 sessions": 4}, dict(list(said["P1"]["beside"].items())[1:]))),
            (proof, {"passed": True}, "the days of proof.json; the cells of proof.json; the inputs and the code of proof.json; the table of proof.json; cut_days.parquet"),
            *((proof, {**proven, "code": code}, "the inputs and the code of proof.json") for code in (
                {}, {**proven["code"], "another.py": "0"}, dict(list(proven["code"].items())[1:]), {**proven["code"], "scripts/u0_published_items.py": "0"})),
            (proof, {**proven, "days": ["2019-04-26"]}, "the days of proof.json"), (proof, {**proven, "outputs": {f"{pi.FOLDER}/manifest.json": "0"}}, "the table of proof.json"),
            (proof, {**proven, "values": {**proven["values"], "sha256": "0"}}, "cut_days.parquet"), (files.out / table.REBUILT, None, "cut_days.parquet")]:
        before = file.read_bytes()
        file.write_bytes(before + b" " if content is None else table.json.dumps(content).encode())
        files.causes.write_text(table.json.dumps({**causes, "checks_sha256": table.hash_file(checks)}))
        with pytest.raises(SystemExit, match=f"do not belong together: {what}"):
            table.cmd_gates(files)
        assert not path.exists()
        file.write_bytes(before)


def test_the_files_are_named_as_they_lie_under_the_data(files, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(table, "cmd_check", seen.append)
    monkeypatch.setattr("sys.argv", ["x", "check", "--data", str(tmp_path / "elsewhere")])
    table.main()
    assert seen[0].out == tmp_path / "elsewhere" / pi.FOLDER
    monkeypatch.undo()
    files.out = tmp_path / "beside"
    with pytest.raises(SystemExit, match="is not under"):
        table.cmd_build(files)
    assert not files.out.exists()


# -- three real companies by hand ------------------------------------------------------------------------

#: The manifest of the second table. It stands here and in docs/DATA.md: the proof names the builder's files, so none of them may change any more. The first table,
#: published_items_v1 (152bc0e6...), was built by other programs.
BUILT = "96d98685f5e5bdb19cbd2acb9c30e2e2650bab94994c309305986a79a1d73086"


@pytest.fixture(scope="module")
def items():
    if not (table.DATA / pi.FOLDER / "manifest.json").exists():
        pytest.skip("the table is not on this computer")
    return pi.load(table.DATA / pi.FOLDER, BUILT)


def test_three_companies_by_hand(items):
    found = table.by_hand(items)
    assert found["passed"] and found["figures"] == sum(map(len, table.BY_HAND.values())) and found["wrong"] == []


# -- the second table against the first ----------------------------------------------------------------------

@pytest.mark.usefixtures("torch_is_there")
def test_only_cells_with_a_cause_may_differ_from_the_first_table(files, tmp_path, monkeypatch):
    """The first table by the program as it was: no yield for young stocks, no close for a halt without rows, and 750 sums in ``beta_fp``."""
    from scripts import u0_published_items_compare as compare

    table.cmd_build(files)
    table.cmd_check(files)
    text = Path(pi.__file__).read_text(encoding="utf-8")
    for fault in ("a young stock has no yield", "a halt without rows has no close", "a halt without rows has no value", "beta_fp looks two days further back"):
        text = text.replace(*FAULTS[fault][:2])
    before = types.ModuleType("published_items_before")
    before.__file__ = pi.__file__
    monkeypatch.setitem(sys.modules, before.__name__, before)
    exec(compile(text, before.__name__, "exec"), before.__dict__)
    first = files.data / table.OLD

    def old_table(spoil=lambda arrays: None) -> list[str]:
        table.shutil.rmtree(first, ignore_errors=True)
        table.shutil.copytree(files.out, first)
        arrays = before.compute(before.trading(**table.read(files.data)), FIRST)
        spoil(arrays)
        about = table.json.loads((first / table.MANIFEST).read_text())
        for name, x in arrays.items():
            np.save(first / f"{name}.npy", x)
            about["extra"]["file_sha256"][f"{name}.npy"] = table.hash_file(first / f"{name}.npy")
        (first / table.MANIFEST).write_text(table.json.dumps(about))
        monkeypatch.setattr(table, "OLD_SHA256", table.hash_file(first / table.MANIFEST))
        (files.out / table.COMPARED).unlink(missing_ok=True)
        try:
            compare.main()
        except SystemExit as stopped:
            assert stopped.code == 3, stopped.code
        return table.json.loads((files.out / table.COMPARED).read_text())
    monkeypatch.setattr(compare, "code_state", lambda: {"commit": "none"})
    monkeypatch.setattr("sys.argv", ["x", "--data", str(files.data)])
    monkeypatch.setattr(compare, "COUNTED", {"dividend_yield": ("newly present", 0)})
    monkeypatch.setattr(compare, "NO_VALUE", {})
    count = old_table()["the auditor's counts"]["dividend_yield"]["found"]
    assert count > 100
    for auditor, no_value, good in ((count, {}, True), (count + 1, {}, False), (count + 188, {"689009.SH": {"stock-days": 188}}, False)):          # the last: explained by days that are not there
        monkeypatch.setattr(compare, "COUNTED", {"dividend_yield": ("newly present", auditor)})
        monkeypatch.setattr(compare, "NO_VALUE", no_value)
        found = old_table()
        assert found["passed"] is good and found["without a cause"] == {} and bool(found["counts that come out otherwise"]) is not good
    monkeypatch.setattr(compare, "COUNTED", {"dividend_yield": ("newly present", count)})
    monkeypatch.setattr(compare, "NO_VALUE", {})
    found = old_table()
    assert found["passed"] and found["without a cause"] == {}
    changed = {"dividend_yield", "beta_fp", *compare.CLOSES, *compare.OF_PEERS, *compare.LIQUIDITY}
    assert set(found["items"]) <= changed and changed - set(found["items"]) <= {"r_750_250", "season_23", "season_other_23", "high_250", "beta_fp"} and "dividend_start" in found["the same bit for bit"]
    assert found["items"]["dividend_yield"]["all"] == {"newly present": LISTED_LATE + 249 - FIRST, "no longer there": 0, "changed": 0}
    young, late, t = NAMES.index(YOUNG), LISTED_LATE + 249 - FIRST, SESSIONS.get_loc("2016-12-01") - FIRST

    def spoil(arrays):
        arrays["turn_20"][0, 5] = np.nextafter(arrays["turn_20"][0, 5], np.float32(9))
        arrays["dividend_start"][0, 5] = np.nan
        arrays["dividend_yield"][young, late] += 1                                                 # it has been listed for 250 sessions
        arrays["r_20_0"][0, t] = 0.5
        assert np.isnan(arrays["turn_250"][young, 0])
        arrays["turn_250"][young, 0] = 0.5                                                          # no longer there
    found = old_table(spoil)
    assert not found["passed"] and found["without a cause"] == {"turn_20": 1, "dividend_start": 1, "dividend_yield": 1, "r_20_0": 1, "turn_250": 1}
    (files.out / table.COMPARED).unlink()
    monkeypatch.setattr(table, "OLD_SHA256", "0")
    with pytest.raises(SystemExit, match="is not the first table"):
        compare.main()
    assert not (files.out / table.COMPARED).exists()


def test_young_stock_days_without_a_market_value_are_named(built):
    from scripts import u0_published_items_compare as compare

    p, i = built[0], NAMES.index(YOUNG)
    everywhere, cap, found = np.ones((len(NAMES), len(SESSIONS) - FIRST), bool), p.market_cap.copy(), built[1]["dividend_yield"].copy()
    cap[i, 1100:1104] = found[i, 1100 - FIRST:1104 - FIRST] = np.nan
    named = {"stock-days": 4, "first": str(SESSIONS[1100].date()), "last": str(SESSIONS[1103].date())}
    assert compare.without_a_value(dataclasses.replace(p, market_cap=cap), FIRST, everywhere, found) == {YOUNG: named}
    assert compare.without_a_value(p, FIRST, everywhere, found) == {YOUNG: {**named, "with a market value": True}}
