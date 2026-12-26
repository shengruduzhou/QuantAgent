"""The formula engine equals the reference language, looks backward only and refuses what makes no sense."""
from __future__ import annotations

import operator

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from quantagent.factors import expr as reference  # noqa: E402
from quantagent.factors.formula import MONEY, PRICE, PURE, SHARES, check, parse  # noqa: E402
from quantagent.factors.formula_engine import NAN, Engine, average_rank  # noqa: E402

UNITS = {"close": PRICE, "high": PRICE, "volume": SHARES, "amount": MONEY, "cap": MONEY, "turnover": PURE, "event": PURE, "calm": PURE}
STOCKS, SESSIONS, FIRST, EVERY = 40, 330, 12, 5


@pytest.fixture(scope="module")
def data():
    g = np.random.default_rng(3)
    close = 10 * np.exp(np.cumsum(g.normal(0, 0.02, (STOCKS, SESSIONS)), 1))
    volume = np.exp(g.normal(12, 1, (STOCKS, SESSIONS))).round()
    out = {"close": close, "high": close * (1 + g.uniform(0, 0.03, close.shape)), "volume": volume, "amount": close * volume / 1e6,
           "cap": close * g.uniform(10, 1000, (STOCKS, 1)), "turnover": g.integers(1, 6, close.shape) / 100.0,           # many ties
           "event": np.where(g.random(close.shape) < 0.02, g.normal(size=close.shape), 0.0)}
    for x in out.values():
        x[0, :100] = np.nan                                      # listed later
        x[1, 200:] = np.nan                                      # delisted
        x[2, 150:153] = np.nan                                   # a gap
    out["volume"][3, 100:140] = 0.0                              # suspended: constant windows
    out["calm"] = (g.random((1, SESSIONS)) < 0.5).astype(float)
    return out


def engine(data, sessions=SESSIONS, every=EVERY, **options):
    fields = {k: torch.tensor(v[:, :sessions], dtype=torch.float32) for k, v in data.items()}
    industry = torch.arange(STOCKS)[:, None].expand(-1, sessions) % 3
    return Engine(fields, torch.ones(STOCKS, sessions, dtype=torch.bool), industry, first=FIRST, every=every, **options)


class Plain(reference.Expr):
    """Arithmetic in which a missing input gives a missing result."""

    def __init__(self, op, *parts):
        self.op, self.parts = op, parts

    def evaluate(self, frame):
        return self.op(*(p.evaluate(frame) for p in self.parts))


def translate(f):
    """The same formula in the reference language."""
    if not f.args:
        return reference.Column(f.op)
    x = [translate(a) for a in f.args]
    if f.window:
        if f.op in ("ts_corr", "ts_cov"):
            return {"ts_corr": reference.TsCorr, "ts_cov": reference.TsCov}[f.op](*x, f.window)
        return {"ts_mean": reference.TsMean, "ts_std": reference.TsStd, "ts_sum": reference.TsSum, "ts_max": reference.TsMax, "ts_min": reference.TsMin,
                "ts_rank": reference.TsRank, "ts_decay": reference.DecayLinear, "delay": reference.Delay, "delta": reference.Delta,
                "change": reference.Returns}[f.op](*x, f.window)
    if f.op in ("add", "sub", "mul"):
        return Plain(getattr(operator, f.op), *x)
    return {"div": reference.Div, "abs": reference.Abs, "sign": reference.Sign,
            "log": reference.Log, "rank": reference.Rank, "zscore": reference.CsZscore}[f.op](*x)


FORMULAS = [
    "close / ts_mean(close, 20) - high / ts_mean(high, 5)", "ts_std(change(close, 5), 60)", "rank(ts_sum(amount, 10) / cap)", "ts_max(high, 40) / close",
    "ts_min(close, 40) / close", "ts_rank(close, 60)", "ts_rank(turnover, 20)", "ts_decay(turnover, 10) / turnover", "delta(close, 20) / delay(close, 20)",
    "ts_corr(close, volume, 20)", "ts_corr(rank(turnover), rank(amount), 10)", "ts_cov(change(close, 5), turnover, 60)", "rank(turnover) * rank(cap)",
    "zscore(log(cap)) + zscore(turnover)", "sign(delta(close, 5)) * abs(change(close, 10))", "ts_std(volume, 10) / ts_mean(volume, 10)",
    "ts_mean(rank(ts_mean(amount, 5)), 250)"]


@pytest.mark.parametrize("text", FORMULAS)
def test_values_equal_the_reference_language(data, text):
    f = parse(text)
    check(f, UNITS)
    days = pd.bdate_range("2020-01-01", periods=SESSIONS)
    frame = pd.DataFrame({k: v.ravel() for k, v in data.items() if len(v) == STOCKS})
    frame["symbol"], frame["trade_date"] = np.repeat([f"{i:06d}" for i in range(STOCKS)], SESSIONS), np.tile(days, STOCKS)
    want = translate(f).evaluate(frame).to_numpy().reshape(STOCKS, SESSIONS)[:, FIRST::EVERY]
    got = engine(data).signals(f).numpy()
    want = np.where(np.isfinite(want), want, np.nan)
    if "volume" in text:                                         # the reference divides by rounding noise in a constant window
        want[3, (100 - FIRST) // EVERY:(160 - FIRST) // EVERY + 1] = got[3, (100 - FIRST) // EVERY:(160 - FIRST) // EVERY + 1]
    assert np.isfinite(got).sum() > 200 and (np.isnan(got) == np.isnan(want)).all()
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-4, equal_nan=True)


@pytest.mark.parametrize("text", [*FORMULAS, "since(event, 60)", "rank(less_industry(turnover))", "rank(turnover) * calm"])
def test_the_future_changes_nothing(data, text):
    f, cut = parse(text), FIRST + 40 * EVERY + 1
    all_, past = engine(data).signals(f), engine(data, cut).signals(f)
    assert past.shape[1] == 41 and torch.equal(all_[:, :41].isnan(), past.isnan())
    torch.testing.assert_close(all_[:, :41], past, rtol=1e-5, atol=1e-5, equal_nan=True)         # a sum in another order


def test_signal_days_have_the_values_of_all_days(data):
    texts = ("ts_mean(turnover, {})", "ts_std(close, {})", "ts_decay(volume, {})", "ts_corr(close, volume, {})", "ts_cov(calm, turnover, {})", "ts_rank(turnover, {})")
    for text in texts:
        for w in (4, 5, 7, 20, 60):                              # windows of whole groups of EVERY sessions and others
            for every in (EVERY, 1):
                f, e = parse(text.format(w)), engine(data, every=every)
                few, all_ = e._value(f, False), e._value(f, True)[:, FIRST::every]
                assert few.shape == all_.shape and few.isfinite().any()
                torch.testing.assert_close(few, all_, rtol=1e-6, atol=1e-7, equal_nan=True)


def test_small_pieces_and_a_small_memory_give_the_same(data):
    small = engine(data, cache_bytes=1, window_cells=1)
    for text in FORMULAS:
        torch.testing.assert_close(small.signals(parse(text)), engine(data).signals(parse(text)), equal_nan=True)
    assert len(small._cache) == 1


def test_days_since_an_event_industries_and_the_universe(data):
    e = engine(data)
    since = e.signals(parse("since(event, 60)")).numpy()
    row, day = data["event"][5], FIRST + EVERY * 30
    assert since[5, 30] == min(60, day - np.flatnonzero(row[:day + 1])[-1])
    assert np.isnan(since[1, -1]) and np.nanmax(since) == 60
    inside = e.signals(parse("less_industry(turnover)")).numpy()
    assert np.nanmean(inside[::3, 20]) == pytest.approx(0, abs=1e-6) and np.nanstd(inside[::3, 20]) > 0
    e.universe = e.universe.clone()
    e.universe[7:] = False
    e._cache.clear()
    few = e.signals(parse("rank(turnover)"))
    assert few[7:].isnan().all() and few[:7].nan_to_num().max() <= 1 and few[:7, 40].nansum() == 3.5     # of six listed ones


def test_ties_share_their_average_rank_and_missing_values_have_none():
    x = torch.tensor([[1.0, 3.0], [1.0, NAN], [NAN, NAN], [5.0, -2.0]])
    want = torch.tensor([[0.5, 1.0], [0.5, NAN], [NAN, NAN], [1.0, 0.5]])
    torch.testing.assert_close(average_rank(x), want, equal_nan=True)


def test_a_constant_window_has_no_spread_and_a_small_one_counts(data):
    held = slice((120 - FIRST) // EVERY + 1, (139 - FIRST) // EVERY + 1)             # windows of 20 inside sessions 100 to 139
    steady = {**data, "volume": data["volume"].copy()}
    steady["volume"][3:, 100:140] = np.linspace(0, 1e9 / 3, STOCKS - 3)[:, None]     # every stock at another level, the first at 0
    e = engine(steady)
    for text in ("turnover / ts_std(volume, 20)", "ts_corr(volume, close, 20)", "ts_corr(close, volume, 20)", "ts_corr(turnover, volume, 10)"):
        assert e.signals(parse(text))[3:, held].isnan().all(), text
    assert (e.signals(parse("ts_std(volume, 20)"))[3:, held] == 0).all()
    steady["volume"][3:, 100:140] *= 1 + 1e-5 * (-1.0) ** np.arange(40)
    few = engine(steady).signals(parse("ts_std(volume, 20) / ts_mean(volume, 20)"))[4:, held]
    torch.testing.assert_close(few, torch.full_like(few, 1e-5 * (20 / 19) ** 0.5), rtol=0.02, atol=0)


def test_a_constant_window_moves_with_nothing(data):
    """What is left of two equal large sums is rounding noise; its sign would be a factor out of thin air."""
    level = np.random.default_rng(8).uniform(1e8, 1e9, (STOCKS, 1)).astype(np.float32)
    e = engine({**data, "amount": np.broadcast_to(level, (STOCKS, SESSIONS)).copy()})
    for text in ("ts_cov(amount, turnover, 60)", "ts_cov(turnover, amount, 60)", "ts_std(amount, 60)"):
        got = e.signals(parse(text))[3:]
        assert (got.nan_to_num() == 0).all() and (got[:, -1] == 0).all(), text
    assert e.signals(parse("ts_corr(amount, turnover, 60)")).isnan().all()


def test_a_stock_without_an_industry_has_no_place_in_one_and_nothing_grows_from_zero(data):
    e = engine(data)
    e.industry = e.industry.clone()
    e.industry[5] = -1
    e._cache.clear()
    inside = e.signals(parse("less_industry(turnover)"))
    assert inside[5].isnan().all() and inside[8, 20:].isfinite().all()
    grown = e.signals(parse("change(volume, 5)"))
    from_zero = [d for d in range(grown.shape[1]) if 105 <= FIRST + EVERY * d < 145]           # stock 3 did not trade from 100 to 139
    assert grown[3, from_zero].isnan().all() and grown[4, from_zero].isfinite().all()
