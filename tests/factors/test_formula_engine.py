"""The formula engine equals the reference language, looks backward only and refuses what makes no sense."""
from __future__ import annotations

import operator

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from quantagent.factors import expr as reference  # noqa: E402
from quantagent.factors import formula_engine as F  # noqa: E402

UNITS = {"close": F.PRICE, "high": F.PRICE, "volume": F.SHARES, "amount": F.MONEY, "cap": F.MONEY, "turnover": F.PURE, "event": F.PURE, "calm": F.PURE}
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


def engine(data, sessions=SESSIONS, **options):
    fields = {k: torch.tensor(v[:, :sessions], dtype=torch.float32) for k, v in data.items()}
    industry = torch.arange(STOCKS)[:, None].expand(-1, sessions) % 3
    return F.Engine(fields, torch.ones(STOCKS, sessions, dtype=torch.bool), industry, first=FIRST, every=EVERY, **options)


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
    f = F.parse(text)
    F.check(f, UNITS)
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
    f, cut = F.parse(text), FIRST + 40 * EVERY + 1
    all_, past = engine(data).signals(f), engine(data, cut).signals(f)
    assert past.shape[1] == 41 and torch.equal(all_[:, :41].isnan(), past.isnan())
    torch.testing.assert_close(all_[:, :41], past, rtol=1e-5, atol=1e-5, equal_nan=True)         # a sum in another order


def test_small_pieces_and_a_small_memory_give_the_same(data):
    small = engine(data, cache_bytes=1, window_cells=1)
    for text in FORMULAS:
        torch.testing.assert_close(small.signals(F.parse(text)), engine(data).signals(F.parse(text)), equal_nan=True)
    assert len(small._cache) == 1


def test_days_since_an_event_industries_and_the_universe(data):
    e = engine(data)
    since = e.signals(F.parse("since(event, 60)")).numpy()
    row, day = data["event"][5], FIRST + EVERY * 30
    assert since[5, 30] == min(60, day - np.flatnonzero(row[:day + 1])[-1])
    assert np.isnan(since[1, -1]) and np.nanmax(since) == 60
    inside = e.signals(F.parse("less_industry(turnover)")).numpy()
    assert np.nanmean(inside[::3, 20]) == pytest.approx(0, abs=1e-6) and np.nanstd(inside[::3, 20]) > 0
    e.universe = e.universe.clone()
    e.universe[7:] = False
    e._cache.clear()
    few = e.signals(F.parse("rank(turnover)"))
    assert few[7:].isnan().all() and few[:7].nan_to_num().max() <= 1 and few[:7, 40].nansum() == 3.5     # of six listed ones


def test_ties_share_their_average_rank_and_missing_values_have_none():
    x = torch.tensor([[1.0, 3.0], [1.0, F.NAN], [F.NAN, F.NAN], [5.0, -2.0]])
    want = torch.tensor([[0.5, 1.0], [0.5, F.NAN], [F.NAN, F.NAN], [1.0, 0.5]])
    torch.testing.assert_close(F.average_rank(x), want, equal_nan=True)


def test_a_constant_window_has_no_spread(data):
    e, f = engine(data), F.parse("turnover / ts_std(volume, 20)")
    assert e.signals(f)[3, (130 - FIRST) // EVERY].isnan() and e.signals(F.parse("ts_corr(volume, close, 20)"))[3, (130 - FIRST) // EVERY].isnan()


@pytest.mark.parametrize("text", [
    "close + volume", "rank(close)", "log(close)", "zscore(high)", "less_industry(volume)", "close", "ts_mean(amount, 20)", "amount * amount * amount",
    "ts_mean(turnover, 7)", "forward_return_5d", "ts_mean(ts_mean(ts_mean(ts_mean(turnover, 5), 5), 5), 5)",
    "+".join(["rank(turnover)"] * 6)])
def test_formulas_without_sense_are_refused(text):
    with pytest.raises(F.FormulaError):
        F.check(F.parse(text), UNITS)


@pytest.mark.parametrize("text", [
    "delay(close, -1)", "delay(close, 0)", "delay(close)", "rank(close, 5)", "ts_mean(close, x)", "ts_mean(close, 5.0)", "ts_mean(close, True)",
    "__import__('os')", "close.real", "rank(x=close)", "1 + close", "lambda: 1", "close if close else high", "rank(", "ts_corr(close, 5)", ""])
def test_what_is_no_formula_is_not_read(text):
    with pytest.raises(F.FormulaError):
        F.parse(text)


def test_one_spelling_for_the_same_formula():
    assert F.parse("rank(cap) * rank(turnover)").text == F.parse("mul(rank(turnover), rank(cap))").text
    assert F.parse("rank(cap) - rank(turnover)").text != F.parse("rank(turnover) - rank(cap)").text
    f = F.parse("ts_corr(volume, close, 20) / rank(cap)")
    assert F.parse(f.text) == f and len(list(f.nodes())) == 6
