"""Judging formulas on a made-up market: what a verdict is, what the null does to it, and that a planted signal is found."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from quantagent.factors.formula import MONEY, PRICE, PURE, SHARES, parse  # noqa: E402
from quantagent.factors.formula_engine import Engine, average_rank  # noqa: E402
from quantagent.factors.judge import Judge  # noqa: E402
from quantagent.factors import search as S  # noqa: E402
from quantagent.factors.search import Search, random_signs  # noqa: E402

STOCKS, SESSIONS, FIRST, EVERY = 150, 900, 150, 5
UNITS = {"close": PRICE, "volume": SHARES, "amount": MONEY, "heat": PURE, "gap": PURE, "mood": PURE}
STATES = frozenset({"mood"})
PLANTED = "sub(rank(ts_mean(heat, 10)), rank(gap))"


@pytest.fixture(scope="module")
def market():
    g = torch.Generator().manual_seed(3)
    noise = lambda: torch.randn(STOCKS, SESSIONS, generator=g)  # noqa: E731
    fields = {"close": (0.02 * noise()).cumsum(1).exp() * 10, "volume": noise().exp() * 1e6, "heat": noise(), "gap": noise(), "mood": noise()[:1]}
    fields["amount"] = fields["close"] * fields["volume"]
    universe = torch.rand(STOCKS, SESSIONS, generator=g) > 0.05
    engine = Engine(fields, universe, torch.arange(STOCKS)[:, None].expand(-1, SESSIONS) % 5, first=FIRST, every=EVERY)
    wanted = engine.signals(parse(PLANTED)).nan_to_num()
    labels = wanted + 4 * torch.randn(wanted.shape, generator=g)
    labels[torch.rand(labels.shape, generator=g) < 0.02] = float("nan")
    return engine, labels, [engine.signals(parse("rank(amount)")), torch.randn(labels.shape, generator=g)]


def test_a_verdict_is_the_daily_correlation_beyond_the_controls(market):
    engine, labels, controls = market
    text = "ts_mean(heat, 20)"
    got = Judge(engine, labels, controls)(parse(text))
    x = engine.signals(parse(text))
    for t in (0, 41, 149):
        who = engine.universe[:, FIRST + EVERY * t] & labels[:, t].isfinite()
        rank = lambda v: (average_rank(torch.where(who, v, float("nan"))[:, None])[:, 0][who].double() - 0.5).numpy()  # noqa: E731
        design = np.column_stack([np.ones(int(who.sum())), *(rank(c[:, t]) for c in controls),
                                  *((torch.arange(STOCKS)[who] % 5 == k).numpy() for k in range(5))])
        a, b = rank(x[:, t]), rank(labels[:, t])
        left = a - design @ np.linalg.lstsq(design, a, rcond=None)[0]
        assert got.daily[t] == pytest.approx(np.corrcoef(left, b)[0, 1], abs=1e-4)
    assert got.coverage == 1 and 0.6 < got.persistence < 0.85                    # 15 of 20 sessions are shared


def test_a_copy_of_a_control_says_nothing_and_a_missing_value_is_an_average_one(market):
    engine, labels, controls = market
    judge = Judge(engine, labels, controls)
    assert (judge(parse("rank(amount)")).daily == 0).all()
    engine.fields["half"] = torch.where(torch.arange(STOCKS)[:, None] < STOCKS // 2, engine.fields["heat"], float("nan"))
    ranks, known = judge.ranks(parse("half"))
    assert (ranks[STOCKS // 2:] == 0).all() and judge(parse("half")).coverage == pytest.approx(0.5, abs=0.03)
    assert ranks.sum(0).abs().max() < 1e-4


def test_a_field_of_listed_stocks_is_measured_on_the_list(market):
    engine, labels, _ = market
    few = (torch.arange(STOCKS)[:, None] < 40).expand(-1, SESSIONS)
    engine.fields["loans"], engine.fields["listed"] = torch.where(few, engine.fields["heat"], float("nan")), few.float()
    whole, listed = Judge(engine, labels)(parse("loans")), Judge(engine, labels, lists={"loans": "listed"})
    assert whole.coverage < 0.3 and listed(parse("loans")).coverage == 1 == listed(parse("heat")).coverage
    assert listed(parse("loans * heat")).fewest == whole.fewest < 40 < listed(parse("heat")).fewest
    half = torch.where(torch.arange(STOCKS)[:, None] % 2 == 0, engine.fields["loans"], float("nan"))
    engine.fields["half_loans"] = half
    assert Judge(engine, labels, lists={"half_loans": "listed"})(parse("half_loans")).coverage == pytest.approx(0.5, abs=0.05)


def test_turned_labels_turn_the_numbers_of_their_days(market):
    engine, labels, controls = market
    signs = torch.tensor(random_signs(1, labels.shape[1], 5)[0], dtype=torch.float32)
    middle = labels.nanmean(0)
    plain, turned = (Judge(engine, y, controls)(parse("ts_mean(heat, 10)")).daily for y in (labels, (labels - middle) * signs))
    np.testing.assert_allclose(turned, plain * signs.numpy(), atol=2e-3)


def test_a_planted_signal_is_found_and_stands_above_the_null(market, monkeypatch):
    engine, labels, controls = market
    for name, small in (("POPULATION", 60), ("BROOD", 60), ("MIN_STOCKS", 100)):
        monkeypatch.setattr(S, name, small)
    search = Search(Judge(engine, labels, controls), UNITS, limit=600, states=STATES)
    days = labels.shape[1]
    real, *null = search.run([0], np.vstack([np.ones(days), random_signs(8, days, 0)]))
    text, score = real.best
    assert score > max(s.best[1] for s in null) + 2
    truth, found = (average_rank(engine.signals(parse(t))) for t in (PLANTED, text))
    both = ~truth.isnan() & ~found.isnan()
    assert abs(np.corrcoef(truth[both], found[both])[0, 1]) > 0.6
