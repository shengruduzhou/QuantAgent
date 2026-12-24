"""The formula search on made-up markets: what a verdict is, what the null is, and that a planted signal is found."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from quantagent.factors.formula_engine import MONEY, PRICE, PURE, SHARES, Engine, average_rank, check, parse
from quantagent.factors.search import Breeder, Judge, Search, Verdict, fitness, random_signs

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


def test_turned_labels_turn_the_numbers_of_their_days(market):
    engine, labels, controls = market
    signs = torch.tensor(random_signs(1, labels.shape[1], 5)[0], dtype=torch.float32)
    middle = labels.nanmean(0)
    plain, turned = (Judge(engine, y, controls)(parse("ts_mean(heat, 10)")).daily for y in (labels, (labels - middle) * signs))
    np.testing.assert_allclose(turned, plain * signs.numpy(), atol=2e-3)


def test_the_fitness_is_a_t_value_less_the_price_of_length_and_turnover():
    g = np.random.default_rng(0)
    daily, signs = g.normal(0.01, 0.1, (4, 200)), np.vstack([np.ones(200), random_signs(2, 200, 1)])
    out = fitness(daily, np.array([1, 5, 9, 12]), np.array([1.0, 0.5, 0.9, 0.0]), signs)
    for s, row in enumerate(signs):
        for f, x in enumerate(daily * row):
            t = x.mean() / x.std(ddof=1) * np.sqrt(200) * np.sign(x[:140].mean())
            assert out[s, f] == pytest.approx(t - 0.05 * [1, 5, 9, 12][f] - 2 * (1 - [1.0, 0.5, 0.9, 0.0][f]))
    assert (np.abs(signs) == 1).all() and (signs[1:, ::4] == signs[1:, 3::4]).all() and abs(random_signs(400, 200, 2).mean()) < 0.02


def test_the_breeder_hands_out_allowed_formulas_that_tell_stocks_apart():
    breeder = Breeder(UNITS, 7, STATES)
    born = [breeder.fresh() for _ in range(300)]
    born += [breeder.child(breeder.random.choice(born), breeder.random.choice(born)) for _ in range(600)]
    for formula in born:
        check(formula, UNITS)
        assert {n.op for n in formula.nodes() if not n.args} - STATES
    assert len({f.text for f in born}) > 700
    twin = Breeder(UNITS, 7, STATES)
    assert [twin.fresh().text for _ in range(300)] == [f.text for f in born[:300]]


def _numbers(formula):
    """A verdict without a market: fixed noise for each text."""
    g = np.random.default_rng(abs(hash(formula.text)) % 2**32)
    return Verdict(g.normal(0, 0.1, 120).astype(np.float32), 0.9, 0.3 if "gap" in formula.text else 1.0)


def test_searches_side_by_side_do_what_each_does_alone():
    signs = np.vstack([np.ones(120), random_signs(2, 120, 3)])
    how = dict(limit=230, population=40, brood=30, states=STATES)
    together = Search(_numbers, UNITS, **how).run([1, 2], signs)
    assert [(s.seed, s.signs is not None, len(s.judged)) for s in together] == [(k, True, 230) for _ in range(3) for k in (1, 2)]
    for row in range(3):
        alone = Search(_numbers, UNITS, **how).run([2], signs[row:row + 1])[0]
        assert alone.judged == together[2 * row + 1].judged and alone.best == together[2 * row + 1].best
    assert list(together[0].judged)[:40] == list(together[2].judged)[:40]        # the same seed starts alike
    assert not any("gap" in text for s in together for text in s.alive)          # too few stocks have a value
    given = Search(_numbers, UNITS, **how).run([1], signs[:1], start=["rank(heat)"])[0]
    assert next(iter(given.judged)) == "rank(heat)"


def test_a_planted_signal_is_found_and_stands_above_the_null(market):
    engine, labels, controls = market
    search = Search(Judge(engine, labels, controls), UNITS, limit=600, population=60, brood=60, states=STATES)
    days = labels.shape[1]
    real, *null = search.run([0], np.vstack([np.ones(days), random_signs(8, days, 0)]))
    text, score = real.best
    assert score > max(s.best[1] for s in null) + 2
    truth, found = (average_rank(engine.signals(parse(t))) for t in (PLANTED, text))
    both = ~truth.isnan() & ~found.isnan()
    assert abs(np.corrcoef(truth[both], found[both])[0, 1]) > 0.6
