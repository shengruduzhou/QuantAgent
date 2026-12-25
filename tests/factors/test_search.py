"""The formula search without a market: fitness, the null, the breeder, and searches side by side."""
from __future__ import annotations

import zlib

import numpy as np
import pytest

from quantagent.factors.formula import MONEY, PRICE, PURE, SHARES, check
from quantagent.factors import search as S
from quantagent.factors.search import Breeder, Found, Search, Verdict, fitness, random_signs

UNITS = {"close": PRICE, "volume": SHARES, "amount": MONEY, "heat": PURE, "gap": PURE, "mood": PURE}
STATES = frozenset({"mood"})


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
    g = np.random.default_rng(zlib.crc32(formula.text.encode()))
    return Verdict(g.normal(0, 0.1, 120).astype(np.float32), 0.9, 0.3 if "gap" in formula.text else 1.0, 299 if "close" in formula.text else 300)


def test_searches_side_by_side_do_what_each_does_alone(monkeypatch):
    signs = np.vstack([np.ones(120), random_signs(2, 120, 3)])
    monkeypatch.setattr(S, "POPULATION", 40)
    monkeypatch.setattr(S, "BROOD", 30)
    how = dict(limit=230, states=STATES)
    together = Search(_numbers, UNITS, **how).run([1, 2], signs)
    assert [(s.seed, s.signs is not None, len(s.judged)) for s in together] == [(k, True, 230) for _ in range(3) for k in (1, 2)]
    for row in range(3):
        alone = Search(_numbers, UNITS, **how).run([2], signs[row:row + 1])[0]
        assert alone.judged == together[2 * row + 1].judged and alone.best == together[2 * row + 1].best
    assert list(together[0].judged)[:40] == list(together[2].judged)[:40]        # the same seed starts alike
    assert not any("gap" in text or "close" in text for s in together for text in s.alive)       # too few stocks have a value
    given = Search(_numbers, UNITS, **how).run([1], signs[:1], start=["rank(heat)"])[0]
    assert next(iter(given.judged)) == "rank(heat)"


def test_a_formula_and_its_opposite_do_not_both_live_on():
    daily = np.random.default_rng(1).normal(0.02, 0.1, 120).astype(np.float32)
    search, found = Search(_numbers, UNITS, limit=2), Found(1, np.ones(120))
    search.memory = {"rank(heat)": Verdict(daily, 0.9, 1.0, 300), "rank(mood)": Verdict(-daily, 0.9, 1.0, 300)}
    search._select(found, list(search.memory))
    assert len(found.judged) == 2 and len(found.alive) == 1
