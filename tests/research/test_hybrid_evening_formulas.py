"""The formulas as an evening computes them, on a made-up market of a few industries. On the processor."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from quantagent.factors.formula import parse  # noqa: E402
from quantagent.factors.formula_engine import Engine  # noqa: E402
from quantagent.factors.judge import centred_ranks  # noqa: E402
from quantagent.research import hybrid_evening_formulas as formulas  # noqa: E402
from quantagent.research import hybrid_evening_rules as rules  # noqa: E402
from quantagent.research import hybrid_model as model  # noqa: E402
from quantagent.research.hybrid_evening_tables import Refused  # noqa: E402

STOCKS, SESSIONS, DAYS = 220, 300, 20
OTHER = "sign(sub(add(abs(zscore(turnover)), unusual_day), since(since(largest_fall, 10), 5)))"
TEXTS = (formulas.F3, OTHER, formulas.F1, formulas.F2)
SILENT, NOWHERE = 3, 7                           # an industry none of whose stocks is ever on the exchange's list; the stocks without an industry are those with this remainder
NO_ENTRY = SESSIONS - 4                          # a day on which no stock at all is on it


@pytest.fixture
def market(monkeypatch):
    monkeypatch.setattr(formulas, "ON_THE_EDGE", {formulas.digest(TEXTS): (formulas.F1, formulas.F2, formulas.F3)})
    draw, shape = np.random.default_rng(5), (STOCKS, SESSIONS)
    industry = np.repeat((np.arange(STOCKS) % 9)[:, None], SESSIONS, 1)
    industry[np.arange(STOCKS) % 31 == NOWHERE] = -1
    listed = (draw.random(shape) < 0.03) & (industry != SILENT)
    listed[:, NO_ENTRY] = False
    fall = draw.integers(-20, 0, shape) / 200 * (draw.random(shape) < 0.3)
    fields = {"on_margin_list": np.repeat((np.arange(STOCKS) % 2)[:, None], SESSIONS, 1), "unusual_day": listed, "unusual_sold": listed * draw.lognormal(16, 1, shape), "largest_fall": fall,
              "turnover": draw.lognormal(0, 1, shape), "market_up": draw.random((1, SESSIONS))}
    universe = draw.random(shape) < 0.95
    return {name: x.astype(np.float32) for name, x in fields.items()}, universe, industry.astype(np.int16)


def _engine(market, first=SESSIONS - DAYS, last=SESSIONS - 1, row=slice(None)):
    fields, universe, industry = market
    return Engine({name: torch.tensor(x[:, :last + 1] if len(x) == 1 else x[row, :last + 1]) for name, x in fields.items()}, torch.tensor(universe[row, :last + 1]), torch.tensor(industry[row, :last + 1]), first=first, every=1)


def _exactly(market, day):
    """The three formulas of a day written out in double precision, what rounding leaves put to 0: the numbers that the rule must give."""
    fields, universe, industry = market
    there, code = universe[:, day], industry[:, day]
    at = lambda name: np.where(there, fields[name][:, day].astype(float), np.nan)  # noqa: E731

    def less_industry(x):
        out = np.full(len(x), np.nan)
        for k in set(code[code >= 0]):
            its = (code == k) & np.isfinite(x)
            out[its] = 0.0 if len(set(x[its])) == 1 else x[its] - x[its].mean()
        return out

    def zscore(x):
        return (x - np.nanmean(x)) / np.nanstd(x, ddof=1) if np.nanstd(x) > 1e-9 else np.full(len(x), np.nan)

    def sign(x):
        return np.where(np.abs(x) < 1e-9, 0.0, np.sign(x)) + 0 * x

    def since(name, w):
        x = fields[name][:, max(0, day - 400):day + 1] != 0
        ago = np.where(x.any(1), x[:, ::-1].argmax(1), 10 ** 6)
        return np.where(there, np.minimum(ago, w).astype(float), np.nan)

    def rank(x):
        known = np.isfinite(x)
        return np.where(known, [((x[known] < v).sum() + (x[known] <= v).sum() + 1) / (2 * known.sum()) for v in x], np.nan)

    sold, up = at("unusual_sold"), float(fields["market_up"][0, day])
    return {formulas.F1: at("on_margin_list") + sign(zscore(less_industry(zscore(sold)))) + sign(less_industry(np.sign(at("largest_fall")))),
            formulas.F2: sign(less_industry(since("largest_fall", 20)) * up + zscore(less_industry(sold))),
            formulas.F3: np.round(rank(since("on_margin_list", 60)) - (rank(at("unusual_day")) + zscore(since("largest_fall", 250))), 9)}


def _centred(x, there):
    return centred_ranks(torch.tensor(x)[:, None], torch.tensor(there)[:, None])[0][:, 0].numpy()


def test_the_rule_gives_what_exact_arithmetic_gives_for_the_year_and_for_the_day_alone(market):
    """A silent industry, stocks without one, a day without any entry and two groups for the third formula: the engine's own numbers differ there between an array of many days and one of the day, the rule's do not."""
    fields, universe, _ = market
    year, plain, moved = formulas.ranks(_engine(market), TEXTS), model.formula_ranks(_engine(market), TEXTS), 0
    for n, day in enumerate(range(SESSIONS - DAYS, SESSIONS)):
        there, row = universe[:, day], np.flatnonzero(universe[:, day] | (np.arange(STOCKS) % 3 > 0))             # a stock that had no price yet is not in the arrays of the evening
        alone, its = formulas.ranks(_engine(market, day, day, row), TEXTS)[:, :, 0], model.formula_ranks(_engine(market, day, day, row), TEXTS)[:, :, 0]
        exact = _exactly(market, day)
        for m, text in enumerate(TEXTS):
            assert np.abs(year[m, row, n] - alone[m]).max() < 1e-6, (text, day)
            if text in exact:
                assert np.abs(year[m, :, n].numpy() - _centred(exact[text], there)).max() < 1e-6, (text, day)
            else:
                assert torch.equal(year[m], plain[m])
        moved = max(moved, float((plain[:, row, n] - its).abs().max()))
    assert moved > 0.01                                                                             # without the rule this market shows the fault
    assert not (fields["unusual_sold"][:, NO_ENTRY]).any() and torch.equal(year[2, :, NO_ENTRY - SESSIONS + DAYS], torch.zeros(STOCKS))  # nobody has a value: the middle for all


def test_the_values_differ_from_the_engines_only_where_the_engine_has_rounding(market):
    engine = _engine(market)
    mine, its = formulas.values(engine, TEXTS), torch.stack([engine.signals(parse(text)) for text in TEXTS])
    assert torch.equal(mine.isnan(), its.isnan()) and all(torch.equal(a.nan_to_num(9), b.nan_to_num(9)) for a, b in zip(mine[:2], its[:2]))
    silent = engine.at_signals(engine.industry) == SILENT
    for a, b in zip(mine[2:], its[2:]):
        other = (a != b) & ~a.isnan()
        assert other.any() and not (other & ~silent).any(1).all() and (a[other] != b[other]).all()
    assert mine[2].isnan()[:, NO_ENTRY - SESSIONS + DAYS].all()


@pytest.mark.parametrize("size, kept", [(4e-6, False), (-4e-6, False), (6e-6, True), (-6e-6, True)])
def test_the_bound_of_the_first_two(market, monkeypatch, size, kept):
    """Where the engine has rounding its number is set by hand: below 5e-6 in size it is 0, above it it is a number."""
    signals = Engine.signals

    def asked(self, formula):
        x = signals(self, formula)
        alike = formulas._all_alike(self, signals(self, parse("zscore(unusual_sold)")))
        if formula.text == "zscore(less_industry(zscore(unusual_sold)))":
            return torch.where(alike, size, x)
        return x

    plain = _engine(market)
    alike = formulas._all_alike(plain, plain.signals(parse("zscore(unusual_sold)")))
    rest = plain.signals(parse("on_margin_list")) + plain.signals(parse("sign(less_industry(sign(largest_fall)))"))
    monkeypatch.setattr(formulas, "_same", lambda a, b: True)
    monkeypatch.setattr(Engine, "signals", asked)
    found = formulas._f1(_engine(market))
    assert alike.any() and torch.equal((found - rest)[alike].nan_to_num(5), torch.full_like(rest, np.sign(size) if kept else 0.0).where(~rest.isnan(), 5.0)[alike])


@pytest.mark.parametrize("gaps, groups", [((0.9e-5, 0.9e-5), [0, 0, 0]), ((1.1e-5, 0.9e-5), [0, 1, 1]), ((1.1e-5, 1.1e-5), [0, 1, 2])])
def test_neighbours_that_are_closer_than_the_bound_are_one_group(gaps, groups):
    """By the gaps between neighbours: a chain of close ones is one group, however long. The missing one stays missing, whatever the order."""
    line = np.array([0.25, 0.25 + gaps[0], 0.25 + sum(gaps)])
    x = torch.tensor(np.stack([[line[2], np.nan, line[0], line[1]], [np.nan, np.nan, np.nan, 1.0]], 1))
    found = formulas.together(x, formulas.CLOSE)
    first = [line[groups.index(g)] for g in groups]
    assert found[:, 0].tolist()[2:] + found[:, 0].tolist()[:1] == [first[0], first[1], first[2]] and found[1].isnan().all() and found[:, 1].isnan().tolist() == [True, True, True, False]


def test_a_number_below_the_bound_that_is_no_rounding_counts_as_0_and_is_named(market):
    """Point 4 of the order after the fourth review: the rule takes it for 0, and it does not stop the evening."""
    fields, universe, industry = market
    day, one = SESSIONS - 2, np.flatnonzero((industry[:, -1] == SILENT) & universe[:, -2])[0]
    was = formulas.values(_engine(market), TEXTS)
    assert formulas.taken_for_0(_engine(market), TEXTS).isnan().all()                            # rounding alone is not worth a word
    fields["unusual_sold"][one, day] = 1.0                                                     # one yuan beside millions: a real entry, 1e-9 of the spread of the market
    found, mine = formulas.taken_for_0(_engine(market), TEXTS), formulas.values(_engine(market), TEXTS)
    fields["unusual_sold"][one, day] = 0.0
    assert found.shape == (2, len(universe), was.shape[2]) and 0 < abs(float(found[1, one, -2])) < formulas.NOUGHT == rules.NOUGHT
    assert mine[1, one, -2] == was[1, one, -2]
    others = (industry[:, -2] == SILENT) & universe[:, -2]                                     # of the same industry, and so a little below its mean: real numbers too
    assert np.array_equal(found[1, :, -2].isfinite().numpy(), others) and found[:, :, -2].isfinite().sum() == found.isfinite().sum() and not found[:, ~others].isfinite().any()


@pytest.mark.parametrize("text", [formulas.F1, formulas.F2])
def test_parts_that_are_not_the_engines_formula_stop_the_run(market, monkeypatch, text):
    signals = Engine.signals
    monkeypatch.setattr(Engine, "signals", lambda self, formula: torch.nextafter(signals(self, formula), torch.tensor(9.0)) if formula.text == text else signals(self, formula))
    with pytest.raises(Refused, match="has other bits than the engine gives for it: " + ("add" if text == formulas.F1 else "sign")):
        formulas.values(_engine(market), TEXTS)


def test_another_model_is_refused_until_somebody_has_looked_at_its_formulas(market):
    for texts in (TEXTS[:3], TEXTS[::-1], (*TEXTS, "close"), ("close",)):
        for ask in (formulas.ranks, formulas.values):
            with pytest.raises(Refused, match="nobody has said which of them rounding decides") as why:
                ask(_engine(market), texts)
    assert why.value.code == 8


def test_the_twenty_are_those_of_the_kept_model():
    """The one real model: its formulas, in their order, where its folder is at hand."""
    path = Path("/home/shanhefu/QuantAgent/runtime/data/u0/hybrid_evening/kept/22b62b1aac90/columns.json")
    if not path.is_file():
        pytest.skip("the kept model is not on this machine")
    texts = json.loads(path.read_text(encoding="utf-8"))["formulas"]
    assert len(texts) == 20 and formulas.on_the_edge(texts) == (formulas.F1, formulas.F2, formulas.F3) and {formulas.F1, formulas.F2, formulas.F3} < set(texts)
    assert (formulas.NOUGHT, formulas.CLOSE, formulas.SAME_SCORE) == (5e-6, 1e-5, 1e-6)


def test_the_places_of_scores():
    assert formulas.places(np.array([0.1, 0.3, 0.3 - 9e-7, 0.2, 0.3 - 18e-7])).tolist() == [5, 1, 1, 4, 1]           # a chain of close ones shares one place, the next has its own
    assert formulas.places(np.array([0.3, 0.3 - 2e-6, 0.1])).tolist() == [1, 2, 3]
    assert formulas.places(np.array([0.0, formulas.SAME_SCORE])).tolist() == [2, 1]                                    # closer than it, not as close
    a = np.linspace(0, 1, 50)
    b = a.copy()
    b[[3, 4]] = b[[4, 3]]
    assert formulas.moved(a, a + 1e-8 * np.random.default_rng(1).normal(size=50)) == {"stocks": 50, "stocks on another place": 0, "furthest move in places": 0}
    assert formulas.moved(a, b) == {"stocks": 50, "stocks on another place": 2, "furthest move in places": 1}


def test_as_long_as_it_lasts_the_model_takes_the_formulas_from_here(market):
    was = model.formula_ranks
    with formulas.in_the_model():
        assert model.formula_ranks is formulas.ranks
    with pytest.raises(ZeroDivisionError), formulas.in_the_model():
        1 / 0
    assert model.formula_ranks is was
