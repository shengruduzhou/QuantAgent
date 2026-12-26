"""Accepting formulas and blending them, on made-up numbers."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from quantagent.factors.fields import UNITS  # noqa: E402
from quantagent.factors.formula import parse, units_of  # noqa: E402
from quantagent.factors.formula_engine import Engine  # noqa: E402
from quantagent.factors.search import Verdict  # noqa: E402
from quantagent.research.model_comparison import _ridge_fit_predict  # noqa: E402
from quantagent.research.alpha_study import BETA, CONTROLS, accept, null_threshold, ridge_scores  # noqa: E402

STOCKS, DAYS = 400, 100


def _ranks(x: torch.Tensor) -> torch.Tensor:
    rank = x.argsort(0).argsort(0).float()
    return (rank - rank.mean(0)) / STOCKS


@pytest.fixture
def world():
    g = torch.Generator().manual_seed(1)
    draw = lambda: torch.randn(STOCKS, DAYS, generator=g)  # noqa: E731
    known = draw()
    values = {"good": draw(), "copy": None, "fades": draw(), "turned": draw(), "weak": draw(), "librarian": known + 0.3 * draw()}
    values["copy"] = values["good"] + 0.5 * draw()
    level = {"good": 0.05, "copy": 0.045, "fades": 0.05, "turned": -0.05, "weak": 0.001, "librarian": 0.05}
    memory = {name: Verdict(np.full(DAYS, level[name], dtype=np.float32), 0.9, 1.0, 400) for name in values}
    memory["fades"].daily[70:] = 0.02
    judge = SimpleNamespace(ranks=lambda formula: (_ranks(values[formula.op]), None))
    judged = {"good": 9.0, "copy": 8.0, "fades": 8.5, "turned": 7.0, "weak": 1.0, "librarian": 8.8}
    return [SimpleNamespace(judged=judged)], SimpleNamespace(memory=memory), judge, _ranks(known)[None]


def test_only_new_lasting_formulas_above_the_null_are_accepted(world):
    taken, turned_away = accept(*world, above=5.0)
    assert [(a.text, a.direction) for a in taken] == [("good", 1), ("turned", -1)]
    assert turned_away == {"not above the null": 1, "does not last": 1, "too like another": 2}
    assert taken[1].first == pytest.approx(0.05) and taken[1].last == pytest.approx(0.05)
    assert accept(*world, above=9.0)[0] == []                               # equal to the threshold is not above it


def test_the_opposite_of_a_known_factor_is_no_news(world):
    searches, search, judge, library = world
    taken, turned_away = accept(searches, search, judge, -library, above=5.0)
    assert [a.text for a in taken] == ["good", "turned"] and turned_away["too like another"] == 2


def test_no_more_than_twenty_are_accepted(world):
    _, search, _, library = world
    g = torch.Generator().manual_seed(2)
    values = {f"f{i:02d}": torch.randn(STOCKS, DAYS, generator=g) for i in range(30)}
    search.memory.update({name: Verdict(np.full(DAYS, 0.05, dtype=np.float32), 0.9, 1.0, 400) for name in values})
    judge = SimpleNamespace(ranks=lambda formula: (_ranks(values[formula.op]), None))
    halves = [SimpleNamespace(judged={n: 10.0 - i / 10 for i, n in enumerate(values) if i % 2 == k}) for k in (0, 1)]
    taken, _ = accept(halves, search, judge, library, above=5.0)
    assert [a.text for a in taken] == [f"f{i:02d}" for i in range(20)]      # best first, whichever search found them


def test_the_threshold_is_the_kth_largest_and_needs_enough_repetitions():
    best = list(np.random.default_rng(0).permutation(np.arange(60.0)))
    assert null_threshold(best, 3) == 57
    with pytest.raises(ValueError, match="too few"):
        null_threshold(best[:59], 3)
    with pytest.raises(ValueError, match="found nothing"):
        null_threshold([*best[:59], -np.inf], 3)


def test_the_ridge_is_the_one_of_e1_and_sees_the_training_days_only():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(7, 80, 30, generator=g) * torch.tensor([1, 0.3, 1, 1, 0.02, 1, 0])[:, None, None]        # the last column is empty
    y = torch.einsum("f,fsd->sd", torch.tensor([1.0, -0.5, 0, 0, 5, 0, 1]), x) + torch.randn(80, 30, generator=g)
    y[torch.rand(80, 30, generator=g) < 0.1] = float("nan")
    train = torch.arange(30) < 20
    keep = y.isfinite() & train
    x = x - x[:, keep].mean(1)[:, None, None]                                # E1 takes the mean out, centred ranks have none
    scores, weights = ridge_scores(x, y, train)
    rows, target = x[:, keep].numpy().T.astype(float), y[keep].numpy().astype(float)
    want = _ridge_fit_predict(rows, target, x.flatten(1).numpy().T.astype(float), 1e-3 * len(rows)) - target.mean()
    np.testing.assert_allclose(scores.numpy().ravel(), want, atol=2e-5)
    assert weights[-1] == 0
    y[:, 20:] = 1e6                                                          # labels after the cutoff change nothing
    assert torch.equal(ridge_scores(x, y, train)[1], weights)
    with pytest.raises(ValueError, match="no labelled row"):
        ridge_scores(x, y, torch.zeros(30, dtype=torch.bool))


def test_the_controls_are_formulas_and_beta_is_the_regression_slope():
    for text in CONTROLS:
        units_of(parse(text), UNITS)
    g = np.random.default_rng(5)
    market = g.normal(0, 0.01, (1, 300))
    stocks = np.array([[0.5], [1.0], [1.6]]) * market + g.normal(0, 0.01, (3, 300))
    stocks[2, 100] = np.nan
    fields = {"ret1": torch.tensor(stocks, dtype=torch.float32), "market_ret1": torch.tensor(market, dtype=torch.float32)}
    engine = Engine(fields, torch.ones(3, 300, dtype=torch.bool), torch.zeros(3, 300, dtype=torch.long), first=260, every=39)
    got = engine.signals(parse(BETA)).numpy()
    for day, t in enumerate((260, 299)):
        for stock in (0, 1):
            window = slice(t - 249, t + 1)
            assert got[stock, day] == pytest.approx(np.polyfit(market[0, window], stocks[stock, window], 1)[0], rel=1e-3)
    assert np.isnan(got[2]).all()                                            # a return is missing in the window
