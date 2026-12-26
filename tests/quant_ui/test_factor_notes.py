"""What the factor lab says about a formula is held against the code that computes it."""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd
import pytest

from quantagent.factors import alpha101, technical_indicators  # noqa: F401 (registers its factors)
from quantagent.factors.registry import default_registry
from services.quant_api.language import factor_notes

NOTES = factor_notes()
#: Only days on which the longest window (250 days) is full are compared.
DAYS, COMPARED, STOCKS = 380, 100, 50
#: A quantity must go with the factor at least this closely on an average day: Spearman, over synthetic prices.
CLEAR = 0.15


def _prices() -> pd.DataFrame:
    """Random walks: every stock is drawn alike, so no quantity stands in for another."""
    draw = np.random.default_rng(25)
    days = pd.bdate_range("2020-01-01", periods=DAYS)
    stocks = []
    for number in range(STOCKS):
        close = 20 * np.exp(np.cumsum(draw.normal(0, 0.02, DAYS)))
        opened = close * np.exp(draw.normal(0, 0.01, DAYS))
        high = np.maximum(opened, close) * (1 + np.abs(draw.normal(0, 0.006, DAYS)))
        low = np.minimum(opened, close) * (1 - np.abs(draw.normal(0, 0.006, DAYS)))
        volume = np.exp(draw.normal(13, 0.5, DAYS))
        amount = volume * (low + (high - low) * draw.uniform(0.2, 0.8, DAYS))
        stocks.append(pd.DataFrame({"trade_date": days, "symbol": f"s{number:03d}", "open": opened, "high": high, "low": low, "close": close, "volume": volume, "amount": amount}))
    return pd.concat(stocks)


class _Language:
    """Reads the formulas of the notes with the operators the factors themselves use."""

    def __init__(self, data: pd.DataFrame) -> None:
        self.data, self.known = data, {}
        words = {name: data[name] for name in ("open", "high", "low", "close", "volume", "vwap", "returns")}
        for name, operator in {"rank": alpha101._rank, "scale": alpha101._scale}.items():
            words[name] = lambda x, run=operator: run(data, self.column(x))
        for name, operator in {
            "delay": alpha101._delay_series, "delta": alpha101._delta_series, "mean": alpha101._mean_series, "std": alpha101._std_series, "sum": alpha101._sum_series,
            "ts_min": alpha101._min_series, "ts_max": alpha101._max_series, "ts_rank": alpha101._ts_rank, "argmax": alpha101._argmax, "argmin": alpha101._argmin,
            "decay": alpha101._decay_linear, "product": alpha101._product,
        }.items():
            words[name] = lambda x, days, run=operator: run(data, self.column(x), days)
        for name, operator in {"corr": alpha101._corr, "cov": alpha101._cov}.items():
            words[name] = lambda x, y, days, run=operator: run(data, self.column(x), self.column(y), days)
        for name, operator in {"log": np.log, "abs": np.abs, "sign": np.sign}.items():
            words[name] = lambda x, run=operator: run(self.column(x))
        for name, operator in {"max": np.maximum, "min": np.minimum}.items():
            words[name] = lambda x, y, run=operator: run(self.column(x), self.column(y))
        words["clip"] = lambda x, low, high: self.column(x).clip(low, high)
        words["where"] = lambda condition, x, y: self.column(np.where(condition, x, y))
        words["ema"] = lambda x, days: self.column(x).groupby(data["symbol"], sort=False).transform(lambda one: one.ewm(span=days, adjust=False, min_periods=days).mean())
        self.words = {**words, "nan": np.nan, "__builtins__": {}}

    def column(self, value) -> pd.Series:
        return pd.Series(value.to_numpy() if isinstance(value, pd.Series) else value, index=self.data.index, dtype=float)

    def value(self, formula: str) -> pd.Series:
        if formula not in self.known:
            self.known[formula] = self.column(eval(formula, self.words)).replace([np.inf, -np.inf], np.nan)  # noqa: S307 (texts of this repository)
        return self.known[formula]


@pytest.fixture(scope="module")
def market():
    prices = _prices()
    data, *_ = alpha101._prepare_alpha_context(prices)
    compared = data["trade_date"].isin(data["trade_date"].drop_duplicates().nlargest(COMPARED))
    computed = {name: default_registry.get(name).compute(prices)["factor_value"] for name in NOTES}
    return _Language(data), data["trade_date"], compared, computed


def _goes_with(dates: pd.Series, left: pd.Series, right: pd.Series) -> float:
    """The mean over the days of the rank correlation between two columns."""
    rows = pd.DataFrame({"date": dates, "left": left, "right": right}).dropna()
    ranks = rows.groupby("date")[["left", "right"]].rank().assign(date=rows["date"])
    return ranks.groupby("date")[["left", "right"]].corr().xs("left", level=1)["right"].mean()


def test_the_formula_shown_is_the_one_that_runs(market):
    language, _, compared, computed = market
    wrong = {}
    for name, note in NOTES.items():
        if note["formula"] is None:
            continue
        code, shown = computed[name][compared], language.value(note["formula"])[compared]
        known = code.notna()
        if not known.any() or not np.allclose(code[known], shown[known], rtol=1e-6, atol=1e-9):
            wrong[name] = note["formula"]
    assert wrong == {}


def test_a_high_value_means_what_the_page_says(market):
    """Ten notes had lost their minus sign: the page called high what the code calls low."""
    language, dates, compared, computed = market
    wrong = {}
    for name, note in NOTES.items():
        for way, sign in (("rises", 1), ("falls", -1)):
            for formula, (words, _) in note[way].items():
                found = _goes_with(dates[compared], computed[name][compared], language.value(formula)[compared])
                if not sign * found > CLEAR:
                    wrong[name, words] = round(found, 3)
    assert wrong == {}


#: These change the scale or the sign of what is inside them, or choose between it: the terms inside decide the value.
THROUGH = {"rank", "scale", "sign", "abs", "log", "clip", "max", "min", "where"}
COLUMNS = {"open", "high", "low", "close", "volume", "vwap", "returns"}


def _terms(formula: str) -> set[tuple[frozenset, frozenset]]:
    """The terms a formula multiplies, adds or compares, each by its columns and its numbers of days."""
    def walk(node: ast.AST) -> set[tuple[frozenset, frozenset]]:
        if isinstance(node, ast.Call) and node.func.id in THROUGH:
            return set().union(*map(walk, node.args))
        if isinstance(node, (ast.Call, ast.Name)):
            inside = list(ast.walk(node))
            columns = frozenset(each.id for each in inside if isinstance(each, ast.Name)) & COLUMNS
            days = frozenset(each.value for call in inside if isinstance(call, ast.Call) for each in call.args if isinstance(each, ast.Constant))
            return {(columns, days)} if columns else set()
        return set().union(*map(walk, ast.iter_child_nodes(node)))
    return walk(ast.parse(formula, mode="eval").body)


def test_no_term_of_a_formula_is_left_out_of_what_a_high_value_means():
    """alpha040 multiplies a correlation by the rank of the volatility: with the correlation alone the page explained half of it."""
    assert _terms("-rank(std(high, 10)) * corr(high, volume, 10)") == {(frozenset({"high"}), frozenset({10})), (frozenset({"high", "volume"}), frozenset({10}))}
    left_out = {}
    for name, note in NOTES.items():
        if note["formula"] is not None:
            named = set().union(*(_terms(formula) for formula in [*note["rises"], *note["falls"]]))
            if missing := _terms(note["formula"]) - named:
                left_out[name] = [(sorted(columns), sorted(days)) for columns, days in missing]
    assert left_out == {}


def test_every_factor_that_runs_says_what_a_high_value_means():
    explained = {name for name, meta in default_registry.metas().items() if meta.category in ("alpha101", "technical_indicators") and not meta.description.startswith("[placeholder]")}
    assert set(NOTES) == explained
    assert [name for name, note in NOTES.items() if not (note["rises"] or note["falls"])] == []
    assert [name for name, note in NOTES.items() if note["formula"] is None and name.startswith("alpha")] == []
    assert {name: note["en"] for name, note in NOTES.items() if note["en"] != default_registry.get(name).description} == {}
