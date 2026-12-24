"""The formula language: what is read, what is refused, and one spelling for the same formula."""
from __future__ import annotations

import pytest

from quantagent.factors.formula import MONEY, PRICE, PURE, SHARES, FormulaError, check, parse

UNITS = {"close": PRICE, "high": PRICE, "volume": SHARES, "amount": MONEY, "cap": MONEY, "turnover": PURE, "event": PURE, "calm": PURE}


@pytest.mark.parametrize("text", [
    "close + volume", "rank(close)", "log(close)", "zscore(high)", "less_industry(volume)", "close", "ts_mean(amount, 20)", "amount * amount * amount",
    "ts_mean(turnover, 7)", "forward_return_5d", "ts_mean(ts_mean(ts_mean(ts_mean(turnover, 5), 5), 5), 5)",
    "+".join(["rank(turnover)"] * 6)])
def test_formulas_without_sense_are_refused(text):
    with pytest.raises(FormulaError):
        check(parse(text), UNITS)


@pytest.mark.parametrize("text", [
    "delay(close, -1)", "delay(close, 0)", "delay(close)", "rank(close, 5)", "ts_mean(close, x)", "ts_mean(close, 5.0)", "ts_mean(close, True)",
    "__import__('os')", "close.real", "rank(x=close)", "1 + close", "lambda: 1", "close if close else high", "rank(", "ts_corr(close, 5)", ""])
def test_what_is_no_formula_is_not_read(text):
    with pytest.raises(FormulaError):
        parse(text)


def test_one_spelling_for_the_same_formula():
    assert parse("rank(cap) * rank(turnover)").text == parse("mul(rank(turnover), rank(cap))").text
    assert parse("rank(cap) - rank(turnover)").text != parse("rank(turnover) - rank(cap)").text
    f = parse("ts_corr(volume, close, 20) / rank(cap)")
    assert parse(f.text) == f and len(list(f.nodes())) == 6
