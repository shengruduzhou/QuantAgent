"""The lot rule and the price limit of a stock come from one board classifier."""

from __future__ import annotations

import pytest

from quantagent.data.ashare import symbols
from quantagent.market_rules import ashare as exchange_rules
from quantagent.quant_math.ashare import AshareRuleEngine

ETF = ("510", "511", "512", "513", "515", "516", "517", "518", "588", "159")
CONVERTIBLE = ("110", "113", "118", "123", "127", "128")


def _expected(prefix: str, suffix: str) -> str:
    """The table this adapter used before it delegated, written out in full."""
    if prefix in ETF:
        return "etf"
    if prefix in CONVERTIBLE:
        return "convertible_bond"
    if suffix == ".BJ" or prefix[0] in "84" or prefix == "920":
        return "bse"
    if prefix in ("688", "689"):
        return "star"
    if prefix in ("300", "301", "302"):
        return "chinext"
    return "main_board"


@pytest.mark.parametrize("suffix", ["", ".SH", ".SZ", ".BJ"])
def test_no_code_changed_board_when_the_copy_was_removed(suffix):
    engine = AshareRuleEngine()
    for number in range(1000):
        prefix = f"{number:03d}"
        symbol = f"{prefix}001{suffix}"
        assert engine.infer_board(symbol) == _expected(prefix, suffix), symbol


def test_futures_are_not_classified_as_stocks():
    assert AshareRuleEngine().infer_board("IF2612.CFFEX") == "futures_hedge"


def test_stock_board_is_the_one_that_sets_the_price_limit(monkeypatch):
    monkeypatch.setattr(
        exchange_rules, "exchange_board_for_symbol", lambda symbol: exchange_rules.STAR
    )
    engine = AshareRuleEngine()
    assert engine.infer_board("600519.SH") == "star"
    # Funds and bonds are recognised first and never reach the stock classifier.
    assert engine.infer_board("510300.SH") == "etf"


def test_price_limit_board_agrees_with_the_security_classifier():
    """`market_rules` may not import the data layer, so the two rules are compared here."""
    pairs = {
        symbols.BOARD_STAR: exchange_rules.STAR,
        symbols.BOARD_CHINEXT: exchange_rules.CHINEXT,
        symbols.BOARD_SH_MAIN: exchange_rules.SH_MAIN,
        symbols.BOARD_SZ_MAIN: exchange_rules.SZ_MAIN,
        symbols.BOARD_BSE: exchange_rules.BSE,
    }
    suffix = {symbols.SSE: "SH", symbols.SZSE: "SZ", symbols.BSE_EXCHANGE: "BJ"}
    compared = 0
    for number in range(1000):
        code = f"{number:03d}001"
        exchange, board, _ = symbols.classify_code(code)
        if board == symbols.BOARD_OTHER:
            continue
        symbol = f"{code}.{suffix[exchange]}"
        assert exchange_rules.exchange_board_for_symbol(symbol) == pairs[board], symbol
        compared += 1
    assert compared > 150
