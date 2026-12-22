"""Every provider maps a bare code to the exchange the shared classifier names."""

from __future__ import annotations

import pandas as pd
import pytest

from quantagent.data.providers.akshare_financial_provider import to_akshare_symbol
from quantagent.data.providers.akshare_live_provider import _prefixed_a_symbol
from quantagent.data.providers.akshare_valuation_provider import _em_symbol, _suffix_from_code, _symbols_from_codes
from quantagent.data.providers.baostock_provider import to_baostock_symbol
from quantagent.data.providers.tushare_financial_provider import _tushare_code
from quantagent.data.v7_auto_range import standard_a_symbol, to_qlib_instrument

CODES = {
    "600519": "SH",
    "688981": "SH",
    "900901": "SH",
    "510300": "SH",
    "000001": "SZ",
    "300750": "SZ",
    "430047": "BJ",
    "832000": "BJ",
    "400001": "BJ",
    # The Beijing codes in use since 2023 start with a 9, like Shanghai B shares.
    "920001": "BJ",
}


@pytest.mark.parametrize(("code", "exchange"), CODES.items())
def test_bare_code(code, exchange):
    lower = exchange.lower()
    assert standard_a_symbol(code) == f"{code}.{exchange}"
    assert to_qlib_instrument(code) == f"{exchange}{code}"
    assert to_akshare_symbol(code) == f"{lower}{code}"
    assert _prefixed_a_symbol(code) == f"{lower}{code}"
    assert _suffix_from_code(code) == f"{code}.{exchange}"
    assert _em_symbol(code) == f"{exchange}{code}"
    assert to_baostock_symbol(code) == f"{lower}.{code}"
    assert _tushare_code(code) == f"{code}.{exchange}"


@pytest.mark.parametrize("symbol", ["000300.SH", "SH000300"])
def test_a_named_exchange_is_kept(symbol):
    # 000300 is an index in Shanghai and would be a stock code in Shenzhen.
    assert standard_a_symbol(symbol) == "000300.SH"
    assert _em_symbol(symbol) == "SH000300"


def test_a_malformed_vendor_code_is_dropped_and_reported():
    codes = pd.Series(["600519", "N/A", 1, "920001", "6005190"])
    with pytest.warns(UserWarning, match="2 malformed codes dropped"):
        symbols = _symbols_from_codes(codes)
    assert symbols.dropna().tolist() == ["600519.SH", "000001.SZ", "920001.BJ"]
