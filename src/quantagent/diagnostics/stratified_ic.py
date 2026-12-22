"""A-share board label used by the sector/ST exposure audit."""

from __future__ import annotations


_BOARD_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("688",), "STAR_科创"),
    (("300", "301"), "ChiNext_创业"),
    (("600", "601", "603", "605"), "SH_Main_沪主板"),
    (("000", "001", "002", "003"), "SZ_Main_深主板"),
    (("4", "8"), "BSE_北交所"),  # single-char prefix; checked last
)


def board_of(symbol: str) -> str:
    """Classify an A-share symbol into a board by code prefix.

    Examples
    --------
    >>> board_of("600519.SH")
    'SH_Main_沪主板'
    >>> board_of("300750.SZ")
    'ChiNext_创业'
    >>> board_of("688981.SH")
    'STAR_科创'
    >>> board_of("832000.BJ")
    'BSE_北交所'
    >>> board_of("XYZ")
    'OTHER'
    """
    if not isinstance(symbol, str) or not symbol:
        return "OTHER"
    code = symbol.split(".")[0]
    if not code:
        return "OTHER"
    for prefixes, label in _BOARD_RULES:
        for prefix in prefixes:
            if code.startswith(prefix):
                return label
    return "OTHER"


__all__ = ["board_of"]
