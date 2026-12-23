"""A-share board label used by the sector/ST exposure audit."""

from __future__ import annotations

from quantagent.data.ashare import symbols

_LABELS: dict[str, str] = {
    symbols.BOARD_STAR: "STAR_科创",
    symbols.BOARD_CHINEXT: "ChiNext_创业",
    symbols.BOARD_SH_MAIN: "SH_Main_沪主板",
    symbols.BOARD_SZ_MAIN: "SZ_Main_深主板",
    symbols.BOARD_BSE: "BSE_北交所",
}


def board_of(symbol: str) -> str:
    """Audit label for the board of an A-share symbol.

    Only the labels live here. The prefix rules are
    :func:`quantagent.data.ashare.symbols.classify_code`; the table this module
    used to keep left 920xxx, 302xxx and 689xxx in ``OTHER``. The code alone
    decides, so a wrong exchange suffix does not remove a row from the audit.

    Examples
    --------
    >>> board_of("600519.SH")
    'SH_Main_沪主板'
    >>> board_of("920001.BJ")
    'BSE_北交所'
    >>> board_of("XYZ")
    'OTHER'
    """
    if not isinstance(symbol, str):
        return "OTHER"
    try:
        _, board, _ = symbols.classify_code(symbol.split(".")[0])
    except symbols.SymbolError:
        return "OTHER"
    return _LABELS.get(board, "OTHER")


__all__ = ["board_of"]
