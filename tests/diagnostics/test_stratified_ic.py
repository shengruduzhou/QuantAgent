"""A-share board label by symbol prefix."""

from __future__ import annotations


from quantagent.diagnostics.stratified_ic import board_of


def test_board_of_prefix_table():
    assert board_of("600519.SH") == "SH_Main_沪主板"
    assert board_of("601318.SH") == "SH_Main_沪主板"
    assert board_of("603259.SH") == "SH_Main_沪主板"
    assert board_of("605358.SH") == "SH_Main_沪主板"
    assert board_of("000001.SZ") == "SZ_Main_深主板"
    assert board_of("002475.SZ") == "SZ_Main_深主板"
    assert board_of("300750.SZ") == "ChiNext_创业"
    assert board_of("301236.SZ") == "ChiNext_创业"
    assert board_of("688981.SH") == "STAR_科创"
    assert board_of("832000.BJ") == "BSE_北交所"
    assert board_of("XYZ") == "OTHER"
    assert board_of("") == "OTHER"
    assert board_of(None) == "OTHER"  # type: ignore[arg-type]


def test_codes_the_old_prefix_table_did_not_know():
    assert board_of("920001.BJ") == "BSE_北交所"
    assert board_of("302132.SZ") == "ChiNext_创业"
    assert board_of("689009.SH") == "STAR_科创"


def test_label_follows_the_authoritative_classifier_for_every_prefix():
    from quantagent.data.ashare.symbols import classify_code

    label = {
        "STAR": "STAR_科创",
        "ChiNext": "ChiNext_创业",
        "SH_Main": "SH_Main_沪主板",
        "SZ_Main": "SZ_Main_深主板",
        "BSE": "BSE_北交所",
        "OTHER": "OTHER",
    }
    for prefix in range(1000):
        code = f"{prefix:03d}001"
        assert board_of(code) == label[classify_code(code)[1]], code
