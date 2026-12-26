"""Which factors read the average price or the volume, and which readings of them were made on the wrong scale.

The prices of a certified panel are adjusted. A volume as traded jumps beside them on every day on which shares are issued,
and the average price taken from it (amount / volume) measures the stock's dividend history. The factor files of
``gold/full_universe`` have both faults, and every reading on panel r29 was made with them. From r33 on the libraries
get both inputs on the scale of the prices (ENG_PANEL33, docs/DATA.md): under the same names these are new factors, and
every reading of them is a new trial.

The names are those of the factor registry. ``tests/factors/test_full_universe_price_factor_build.py`` computes every factor
with and without the fault and finds exactly those that stand here.
"""

from __future__ import annotations

from typing import Literal


def _named(prefix: str, *numbers: int) -> tuple[str, ...]:
    return tuple(f"{prefix}{number:03d}" for number in numbers)


READS_AVERAGE_PRICE = {
    "alpha101": _named(
        "alpha", 5, 11, 25, 27, 32, 36, 41, 42, 47, 50, 57, 61, 62, 64, 65, 66, 70, 71, 72, 73, 74, 75, 77, 78,
        81, 83, 84, 86, 94, 96, 98),
    "gtja191": _named("gtja", 8, 12, 13, 16, 36),
    "cicc_ashare80": (
        "cicc_mmt_vwap_gap", "cicc_doc_vwap_pct_20d", "cicc_doc_vwap_to_high_20d", "cicc_doc_vwap_to_low_20d",
        "cicc_trade_close_strength_20d"),
    "cicc_high_freq": ("cicc_last_30min_return", "cicc_closing_flow_ratio"),
}
#: Volume does not change the values of alpha094, but decides where it is missing. Four more CICC factors read the volume (of the days
#: that went up or down, or by more or less than the mean), but ask for 20 such days in a window of 20 and never have a value.
READS_VOLUME = {
    "alpha101": _named(
        "alpha", 2, 3, 6, 7, 11, 12, 13, 14, 15, 16, 17, 21, 22, 25, 26, 27, 28, 29, 30, 31, 35, 36, 39, 40, 43, 44, 45,
        47, 50, 52, 55, 60, 61, 62, 64, 65, 68, 70, 71, 72, 74, 75, 77, 78, 81, 83, 85, 86, 88, 92, 94, 95, 96, 98, 99),
    "gtja191": _named(
        "gtja", 1, 5, 9, 11, 16, 25, 29, 32, 36, 40, 42, 60, 62, 97, 100, 102, 111, 150, 168, 191),
    "cicc_ashare80": (
        "cicc_liq_volume_z_20d", "cicc_liq_volume_concentration_5d", "cicc_liq_volume_concentration_20d",
        "cicc_corr_ret_volchg_5d", "cicc_corr_close_volume_5d", "cicc_corr_ret_volchg_10d", "cicc_corr_close_volume_10d",
        "cicc_corr_ret_volchg_20d", "cicc_corr_close_volume_20d", "cicc_corr_ret_lag_volchg_10d", "cicc_corr_ret_lag_volchg_20d",
        "cicc_crowd_volume_conc_5d", "cicc_crowd_volume_conc_10d", "cicc_crowd_volume_conc_20d",
        "cicc_crowd_volume_autocorr_20d", "cicc_crowd_turnover_spike_20d"),
    "cicc_high_freq": ("cicc_close_volume_corr", "cicc_lead_lag_price_volume_corr", "cicc_turnover_concentration"),
}
#: The panels whose readings were made with the factor files of ``gold/full_universe``.
PANELS_ON_THE_TRADED_SCALE = frozenset({"full_universe_r29"})
#: These two take the average price from the traded amount and volume themselves (``vwap_or_unknown``), whatever the panel offers.
LIBRARIES_ON_THE_TRADED_SCALE = frozenset({"cicc_ashare80", "cicc_high_freq"})


def wrong_input(factor: str, panel: str) -> Literal["average_price", "volume"] | None:
    """What a reading of this factor on this panel got on the wrong scale; the average price where it got both.

    A wrong average price makes the reading one of another quantity. What the volume does to a reading was not measured.
    """
    for fault, readers in (("average_price", READS_AVERAGE_PRICE), ("volume", READS_VOLUME)):
        for library, names in readers.items():
            if factor in names and (panel in PANELS_ON_THE_TRADED_SCALE or library in LIBRARIES_ON_THE_TRADED_SCALE):
                return fault
    return None


__all__ = ["LIBRARIES_ON_THE_TRADED_SCALE", "PANELS_ON_THE_TRADED_SCALE", "READS_AVERAGE_PRICE", "READS_VOLUME", "wrong_input"]
