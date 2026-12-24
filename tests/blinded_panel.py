"""One synthetic A-share-shaped panel that runs through the blinded periods.

``spoil`` changes every price, volume and feature dated inside them, and so also
each label that starts before them and ends inside. A path that keeps blinded
data out returns the same result for every ``spoil``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BLINDED_FROM = pd.Timestamp("2025-09-01")
SUSPENDED = "600001.SH"  # no row 2025-08-22..2025-08-28, so its exits come later
FEATURES = ("momentum_5d", "volume_ratio", "noise_a", "late_feature")


def prices(*, spoil: int, start: str = "2024-01-02", end: str = "2026-07-31", symbols: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    other = np.random.default_rng(1000 + spoil)
    dates = pd.bdate_range(start, end)
    blinded = dates >= BLINDED_FROM
    frames = []
    for i in range(symbols):
        returns = rng.normal(0.0003 * (i - symbols / 4), 0.02, len(dates))  # a trend a model can find
        volume = rng.uniform(1e6, 5e6, len(dates))
        noise = rng.normal(size=len(dates))
        returns[blinded] = other.normal(0.02 * (-1) ** spoil, 0.05, int(blinded.sum()))
        volume[blinded] = other.uniform(1e5, 9e7, int(blinded.sum()))
        noise[blinded] = other.normal(3.0 * spoil, 1.0, int(blinded.sum()))
        close = 10.0 * np.cumprod(1.0 + returns)
        frames.append(
            pd.DataFrame(
                {
                    "trade_date": dates,
                    "symbol": f"60000{i}.SH" if i < 10 else f"6000{i}.SH",
                    "open": close * (1 + 0.001 * noise.clip(-2, 2)),
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "volume": volume,
                    "amount": close * volume,
                    "noise_a": noise,
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    gap = (out["symbol"] == SUSPENDED) & out["trade_date"].between("2025-08-22", "2025-08-28")
    return out[~gap].sort_values(["symbol", "trade_date"]).reset_index(drop=True)


def labelled(
    *, spoil: int, horizons: tuple[int, ...] = (1, 5), label_ends: bool = True, **kwargs
) -> pd.DataFrame:
    """Features and delay-1 labels that exit on the symbol's own later row.

    Also the other columns a real build carries from after the decision (entry
    price, excess and rank labels) and the ST and suspension flags, which differ
    between the variants inside the blinded periods.
    """
    out = prices(spoil=spoil, **kwargs)
    by_symbol = out.groupby("symbol", sort=False)
    out["momentum_5d"] = by_symbol["close"].pct_change(5, fill_method=None).fillna(0.0)
    out["volume_ratio"] = out["volume"] / by_symbol["volume"].transform(lambda v: v.rolling(5, 1).mean())
    # Exists almost only inside the blinded periods, and only in one variant: a
    # feature choice by coverage over all rows depends on ``spoil``.
    seen = out["trade_date"].ge(BLINDED_FROM) & (spoil % 2 == 1)
    out["late_feature"] = out["noise_a"].where(seen | (out.groupby("symbol").cumcount() % 5 == 0))
    flagged = out["trade_date"].ge(BLINDED_FROM) & (out["symbol"].str[5].astype(int) % 3 == spoil % 3)
    out["is_st"], out["is_suspended"] = flagged, flagged & (out["trade_date"].dt.day % 5 == 0)
    entry = by_symbol["close"].shift(-1)
    out["entry_close_t1"] = entry
    for h in horizons:
        out[f"forward_return_{h}d"] = by_symbol["close"].shift(-(1 + h)) / entry - 1.0
        by_date = out.groupby("trade_date")[f"forward_return_{h}d"]
        out[f"forward_excess_return_{h}d"] = out[f"forward_return_{h}d"] - by_date.transform("mean")
        out[f"forward_rank_{h}d"] = by_date.rank(pct=True)
        if label_ends:
            out[f"label_end_{h}d"] = by_symbol["trade_date"].shift(-(1 + h))
    out["available_at"] = out["trade_date"]
    return out.sort_values(["trade_date", "symbol"]).reset_index(drop=True)


FALLEN = "600099.SH"
ST_FROM = pd.Timestamp("2025-06-17")


def with_fallen(frame: pd.DataFrame, *, horizons: tuple[int, ...]) -> pd.DataFrame:
    """``frame`` plus a stock that turns ST on 2025-06-17, falls 10% a day and is delisted on 06-30.

    As in the certified gold files, its rows stop when it turns ST while the
    labels before that date keep the returns it really had.
    """
    model = frame[frame["symbol"] == "600002.SH"].sort_values("trade_date")
    rows = model[model["trade_date"] <= "2025-06-30"].copy()
    after = (rows["trade_date"] >= ST_FROM).to_numpy()
    close = rows["close"].to_numpy(copy=True)
    close[after] = close[~after][-1] * 0.9 ** np.arange(1, after.sum() + 1)
    rows["symbol"], rows["close"] = FALLEN, close
    for h in horizons:
        rows[f"forward_return_{h}d"] = rows["close"].shift(-(1 + h)) / rows["close"].shift(-1) - 1.0
        if f"label_end_{h}d" in frame.columns:
            rows[f"label_end_{h}d"] = rows["trade_date"].shift(-(1 + h))
    out = pd.concat([frame, rows[~after]], ignore_index=True)
    return out.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
