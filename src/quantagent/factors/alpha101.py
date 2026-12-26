from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from quantagent.factors.registry import FactorMeta, default_registry
from quantagent.factors.vwap import on_one_scale

BASE_COLUMNS = ("open", "high", "low", "close", "volume", "amount")

# Test/diagnostic switch: when True the per-symbol time-series helpers route to
# their original (slow, pandas ``rolling().apply``) reference implementations
# instead of the vectorized fast paths. The vectorized paths are validated to be
# numerically identical (<1e-9, see tests/factors/test_alpha101_equivalence.py);
# this flag exists only so that equivalence test can compare the two in-process.
_REFERENCE_HELPERS = False

# Module-level handles for the fork-based factor-parallel workers. Populated in
# the parent immediately before the worker pool is forked so children inherit
# them via copy-on-write (no pickling of the 15M-row panel). See
# ``_compute_factor_arrays_parallel``.
_WK_DATA: pd.DataFrame | None = None
_WK_ADV20: pd.Series | None = None
_WK_DELTA: pd.Series | None = None


def _symbol_blocks(data: pd.DataFrame) -> list[tuple[int, int]]:
    """Return ``[(start, stop), ...]`` row ranges for each contiguous symbol run.

    ``_base`` sorts the panel by ``["symbol", "trade_date"]`` so every symbol
    occupies one contiguous block of rows; the vectorized time-series helpers
    operate on these blocks by position (no per-group ``.loc`` alignment). The
    result is memoized on ``data.attrs`` so it is computed once per call to
    ``_prepare_alpha_context`` and inherited by forked workers via copy-on-write.
    """
    cached = data.attrs.get("_alpha_sym_blocks")
    if cached is not None:
        return cached
    symbols = data["symbol"].to_numpy()
    n = symbols.shape[0]
    if n == 0:
        blocks: list[tuple[int, int]] = []
    else:
        change = np.flatnonzero(symbols[1:] != symbols[:-1]) + 1
        bounds = np.empty(change.shape[0] + 2, dtype=np.int64)
        bounds[0] = 0
        bounds[1:-1] = change
        bounds[-1] = n
        blocks = list(zip(bounds[:-1].tolist(), bounds[1:].tolist()))
    data.attrs["_alpha_sym_blocks"] = blocks
    return blocks


def alpha001(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 1)


def alpha002(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 2)


def alpha003(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 3)


def alpha004(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 4)


def alpha005(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 5)


def alpha006(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 6)


def alpha007(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 7)


def alpha008(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 8)


def alpha009(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 9)


def alpha010(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 10)


def alpha011(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 11)


def alpha012(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 12)


def alpha013(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 13)


def alpha014(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 14)


def alpha015(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 15)


def alpha016(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 16)


def alpha017(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 17)


def alpha018(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 18)


def alpha019(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 19)


def alpha020(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 20)


def alpha021(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 21)


def alpha022(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 22)


def alpha023(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 23)


def alpha024(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 24)


def alpha025(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 25)


def alpha026(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 26)


def alpha027(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 27)


def alpha028(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 28)


def alpha029(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 29)


def alpha030(frame: pd.DataFrame) -> pd.DataFrame:
    return _compute_alpha(frame, 30)


def _make_alpha_wrapper(number: int) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def _wrapped(frame: pd.DataFrame) -> pd.DataFrame:
        return _compute_alpha(frame, number)

    _wrapped.__name__ = f"alpha{number:03d}"
    return _wrapped


# Programmatically expose alpha031..alpha101 as module-level functions matching the
# alpha001..alpha030 style. Implementations live in the _compute_alpha dispatch.
for _n in range(31, 102):
    globals()[f"alpha{_n:03d}"] = _make_alpha_wrapper(_n)
del _n


def compute_alpha101(
    frame: pd.DataFrame,
    names: list[str] | None = None,
    *,
    wide: bool = False,
    workers: int = 1,
    close_for_missing_average_price: bool = False,
) -> pd.DataFrame:
    """Compute the full Alpha101 family (1..101) in a single pass.

    Performance contract: the base frame (returns, vwap, log_volume) plus the
    two shared intermediates ``adv20 = mean(volume,20)`` and
    ``delta_close_1 = delta(close,1)`` are computed ONCE for the whole call.
    Previously, ``default_registry.batch_compute`` invoked each factor
    independently which re-ran ``_base`` 101 times on the full panel — that
    was the root cause of the multi-hour CPU bottleneck and pivot-time OOM
    on production-scale inputs.

    The per-symbol time-series operators (``ts_rank``, ``ts_argmax/min``,
    ``product``, ``decay_linear``, rolling ``corr/cov``) are vectorized over the
    contiguous symbol blocks (``sliding_window_view`` / position-based slicing)
    rather than ``groupby().rolling().apply(python_fn)``; ``ts_rank`` alone was
    ~95% of wall time before this change. Output is numerically identical to the
    original reference implementation (``<1e-9``; see the equivalence test).

    Parameters
    ----------
    wide:
        * ``False`` (default, backward-compatible): long form ``[trade_date,
          symbol, factor_name, factor_value]``.
        * ``True``: wide form ``[trade_date, symbol, alpha001, ..., alpha101]``.
          Skips the long-form intermediate (~10 GB on 3M-row panels) and the
          downstream pivot in the dataset builder, materially lowering peak RAM.
    workers:
        Number of worker processes for factor-level parallelism. ``1``
        (default) preserves the exact serial behavior. ``>1`` forks a pool
        (POSIX ``fork`` start method, so the panel is shared copy-on-write — not
        pickled) and computes the independent alpha factors concurrently. Each
        factor still sees the full cross-section, so cross-sectional ranks remain
        correct; results are reassembled in deterministic factor order, so the
        output is bit-for-bit identical to the serial path. Falls back to serial
        when ``fork`` is unavailable. Note: each returned factor column is ~8
        bytes/row, so peak RAM grows with both ``workers`` and panel size.
    close_for_missing_average_price:
        For the frozen candidates of the blinded test only: a missing turnover is
        replaced by the close, as when they were trained. Otherwise it stays missing.

    Alphas needing IndClass/cap (industry neutralization or market-cap-weighted
    operations) are registered as placeholders that return NaN until sector and
    valuation tables are wired into the feature lake. The caller can filter those
    out via the column-coverage report.
    """
    selected: list[int]
    if names is None:
        selected = list(range(1, 102))
    else:
        selected = sorted({int(str(n).removeprefix("alpha")) for n in names})
    data, adv20, delta_close_1 = _prepare_alpha_context(
        frame, close_for_missing_average_price=close_for_missing_average_price)

    results = _compute_factor_arrays(data, adv20, delta_close_1, selected, workers)

    if wide:
        wide_cols = {f"alpha{number:03d}": arr for number, arr in results.items()}
        if not wide_cols:
            return pd.DataFrame(columns=["trade_date", "symbol"])
        return pd.DataFrame(
            {"trade_date": data["trade_date"].to_numpy(),
             "symbol": data["symbol"].to_numpy(),
             **wide_cols},
        )

    frames: list[pd.DataFrame] = []
    for number, arr in results.items():
        frames.append(_format(data, f"alpha{number:03d}", pd.Series(arr, index=data.index)))
    if not frames:
        return pd.DataFrame(columns=["trade_date", "symbol", "factor_name", "factor_value"])
    return pd.concat(frames, ignore_index=True)


def _compute_factor_arrays(
    data: pd.DataFrame,
    adv20: pd.Series,
    delta_close_1: pd.Series,
    selected: list[int],
    workers: int,
) -> dict[int, np.ndarray]:
    """Compute each selected alpha as a cleaned float64 array, keyed by number.

    Insertion order follows ``selected`` so downstream wide-column / long-form
    assembly is deterministic regardless of the (serial or parallel) backend.
    """
    if workers and int(workers) > 1 and len(selected) > 1:
        parallel = _compute_factor_arrays_parallel(data, adv20, delta_close_1, selected, int(workers))
        if parallel is not None:
            return parallel
    results: dict[int, np.ndarray] = {}
    for number in selected:
        try:
            values = _alpha_value(data, number, adv20, delta_close_1)
        except ValueError:
            continue
        results[number] = values.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    return results


def _factor_worker(number: int) -> tuple[int, np.ndarray | None]:
    """Pool worker: compute one alpha against the forked-in (COW) panel."""
    try:
        values = _alpha_value(_WK_DATA, number, _WK_ADV20, _WK_DELTA)
    except ValueError:
        return number, None
    return number, values.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)


def _compute_factor_arrays_parallel(
    data: pd.DataFrame,
    adv20: pd.Series,
    delta_close_1: pd.Series,
    selected: list[int],
    workers: int,
) -> dict[int, np.ndarray] | None:
    """Factor-level parallelism via a forked pool; ``None`` if fork unavailable."""
    import multiprocessing as mp

    try:
        ctx = mp.get_context("fork")
    except ValueError:  # pragma: no cover - non-POSIX platforms
        return None

    global _WK_DATA, _WK_ADV20, _WK_DELTA
    # Populate module globals BEFORE the pool forks so children inherit the panel
    # via copy-on-write instead of pickling it across the process boundary.
    _WK_DATA, _WK_ADV20, _WK_DELTA = data, adv20, delta_close_1
    collected: dict[int, np.ndarray] = {}
    try:
        with ctx.Pool(processes=min(workers, len(selected))) as pool:
            for number, arr in pool.imap_unordered(_factor_worker, selected, chunksize=1):
                if arr is not None:
                    collected[number] = arr
    finally:
        _WK_DATA = _WK_ADV20 = _WK_DELTA = None
    # Reassemble in the canonical ``selected`` order for deterministic output.
    return {number: collected[number] for number in selected if number in collected}


def _prepare_alpha_context(
    frame: pd.DataFrame, *, close_for_missing_average_price: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """One-shot setup shared across every selected alpha factor."""
    data = _base(frame, close_for_missing_average_price=close_for_missing_average_price)
    _symbol_blocks(data)  # memoize block bounds once (inherited by forked workers)
    adv20 = _mean(data, "volume", 20)
    delta_close_1 = _delta(data, "close", 1)
    return data, adv20, delta_close_1


def _compute_alpha(frame: pd.DataFrame, number: int) -> pd.DataFrame:
    """Single-factor entrypoint kept for backwards-compatibility (per-factor public API)."""
    data, adv20, delta_close_1 = _prepare_alpha_context(frame)
    values = _alpha_value(data, number, adv20, delta_close_1)
    return _format(data, f"alpha{number:03d}", values.replace([np.inf, -np.inf], np.nan))


def _alpha_value(
    data: pd.DataFrame,
    number: int,
    adv20: pd.Series,
    delta_close_1: pd.Series,
) -> pd.Series:
    """Compute one alpha factor's value series against an already-prepared frame."""
    close = data["close"]
    open_ = data["open"]
    high = data["high"]
    low = data["low"]
    volume = data["volume"]
    vwap = data["vwap"]
    returns = data["returns"]

    if number == 1:
        candidate = close.where(returns >= 0.0, _std(data, "returns", 20))
        values = -_rank(data, _argmax(data, candidate.pow(2.0), 5))
    elif number == 2:
        values = -_corr(data, _rank(data, _delta(data, "log_volume", 2)), _rank(data, (close - open_) / open_), 6)
    elif number == 3:
        values = -_corr(data, _rank(data, open_), _rank(data, volume), 10)
    elif number == 4:
        values = -_ts_rank(data, _rank(data, low), 9)
    elif number == 5:
        values = _rank(data, open_ - _mean_series(data, vwap, 10)) * -_rank(data, (close - vwap).abs())
    elif number == 6:
        values = -_corr(data, open_, volume, 10)
    elif number == 7:
        move = _delta(data, "close", 7)
        values = pd.Series(-1.0, index=data.index)
        active = adv20 < volume
        values.loc[active] = -_ts_rank(data, move.abs(), 60).loc[active] * np.sign(move.loc[active])
    elif number == 8:
        product = _sum(data, "open", 5) * _sum_series(data, returns, 5)
        values = -_rank(data, product - _delay_series(data, product, 10))
    elif number == 9:
        values = delta_close_1.copy()
        values.loc[_min_series(data, delta_close_1, 5) <= 0.0] = -delta_close_1
        values.loc[_max_series(data, delta_close_1, 5) < 0.0] = delta_close_1
    elif number == 10:
        raw = delta_close_1.copy()
        raw.loc[_min_series(data, delta_close_1, 4) <= 0.0] = -delta_close_1
        raw.loc[_max_series(data, delta_close_1, 4) < 0.0] = delta_close_1
        values = _rank(data, raw)
    elif number == 11:
        values = (_rank(data, _max_series(data, vwap - close, 3)) + _rank(data, _min_series(data, vwap - close, 3))) * _rank(data, _delta(data, "volume", 3))
    elif number == 12:
        values = -np.sign(_delta(data, "volume", 1)) * delta_close_1
    elif number == 13:
        values = -_rank(data, _cov(data, _rank(data, close), _rank(data, volume), 5))
    elif number == 14:
        values = -_rank(data, _delta_series(data, returns, 3)) * _corr(data, open_, volume, 10)
    elif number == 15:
        values = -_sum_series(data, _rank(data, _corr(data, _rank(data, high), _rank(data, volume), 3)), 3)
    elif number == 16:
        values = -_rank(data, _cov(data, _rank(data, high), _rank(data, volume), 5))
    elif number == 17:
        values = -_rank(data, _ts_rank(data, close, 10)) * _rank(data, _delta_series(data, delta_close_1, 1)) * _rank(data, _ts_rank(data, volume / adv20.replace(0.0, np.nan), 5))
    elif number == 18:
        values = -_rank(data, _std_series(data, (close - open_).abs(), 5) + (close - open_) + _corr(data, close, open_, 10))
    elif number == 19:
        trend = close - _delay(data, "close", 7) + _delta(data, "close", 7)
        values = -np.sign(trend) * (1.0 + _rank(data, _sum_series(data, returns, 60)))
    elif number == 20:
        values = -_rank(data, open_ - _delay(data, "high", 1)) * _rank(data, open_ - _delay(data, "close", 1)) * _rank(data, open_ - _delay(data, "low", 1))
    elif number == 21:
        mean8 = _mean(data, "close", 8)
        std8 = _std(data, "close", 8)
        mean2 = _mean(data, "close", 2)
        values = pd.Series(-1.0, index=data.index)
        values.loc[mean8 + std8 < mean2] = -1.0
        values.loc[mean2 < mean8 - std8] = 1.0
        values.loc[(mean2 >= mean8 - std8) & (mean8 + std8 >= mean2) & (volume / adv20.replace(0.0, np.nan) >= 1.0)] = 1.0
    elif number == 22:
        values = -_delta_series(data, _corr(data, high, volume, 5), 5) * _rank(data, _std(data, "close", 20))
    elif number == 23:
        values = pd.Series(0.0, index=data.index)
        active = _mean(data, "high", 20) < high
        values.loc[active] = -_delta(data, "high", 2).loc[active]
    elif number == 24:
        mean20 = _mean(data, "close", 20)
        trend = _delta_series(data, mean20, 20) / _delay_series(data, close, 20).replace(0.0, np.nan)
        values = -(close - _min(data, "close", 10))
        values.loc[trend <= 0.05] = -_delta(data, "close", 3).loc[trend <= 0.05]
    elif number == 25:
        values = _rank(data, (-returns * adv20 * vwap) * (high - close))
    elif number == 26:
        values = -_max_series(data, _corr(data, _ts_rank(data, volume, 5), _ts_rank(data, high, 5), 5), 3)
    elif number == 27:
        corr = _corr(data, _rank(data, volume), _rank(data, vwap), 6)
        values = pd.Series(1.0, index=data.index)
        values.loc[_rank(data, _mean_series(data, corr, 2)) > 0.5] = -1.0
    elif number == 28:
        raw = _corr(data, adv20, low, 5) + (high + low) / 2.0 - close
        values = _scale(data, raw)
    elif number == 29:
        values = _rank(data, -_delta(data, "close", 5)) * _rank(data, volume / adv20.replace(0.0, np.nan))
    elif number == 30:
        sign_sum = np.sign(delta_close_1) + np.sign(_delay_series(data, delta_close_1, 1)) + np.sign(_delay_series(data, delta_close_1, 2))
        values = ((1.0 - _rank(data, sign_sum)) * _sum(data, "volume", 5)) / _sum(data, "volume", 20).replace(0.0, np.nan)
    elif number == 31:
        # ((rank(rank(rank(decay_linear((-rank(rank(delta(close,10)))),10)))))
        #  + rank((-delta(close,3)))) + sign(scale(correlation(adv20, low, 12)))
        part1 = _rank(data, _rank(data, _rank(data, _decay_linear(data, -_rank(data, _rank(data, _delta(data, "close", 10))), 10))))
        part2 = _rank(data, -_delta(data, "close", 3))
        part3 = np.sign(_scale(data, _corr(data, adv20, low, 12)))
        values = part1 + part2 + part3
    elif number == 32:
        # scale(mean(close,7) - close) + 20 * scale(correlation(vwap, delay(close,5), 230))
        values = _scale(data, _mean(data, "close", 7) - close) + 20.0 * _scale(data, _corr(data, vwap, _delay(data, "close", 5), 230))
    elif number == 33:
        # rank((-1 * ((1 - (open / close))^1)))
        values = _rank(data, -((1.0 - open_ / close.replace(0.0, np.nan))))
    elif number == 34:
        # rank(((1 - rank((std(returns,2) / std(returns,5)))) + (1 - rank(delta(close,1)))))
        ratio = _std_series(data, returns, 2) / _std_series(data, returns, 5).replace(0.0, np.nan)
        values = _rank(data, (1.0 - _rank(data, ratio)) + (1.0 - _rank(data, delta_close_1)))
    elif number == 35:
        # ts_rank(volume,32) * (1 - ts_rank(close + high - low, 16)) * (1 - ts_rank(returns,32))
        values = _ts_rank(data, volume, 32) * (1.0 - _ts_rank(data, close + high - low, 16)) * (1.0 - _ts_rank(data, returns, 32))
    elif number == 36:
        # 2.21*rank(corr(close-open, delay(volume,1),15)) + 0.7*rank(open-close)
        # + 0.73*rank(ts_rank(delay(-returns,6),5)) + rank(abs(corr(vwap,adv20,6)))
        # + 0.6*rank(((mean(close,200)-open)*(close-open)))
        p1 = 2.21 * _rank(data, _corr(data, close - open_, _delay(data, "volume", 1), 15))
        p2 = 0.7 * _rank(data, open_ - close)
        p3 = 0.73 * _rank(data, _ts_rank(data, _delay_series(data, -returns, 6), 5))
        p4 = _rank(data, _corr(data, vwap, adv20, 6).abs())
        p5 = 0.6 * _rank(data, (_mean(data, "close", 200) - open_) * (close - open_))
        values = p1 + p2 + p3 + p4 + p5
    elif number == 37:
        # rank(corr(delay(open-close,1), close, 200)) + rank(open-close)
        gap = open_ - close
        values = _rank(data, _corr(data, _delay_series(data, gap, 1), close, 200)) + _rank(data, gap)
    elif number == 38:
        # -rank(ts_rank(close,10)) * rank(close/open)
        values = -_rank(data, _ts_rank(data, close, 10)) * _rank(data, close / open_.replace(0.0, np.nan))
    elif number == 39:
        # -rank(delta(close,7) * (1 - rank(decay_linear(volume/adv20,9)))) * (1 + rank(sum(returns,250)))
        vol_intensity = volume / adv20.replace(0.0, np.nan)
        inner = _delta(data, "close", 7) * (1.0 - _rank(data, _decay_linear(data, vol_intensity, 9)))
        values = -_rank(data, inner) * (1.0 + _rank(data, _sum_series(data, returns, 250)))
    elif number == 40:
        # -rank(std(high,10)) * corr(high, volume, 10)
        values = -_rank(data, _std(data, "high", 10)) * _corr(data, high, volume, 10)
    elif number == 41:
        # ((high * low)^0.5) - vwap
        values = np.sqrt((high.clip(lower=0.0) * low.clip(lower=0.0))) - vwap
    elif number == 42:
        # rank(vwap - close) / rank(vwap + close)
        denom = _rank(data, vwap + close).replace(0.0, np.nan)
        values = _rank(data, vwap - close) / denom
    elif number == 43:
        # ts_rank(volume/adv20, 20) * ts_rank(-delta(close,7), 8)
        values = _ts_rank(data, volume / adv20.replace(0.0, np.nan), 20) * _ts_rank(data, -_delta(data, "close", 7), 8)
    elif number == 44:
        # -corr(high, rank(volume), 5)
        values = -_corr(data, high, _rank(data, volume), 5)
    elif number == 45:
        # -(rank(mean(delay(close,5),20)) * corr(close, volume, 2)
        #   * rank(corr(sum(close,5), sum(close,20), 2)))
        part1 = _rank(data, _mean_series(data, _delay(data, "close", 5), 20))
        part2 = _corr(data, close, volume, 2)
        part3 = _rank(data, _corr(data, _sum(data, "close", 5), _sum(data, "close", 20), 2))
        values = -(part1 * part2 * part3)
    elif number == 46:
        # ((delay(close,20)-delay(close,10))/10 - (delay(close,10)-close)/10) condition
        slope_far = (_delay(data, "close", 20) - _delay(data, "close", 10)) / 10.0
        slope_near = (_delay(data, "close", 10) - close) / 10.0
        diff = slope_far - slope_near
        values = pd.Series(0.0, index=data.index, dtype=float)
        values.loc[diff > 0.25] = -1.0
        values.loc[diff < 0.0] = 1.0
        mask_mid = (diff <= 0.25) & (diff >= 0.0)
        values.loc[mask_mid] = -(close.loc[mask_mid] - _delay(data, "close", 1).loc[mask_mid])
    elif number == 47:
        # rank(1/close) * volume / adv20 * (high * rank(high - close) / mean(high,5)) - rank(vwap - delay(vwap,5))
        mean_high_5 = _mean(data, "high", 5).replace(0.0, np.nan)
        p1 = _rank(data, 1.0 / close.replace(0.0, np.nan)) * volume / adv20.replace(0.0, np.nan)
        p2 = high * _rank(data, high - close) / mean_high_5
        p3 = _rank(data, vwap - _delay(data, "vwap", 5))
        values = p1 * p2 - p3
    elif number == 49:
        # condition: ((delay(close,20)-delay(close,10))/10 - (delay(close,10)-close)/10) < -0.1
        slope_far = (_delay(data, "close", 20) - _delay(data, "close", 10)) / 10.0
        slope_near = (_delay(data, "close", 10) - close) / 10.0
        diff = slope_far - slope_near
        values = -(close - _delay(data, "close", 1))
        values.loc[diff < -0.1] = 1.0
    elif number == 50:
        # -ts_max(rank(corr(rank(volume), rank(vwap), 5)), 5)
        values = -_max_series(data, _rank(data, _corr(data, _rank(data, volume), _rank(data, vwap), 5)), 5)
    elif number == 51:
        # condition mirror of alpha49 with stricter threshold
        slope_far = (_delay(data, "close", 20) - _delay(data, "close", 10)) / 10.0
        slope_near = (_delay(data, "close", 10) - close) / 10.0
        diff = slope_far - slope_near
        values = -(close - _delay(data, "close", 1))
        values.loc[diff < -0.05] = 1.0
    elif number == 52:
        # (-ts_min(low,5) + delay(ts_min(low,5),5)) * rank((sum(returns,240)-sum(returns,20))/220) * ts_rank(volume,5)
        ts_min_5 = _min(data, "low", 5)
        ret_240 = _sum_series(data, returns, 240)
        ret_20 = _sum_series(data, returns, 20)
        values = (-ts_min_5 + _delay_series(data, ts_min_5, 5)) * _rank(data, (ret_240 - ret_20) / 220.0) * _ts_rank(data, volume, 5)
    elif number == 53:
        # -delta(((close-low)-(high-close))/(close-low), 9)
        denom = (close - low).replace(0.0, np.nan)
        expr = ((close - low) - (high - close)) / denom
        values = -_delta_series(data, expr, 9)
    elif number == 54:
        # -(low - close) * open^5 / ((low - high) * close^5)
        denom = (low - high).replace(0.0, np.nan) * close.pow(5)
        values = -((low - close) * open_.pow(5)) / denom
    elif number == 55:
        # -corr(rank((close - ts_min(low,12)) / (ts_max(high,12) - ts_min(low,12))), rank(volume), 6)
        low_min_12 = _min(data, "low", 12)
        high_max_12 = _max_series(data, high, 12)
        denom = (high_max_12 - low_min_12).replace(0.0, np.nan)
        norm = (close - low_min_12) / denom
        values = -_corr(data, _rank(data, norm), _rank(data, volume), 6)
    elif number == 57:
        # -(close - vwap) / decay_linear(rank(ts_argmax(close,30)), 2)
        denom = _decay_linear(data, _rank(data, _argmax(data, close, 30)), 2).replace(0.0, np.nan)
        values = -(close - vwap) / denom
    elif number == 60:
        # -((2*scale(rank(((close-low)-(high-close))/(high-low) * volume))) - scale(rank(ts_argmax(close,10))))
        hl_range = (high - low).replace(0.0, np.nan)
        money_flow_vol = ((close - low) - (high - close)) / hl_range * volume
        values = -(2.0 * _scale(data, _rank(data, money_flow_vol)) - _scale(data, _rank(data, _argmax(data, close, 10))))
    elif number == 61:
        # rank(vwap - ts_min(vwap,16)) < rank(corr(vwap, adv180, 18))
        adv180 = _mean(data, "volume", 180)
        lhs = _rank(data, vwap - _min_series(data, vwap, 16))
        rhs = _rank(data, _corr(data, vwap, adv180, 18))
        values = (lhs < rhs).astype(float)
    elif number == 62:
        # rank(corr(vwap, sum(adv20,22), 10)) < rank((rank(open)+rank(open)) < (rank((high+low)/2)+rank(high)))
        lhs = _rank(data, _corr(data, vwap, _sum_series(data, adv20, 22), 10))
        rhs_inner = (2.0 * _rank(data, open_) < (_rank(data, (high + low) / 2.0) + _rank(data, high))).astype(float)
        values = -(lhs < _rank(data, rhs_inner)).astype(float)
    elif number == 64:
        # rank(corr(sum((open*0.178)+(low*0.822), 13), sum(adv120, 13), 17)) < rank(delta((high+low)/2*0.178 + vwap*0.822, 4))
        adv120 = _mean(data, "volume", 120)
        lhs = _rank(data, _corr(data, _sum_series(data, open_ * 0.178 + low * 0.822, 13), _sum_series(data, adv120, 13), 17))
        rhs_inner = (high + low) / 2.0 * 0.178 + vwap * 0.822
        rhs = _rank(data, _delta_series(data, rhs_inner, 4))
        values = -(lhs < rhs).astype(float)
    elif number == 65:
        # rank(corr(open*0.0085 + vwap*0.9915, sum(adv60,9), 6)) < rank(open - ts_min(open,14))
        adv60 = _mean(data, "volume", 60)
        lhs = _rank(data, _corr(data, open_ * 0.0085 + vwap * 0.9915, _sum_series(data, adv60, 9), 6))
        rhs = _rank(data, open_ - _min_series(data, open_, 14))
        values = -(lhs < rhs).astype(float)
    elif number == 66:
        # rank(decay_linear(delta(vwap,4),7)) + ts_rank(decay_linear(((low*0.96 - vwap)/(open-(high+low)/2)),11),7)
        denom = (open_ - (high + low) / 2.0).replace(0.0, np.nan)
        expr = (low * 0.96 - vwap) / denom
        values = -(_rank(data, _decay_linear(data, _delta(data, "vwap", 4), 7)) + _ts_rank(data, _decay_linear(data, expr, 11), 7))
    elif number == 68:
        # ts_rank(corr(rank(high), rank(adv15), 9), 14) < rank(delta(close*0.518+low*0.482, 1))
        adv15 = _mean(data, "volume", 15)
        lhs = _ts_rank(data, _corr(data, _rank(data, high), _rank(data, adv15), 9), 14)
        rhs = _rank(data, _delta_series(data, close * 0.518 + low * 0.482, 1))
        values = -(lhs < rhs).astype(float)
    elif number == 70:
        # similar to alpha69 minus IndClass
        values = -_rank(data, _delta(data, "vwap", 1)).pow(_ts_rank(data, _corr(data, close, _mean(data, "volume", 50), 18), 18))
    elif number == 71:
        # max(ts_rank(decay_linear(corr(ts_rank(close,3), ts_rank(adv180,12), 18), 4), 16),
        #     ts_rank(decay_linear(rank((low+open-2*vwap))^2,16),4))
        adv180 = _mean(data, "volume", 180)
        a = _ts_rank(data, _decay_linear(data, _corr(data, _ts_rank(data, close, 3), _ts_rank(data, adv180, 12), 18), 4), 16)
        b = _ts_rank(data, _decay_linear(data, _rank(data, low + open_ - 2.0 * vwap).pow(2.0), 16), 4)
        values = _emax2(a, b)
    elif number == 72:
        # rank(decay_linear(corr((high+low)/2, adv40, 9), 10)) / rank(decay_linear(corr(ts_rank(vwap,4), ts_rank(volume,19), 7), 3))
        adv40 = _mean(data, "volume", 40)
        num = _rank(data, _decay_linear(data, _corr(data, (high + low) / 2.0, adv40, 9), 10))
        den = _rank(data, _decay_linear(data, _corr(data, _ts_rank(data, vwap, 4), _ts_rank(data, volume, 19), 7), 3)).replace(0.0, np.nan)
        values = num / den
    elif number == 73:
        # -max(rank(decay_linear(delta(vwap,5),3)), ts_rank(decay_linear((-delta(open*0.147+low*0.853,2)/(open*0.147+low*0.853)),16),17))
        weighted = open_ * 0.147 + low * 0.853
        a = _rank(data, _decay_linear(data, _delta(data, "vwap", 5), 3))
        ratio_expr = -_delta_series(data, weighted, 2) / weighted.replace(0.0, np.nan)
        b = _ts_rank(data, _decay_linear(data, ratio_expr, 16), 17)
        values = -_emax2(a, b)
    elif number == 74:
        # rank(corr(close, sum(adv30, 37), 15)) < rank(corr(rank(high*0.0261+vwap*0.9739), rank(volume), 11))
        adv30 = _mean(data, "volume", 30)
        lhs = _rank(data, _corr(data, close, _sum_series(data, adv30, 37), 15))
        rhs = _rank(data, _corr(data, _rank(data, high * 0.0261 + vwap * 0.9739), _rank(data, volume), 11))
        values = -(lhs < rhs).astype(float)
    elif number == 75:
        # rank(corr(vwap, volume, 4)) < rank(corr(rank(low), rank(adv50), 12))
        adv50 = _mean(data, "volume", 50)
        lhs = _rank(data, _corr(data, vwap, volume, 4))
        rhs = _rank(data, _corr(data, _rank(data, low), _rank(data, adv50), 12))
        values = (lhs < rhs).astype(float)
    elif number == 77:
        # min(rank(decay_linear((high+low)/2+high-vwap-high,20)), rank(decay_linear(corr((high+low)/2, adv40, 3),6)))
        adv40 = _mean(data, "volume", 40)
        a = _rank(data, _decay_linear(data, (high + low) / 2.0 + high - vwap - high, 20))
        b = _rank(data, _decay_linear(data, _corr(data, (high + low) / 2.0, adv40, 3), 6))
        values = _emin2(a, b)
    elif number == 78:
        # rank(corr(sum(low*0.352+vwap*0.648, 20), sum(adv40,20), 7))^rank(corr(rank(vwap), rank(volume), 6))
        adv40 = _mean(data, "volume", 40)
        base = _rank(data, _corr(data, _sum_series(data, low * 0.352 + vwap * 0.648, 20), _sum_series(data, adv40, 20), 7))
        expo = _rank(data, _corr(data, _rank(data, vwap), _rank(data, volume), 6))
        values = _signedpower(base, 1.0) * np.sign(expo)  # approximation: ranks are positive so power simplifies
    elif number == 81:
        # rank(log(product(rank(rank(corr(vwap, sum(adv10,50), 8))^4),15))) < rank(corr(rank(vwap), rank(volume),5))
        adv10 = _mean(data, "volume", 10)
        inner = _rank(data, _rank(data, _corr(data, vwap, _sum_series(data, adv10, 50), 8)).pow(4))
        lhs = _rank(data, np.log(_product(data, inner, 15).clip(lower=1e-12)))
        rhs = _rank(data, _corr(data, _rank(data, vwap), _rank(data, volume), 5))
        values = -(lhs < rhs).astype(float)
    elif number == 83:
        # rank(delay((high-low)/mean(close,5), 2)) * rank(rank(volume)) / ((high-low)/mean(close,5) / (vwap-close))
        ratio = (high - low) / _mean(data, "close", 5).replace(0.0, np.nan)
        denom = (ratio / (vwap - close).replace(0.0, np.nan)).replace(0.0, np.nan)
        values = _rank(data, _delay_series(data, ratio, 2)) * _rank(data, _rank(data, volume)) / denom
    elif number == 84:
        # signedpower(ts_rank(vwap - ts_max(vwap,15), 21), delta(close,5))
        base_expr = _ts_rank(data, vwap - _max_series(data, vwap, 15), 21)
        exponent = _delta(data, "close", 5)
        # Use signed mixed exponent: |x|^e * sign(x). Clip exponent to a safe range.
        exponent = exponent.clip(-3.0, 3.0)
        arr_base = base_expr.to_numpy(dtype=float)
        arr_exp = exponent.to_numpy(dtype=float)
        values = pd.Series(np.sign(arr_base) * np.power(np.abs(arr_base) + 1e-12, arr_exp), index=data.index)
    elif number == 85:
        # rank(corr(high*0.876+close*0.124, adv30, 10))^rank(corr(ts_rank((high+low)/2,4), ts_rank(volume,10),7))
        adv30 = _mean(data, "volume", 30)
        base_expr = _rank(data, _corr(data, high * 0.876 + close * 0.124, adv30, 10))
        expo = _rank(data, _corr(data, _ts_rank(data, (high + low) / 2.0, 4), _ts_rank(data, volume, 10), 7))
        values = _signedpower(base_expr, 1.0) * np.sign(expo)
    elif number == 86:
        # ts_rank(corr(close, sum(adv20,15), 6),20) < rank((open+close)-(vwap+open))
        lhs = _ts_rank(data, _corr(data, close, _sum_series(data, adv20, 15), 6), 20)
        rhs = _rank(data, (open_ + close) - (vwap + open_))
        values = -(lhs < rhs).astype(float)
    elif number == 88:
        # min(rank(decay_linear((rank(open)+rank(low)-(rank(high)+rank(close))),8)),
        #     ts_rank(decay_linear(corr(ts_rank(close,8), ts_rank(adv60,21),8),7),3))
        adv60 = _mean(data, "volume", 60)
        a = _rank(data, _decay_linear(data, (_rank(data, open_) + _rank(data, low) - _rank(data, high) - _rank(data, close)), 8))
        b = _ts_rank(data, _decay_linear(data, _corr(data, _ts_rank(data, close, 8), _ts_rank(data, adv60, 21), 8), 7), 3)
        values = _emin2(a, b)
    elif number == 92:
        # min(ts_rank(decay_linear((((high+low)/2 + close) < (low + open)),15),19),
        #     ts_rank(decay_linear(corr(rank(low), rank(adv30), 8),7),7))
        adv30 = _mean(data, "volume", 30)
        cond = ((high + low) / 2.0 + close < low + open_).astype(float)
        a = _ts_rank(data, _decay_linear(data, cond, 15), 19)
        b = _ts_rank(data, _decay_linear(data, _corr(data, _rank(data, low), _rank(data, adv30), 8), 7), 7)
        values = _emin2(a, b)
    elif number == 94:
        # -((rank(vwap - ts_min(vwap,12)))^ts_rank(corr(ts_rank(vwap,20), ts_rank(adv60,4),18),3))
        adv60 = _mean(data, "volume", 60)
        base_expr = _rank(data, vwap - _min_series(data, vwap, 12))
        expo = _ts_rank(data, _corr(data, _ts_rank(data, vwap, 20), _ts_rank(data, adv60, 4), 18), 3)
        values = -_signedpower(base_expr, 1.0) * np.sign(expo)
    elif number == 95:
        # rank(open - ts_min(open,12)) < ts_rank(rank(corr(sum((high+low)/2,19), sum(adv40,19),13))^5, 12)
        adv40 = _mean(data, "volume", 40)
        lhs = _rank(data, open_ - _min_series(data, open_, 12))
        inner = _rank(data, _corr(data, _sum_series(data, (high + low) / 2.0, 19), _sum_series(data, adv40, 19), 13)).pow(5)
        rhs = _ts_rank(data, inner, 12)
        values = (lhs < rhs).astype(float)
    elif number == 96:
        # max(ts_rank(decay_linear(corr(rank(vwap), rank(volume),4),4),8),
        #     ts_rank(decay_linear(ts_argmax(corr(ts_rank(close,7), ts_rank(adv60,4),4),13),14),13))
        adv60 = _mean(data, "volume", 60)
        a = _ts_rank(data, _decay_linear(data, _corr(data, _rank(data, vwap), _rank(data, volume), 4), 4), 8)
        inner = _argmax(data, _corr(data, _ts_rank(data, close, 7), _ts_rank(data, adv60, 4), 4), 13)
        b = _ts_rank(data, _decay_linear(data, inner, 14), 13)
        values = -_emax2(a, b)
    elif number == 98:
        # rank(decay_linear(corr(vwap, sum(adv5,26),5),7)) - rank(decay_linear(ts_rank(ts_argmin(corr(rank(open), rank(adv15),21),9),7),8))
        adv5 = _mean(data, "volume", 5)
        adv15 = _mean(data, "volume", 15)
        a = _rank(data, _decay_linear(data, _corr(data, vwap, _sum_series(data, adv5, 26), 5), 7))
        b = _rank(data, _decay_linear(data, _ts_rank(data, _argmin(data, _corr(data, _rank(data, open_), _rank(data, adv15), 21), 9), 7), 8))
        values = a - b
    elif number == 99:
        # rank(corr(sum((high+low)/2,20), sum(adv60,20),9)) < rank(corr(low, volume,6))
        adv60 = _mean(data, "volume", 60)
        lhs = _rank(data, _corr(data, _sum_series(data, (high + low) / 2.0, 20), _sum_series(data, adv60, 20), 9))
        rhs = _rank(data, _corr(data, low, volume, 6))
        values = -(lhs < rhs).astype(float)
    elif number == 101:
        # (close - open) / ((high - low) + 0.001)
        values = (close - open_) / ((high - low) + 0.001)
    elif number in _INDUSTRY_OR_CAP_ALPHAS:
        # Placeholder: needs IndClass or cap. Returns NaN until sector/valuation
        # data is wired into the feature store.
        values = pd.Series(np.nan, index=data.index, dtype=float)
    else:
        raise ValueError(f"Unsupported alpha number: {number}")
    return values


def _base(frame: pd.DataFrame, *, close_for_missing_average_price: bool = False) -> pd.DataFrame:
    data = frame.copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"])
    data = data.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    data["returns"] = data.groupby("symbol", sort=False)["close"].pct_change()
    if close_for_missing_average_price:
        data["vwap"] = (data["amount"] / data["volume"].replace(0.0, np.nan)).fillna(data["close"])
    else:
        data = on_one_scale(data)
        data["vwap"] = data["vwap"].mask(data["volume"] <= 0, data["close"])  # no trade, no average price
    data["log_volume"] = np.log(data["volume"].clip(lower=1.0))
    return data


def _format(data: pd.DataFrame, name: str, values: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": data["trade_date"].to_numpy(),
            "symbol": data["symbol"].to_numpy(),
            "factor_name": name,
            "factor_value": values.to_numpy(dtype=float),
        }
    )


def _register(name: str, func: Callable[[pd.DataFrame], pd.DataFrame], description: str, direction: int = 1) -> None:
    default_registry.add(
        FactorMeta(
            name=name,
            category="alpha101",
            horizon_days=5,
            required_columns=BASE_COLUMNS,
            direction=direction,
            description=description,
            source="WorldQuant Alpha101 daily OHLCV approximation",
        ),
        func,
    )


def _delay(data: pd.DataFrame, column: str, periods: int) -> pd.Series:
    return data.groupby("symbol", sort=False)[column].shift(periods)


def _delay_series(data: pd.DataFrame, series: pd.Series, periods: int) -> pd.Series:
    tmp = pd.Series(series.to_numpy(dtype=float), index=data.index)
    return tmp.groupby(data["symbol"], sort=False).shift(periods)


def _delta(data: pd.DataFrame, column: str, periods: int) -> pd.Series:
    return data[column].astype(float) - _delay(data, column, periods)


def _delta_series(data: pd.DataFrame, series: pd.Series, periods: int) -> pd.Series:
    return series.astype(float) - _delay_series(data, series, periods)


def _mean(data: pd.DataFrame, column: str, window: int) -> pd.Series:
    return data.groupby("symbol", sort=False)[column].rolling(window, min_periods=window).mean().reset_index(level=0, drop=True)


def _mean_series(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    tmp = pd.Series(series.to_numpy(dtype=float), index=data.index)
    return tmp.groupby(data["symbol"], sort=False).rolling(window, min_periods=window).mean().reset_index(level=0, drop=True)


def _std(data: pd.DataFrame, column: str, window: int) -> pd.Series:
    return data.groupby("symbol", sort=False)[column].rolling(window, min_periods=window).std().reset_index(level=0, drop=True)


def _std_series(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    tmp = pd.Series(series.to_numpy(dtype=float), index=data.index)
    return tmp.groupby(data["symbol"], sort=False).rolling(window, min_periods=window).std().reset_index(level=0, drop=True)


def _sum(data: pd.DataFrame, column: str, window: int) -> pd.Series:
    return data.groupby("symbol", sort=False)[column].rolling(window, min_periods=window).sum().reset_index(level=0, drop=True)


def _sum_series(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    tmp = pd.Series(series.to_numpy(dtype=float), index=data.index)
    return tmp.groupby(data["symbol"], sort=False).rolling(window, min_periods=window).sum().reset_index(level=0, drop=True)


def _min(data: pd.DataFrame, column: str, window: int) -> pd.Series:
    return data.groupby("symbol", sort=False)[column].rolling(window, min_periods=window).min().reset_index(level=0, drop=True)


def _min_series(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    tmp = pd.Series(series.to_numpy(dtype=float), index=data.index)
    return tmp.groupby(data["symbol"], sort=False).rolling(window, min_periods=window).min().reset_index(level=0, drop=True)


def _max_series(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    tmp = pd.Series(series.to_numpy(dtype=float), index=data.index)
    return tmp.groupby(data["symbol"], sort=False).rolling(window, min_periods=window).max().reset_index(level=0, drop=True)


def _corr(data: pd.DataFrame, left: pd.Series, right: pd.Series, window: int) -> pd.Series:
    if _REFERENCE_HELPERS:
        return _corr_ref(data, left, right, window)
    return _rolling_pairwise(data, left, right, window, "corr")


def _cov(data: pd.DataFrame, left: pd.Series, right: pd.Series, window: int) -> pd.Series:
    if _REFERENCE_HELPERS:
        return _cov_ref(data, left, right, window)
    return _rolling_pairwise(data, left, right, window, "cov")


def _rolling_pairwise(
    data: pd.DataFrame, left: pd.Series, right: pd.Series, window: int, op: str
) -> pd.Series:
    """Per-symbol rolling pairwise ``corr``/``cov`` over contiguous blocks.

    Same pandas (Cython) reduction as the reference per-group loop — therefore
    numerically identical — but iterating symbol blocks by position into a
    preallocated array, dropping the per-group ``.loc`` label alignment.
    """
    window = int(window)
    l = np.asarray(left, dtype=float)
    r = np.asarray(right, dtype=float)
    out = np.full(l.shape[0], np.nan)
    for start, stop in _symbol_blocks(data):
        if stop - start < window:
            continue
        rs = pd.Series(r[start:stop])
        rolled = pd.Series(l[start:stop]).rolling(window, min_periods=window)
        block = rolled.corr(rs) if op == "corr" else rolled.cov(rs)
        out[start:stop] = block.to_numpy()
    return pd.Series(out, index=data.index)


def _corr_ref(data: pd.DataFrame, left: pd.Series, right: pd.Series, window: int) -> pd.Series:
    values = pd.Series(np.nan, index=data.index, dtype=float)
    left = pd.Series(left.to_numpy(dtype=float), index=data.index)
    right = pd.Series(right.to_numpy(dtype=float), index=data.index)
    for _, group in data.groupby("symbol", sort=False):
        values.loc[group.index] = left.loc[group.index].rolling(window, min_periods=window).corr(right.loc[group.index])
    return values


def _cov_ref(data: pd.DataFrame, left: pd.Series, right: pd.Series, window: int) -> pd.Series:
    values = pd.Series(np.nan, index=data.index, dtype=float)
    left = pd.Series(left.to_numpy(dtype=float), index=data.index)
    right = pd.Series(right.to_numpy(dtype=float), index=data.index)
    for _, group in data.groupby("symbol", sort=False):
        values.loc[group.index] = left.loc[group.index].rolling(window, min_periods=window).cov(right.loc[group.index])
    return values


def _rank(data: pd.DataFrame, series: pd.Series) -> pd.Series:
    tmp = pd.Series(series.to_numpy(dtype=float), index=data.index)
    return tmp.groupby(data["trade_date"], sort=False).rank(method="average", pct=True)


def _ts_rank(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    """Trailing time-series rank of the latest value within ``window`` (in (0, 1]).

    Vectorized equivalent of ``rolling(window).apply(rank(...).iloc[-1] / window)``:
    average-rank of the window's last element = ``less + (equal + 1) / 2`` where
    ``equal`` counts the last element itself. Bit-for-bit identical to the
    reference (integer arithmetic), and mirrors ``expr.TsRank``.

    Note the ``~isfinite`` (not ``~isnan``) window mask: pandas ``rolling`` treats
    ``±inf`` like ``NaN`` for ``min_periods``, so any window containing a
    non-finite value yields NaN. Inputs here can be ``inf`` (e.g. a degenerate
    rolling ``corr``), so matching that is required for parity with the reference.
    """
    if _REFERENCE_HELPERS:
        return _ts_rank_ref(data, series, window)
    window = int(window)
    arr = np.asarray(series, dtype=float)
    out = np.full(arr.shape[0], np.nan)
    if window >= 1:
        for start, stop in _symbol_blocks(data):
            if stop - start < window:
                continue
            views = sliding_window_view(arr[start:stop], window)
            last = views[:, -1]
            with np.errstate(invalid="ignore"):
                less = (views < last[:, None]).sum(axis=1)
                equal = (views == last[:, None]).sum(axis=1)
            ranks = (less + (equal + 1.0) / 2.0) / window
            ranks[~np.isfinite(views).all(axis=1)] = np.nan
            out[start + window - 1 : stop] = ranks
    return pd.Series(out, index=data.index)


def _argmax(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    """1-indexed position of the max within the trailing ``window`` (first max)."""
    if _REFERENCE_HELPERS:
        return _argmax_ref(data, series, window)
    window = int(window)
    arr = np.asarray(series, dtype=float)
    out = np.full(arr.shape[0], np.nan)
    if window >= 1:
        for start, stop in _symbol_blocks(data):
            if stop - start < window:
                continue
            views = sliding_window_view(arr[start:stop], window)
            res = np.argmax(views, axis=1).astype(float) + 1.0
            res[~np.isfinite(views).all(axis=1)] = np.nan
            out[start + window - 1 : stop] = res
    return pd.Series(out, index=data.index)


def _argmin(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    """1-indexed position of the min within the trailing ``window`` (first min)."""
    if _REFERENCE_HELPERS:
        return _argmin_ref(data, series, window)
    window = int(window)
    arr = np.asarray(series, dtype=float)
    out = np.full(arr.shape[0], np.nan)
    if window >= 1:
        for start, stop in _symbol_blocks(data):
            if stop - start < window:
                continue
            views = sliding_window_view(arr[start:stop], window)
            res = np.argmin(views, axis=1).astype(float) + 1.0
            res[~np.isfinite(views).all(axis=1)] = np.nan
            out[start + window - 1 : stop] = res
    return pd.Series(out, index=data.index)


def _scale(data: pd.DataFrame, series: pd.Series) -> pd.Series:
    tmp = pd.Series(series.to_numpy(dtype=float), index=data.index)
    denom = tmp.abs().groupby(data["trade_date"], sort=False).transform("sum").replace(0.0, np.nan)
    return tmp / denom


def _decay_linear(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    """Linear-weighted moving average: weights = [1, 2, ..., window] / sum.

    Unlike the other rolling helpers this keeps a per-window ``np.dot`` rather
    than a batched ``views @ weights``: a batched dot (BLAS ``dgemv``) differs
    from the reference's per-window dot (BLAS ``ddot``) at ~1e-14, and ~12 alphas
    feed ``decay_linear`` into a ``rank``/``ts_rank`` where that ULP difference
    flips discrete ranks (observed: alpha071 off by 0.125). Looping ``np.dot``
    over the (vectorized) symbol blocks is still meaningfully faster than the
    reference ``rolling().apply`` while remaining bit-for-bit identical; the
    overall win comes from ``ts_rank`` and factor-level ``workers`` parallelism.
    """
    if _REFERENCE_HELPERS:
        return _decay_linear_ref(data, series, window)
    window = int(window)
    if window < 1:
        return pd.Series(np.nan, index=data.index, dtype=float)
    weights = np.arange(1, window + 1, dtype=float)
    weights = weights / weights.sum()
    arr = np.asarray(series, dtype=float)
    out = np.full(arr.shape[0], np.nan)
    for start, stop in _symbol_blocks(data):
        if stop - start < window:
            continue
        views = sliding_window_view(arr[start:stop], window)
        res = np.full(views.shape[0], np.nan)
        # pandas rolling treats ±inf like NaN; only fully-finite windows compute.
        for i in np.flatnonzero(np.isfinite(views).all(axis=1)):
            res[i] = np.dot(views[i], weights)
        out[start + window - 1 : stop] = res
    return pd.Series(out, index=data.index)


def _signedpower(series: pd.Series, exponent: float) -> pd.Series:
    arr = series.to_numpy(dtype=float)
    return pd.Series(np.sign(arr) * np.power(np.abs(arr), exponent), index=series.index)


def _product(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    """Rolling product over the trailing ``window`` per symbol."""
    if _REFERENCE_HELPERS:
        return _product_ref(data, series, window)
    window = int(window)
    arr = np.asarray(series, dtype=float)
    out = np.full(arr.shape[0], np.nan)
    if window >= 1:
        for start, stop in _symbol_blocks(data):
            if stop - start < window:
                continue
            views = sliding_window_view(arr[start:stop], window)
            res = np.prod(views, axis=1)
            res[~np.isfinite(views).all(axis=1)] = np.nan
            out[start + window - 1 : stop] = res
    return pd.Series(out, index=data.index)


# --- reference (pandas rolling.apply) implementations, kept for the in-process
# --- equivalence test (set ``_REFERENCE_HELPERS = True``). Not used in prod.
def _ts_rank_ref(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    values = pd.Series(np.nan, index=data.index, dtype=float)
    tmp = pd.Series(series.to_numpy(dtype=float), index=data.index)
    for _, group in data.groupby("symbol", sort=False):
        values.loc[group.index] = tmp.loc[group.index].rolling(window, min_periods=window).apply(
            lambda x: pd.Series(x).rank(method="average").iloc[-1] / len(x),
            raw=True,
        )
    return values


def _argmax_ref(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    values = pd.Series(np.nan, index=data.index, dtype=float)
    tmp = pd.Series(series.to_numpy(dtype=float), index=data.index)
    for _, group in data.groupby("symbol", sort=False):
        values.loc[group.index] = tmp.loc[group.index].rolling(window, min_periods=window).apply(
            lambda x: float(np.argmax(x) + 1),
            raw=True,
        )
    return values


def _argmin_ref(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    values = pd.Series(np.nan, index=data.index, dtype=float)
    tmp = pd.Series(series.to_numpy(dtype=float), index=data.index)
    for _, group in data.groupby("symbol", sort=False):
        values.loc[group.index] = tmp.loc[group.index].rolling(window, min_periods=window).apply(
            lambda x: float(np.argmin(x) + 1),
            raw=True,
        )
    return values


def _decay_linear_ref(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    if window < 1:
        return pd.Series(np.nan, index=data.index, dtype=float)
    weights = np.arange(1, window + 1, dtype=float)
    weights = weights / weights.sum()
    values = pd.Series(np.nan, index=data.index, dtype=float)
    tmp = pd.Series(series.to_numpy(dtype=float), index=data.index)
    for _, group in data.groupby("symbol", sort=False):
        values.loc[group.index] = tmp.loc[group.index].rolling(window, min_periods=window).apply(
            lambda x: float(np.dot(x, weights)),
            raw=True,
        )
    return values


def _product_ref(data: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    values = pd.Series(np.nan, index=data.index, dtype=float)
    tmp = pd.Series(series.to_numpy(dtype=float), index=data.index)
    for _, group in data.groupby("symbol", sort=False):
        values.loc[group.index] = tmp.loc[group.index].rolling(window, min_periods=window).apply(
            lambda x: float(np.prod(x)),
            raw=True,
        )
    return values


def _emin2(left: pd.Series, right: pd.Series) -> pd.Series:
    """Element-wise minimum of two aligned Series."""
    return pd.Series(np.minimum(left.to_numpy(dtype=float), right.to_numpy(dtype=float)), index=left.index)


def _emax2(left: pd.Series, right: pd.Series) -> pd.Series:
    """Element-wise maximum of two aligned Series."""
    return pd.Series(np.maximum(left.to_numpy(dtype=float), right.to_numpy(dtype=float)), index=left.index)


# Alphas listed in the WorldQuant paper that require IndClass/cap (industry
# neutralization or market-cap-weighted ops) — we register them as placeholders
# returning NaN until sector_map + valuation are wired into the feature lake.
_INDUSTRY_OR_CAP_ALPHAS: tuple[int, ...] = (
    48, 56, 58, 59, 63, 67, 69, 76, 79, 80, 82, 87, 89, 90, 91, 93, 97, 100,
)


for _idx, _func, _desc in [
    (1, alpha001, "Minus the rank of how recent the highest up-day close of the last 5 days is (on down days volatility replaces the close)."),
    (2, alpha002, "Minus the 6-day correlation between the rank of the 2-day change in volume and the rank of the day's gain from open to close."),
    (3, alpha003, "Minus the 10-day correlation between the ranks of open and volume."),
    (4, alpha004, "Minus the position of the low's daily rank within its last 9 days."),
    (5, alpha005, "Minus the rank of the open minus the 10-day mean VWAP, times the rank of the distance between close and VWAP."),
    (6, alpha006, "Minus the 10-day correlation between open and volume."),
    (7, alpha007, "When volume is above its 20-day mean: minus the sign of the 7-day price change, times the position of its size within 60 days. Otherwise −1."),
    (8, alpha008, "Minus the rank of the 10-day change in the 5-day sum of opens times the 5-day return."),
    (9, alpha009, "The day's price change if all of the last 5 days rose or all fell, otherwise minus that change."),
    (10, alpha010, "As alpha009 over 4 days instead of 5, then ranked."),
    (11, alpha011, "Ranks of the 3-day maximum and minimum of VWAP minus close, added, times the rank of the 3-day change in volume."),
    (12, alpha012, "Minus the day's price change when volume rose, the change itself when volume fell."),
    (13, alpha013, "Minus the rank of the 5-day covariance between the ranks of close and volume."),
    (14, alpha014, "Minus the rank of the 3-day change in the daily return, times the 10-day correlation between open and volume."),
    (15, alpha015, "Minus the 3-day sum of the rank of the 3-day correlation between the ranks of high and volume."),
    (16, alpha016, "Minus the rank of the 5-day covariance between the ranks of high and volume."),
    (17, alpha017, "Minus the product of three ranks: the close's position within 10 days, the increase of the price change over the day before, and the position of relative volume within 5 days."),
    (18, alpha018, "Minus the rank of a sum: the 5-day variability of the gap between open and close, close minus open, and the 10-day correlation between close and open."),
    (19, alpha019, "Minus the sign of the 7-day price change, times one plus the rank of the 60-day return."),
    (20, alpha020, "Minus the product of three ranks: the open minus the previous day's high, close and low."),
    (21, alpha021, "−1 when the 2-day mean close is more than one standard deviation above the 8-day mean, 1 when it is more than one below; in between, 1 if volume is at least its 20-day mean, otherwise −1."),
    (22, alpha022, "Minus the 5-day change in the 5-day correlation between high and volume, times the rank of the close's 20-day standard deviation."),
    (23, alpha023, "Minus the 2-day change of the high when the high is above its 20-day mean, otherwise 0."),
    (24, alpha024, "Minus the 3-day price change when the 20-day mean close has risen at most 5% in 20 days, otherwise the 10-day lowest close minus the close."),
    (25, alpha025, "Rank of the day's loss times 20-day mean volume, VWAP and the fall from the high to the close."),
    (26, alpha026, "Minus the 3-day maximum of the 5-day correlation between the 5-day positions of volume and high."),
    (27, alpha027, "−1 when the 6-day correlation between the ranks of volume and VWAP (2-day mean) is higher than for half of the stocks, otherwise 1."),
    (28, alpha028, "5-day correlation between 20-day mean volume and the low, plus the day's midpoint minus the close, divided by the sum of absolute values over all stocks."),
    (29, alpha029, "Rank of the negative 5-day price change, times the rank of volume over its 20-day mean."),
    (30, alpha030, "One minus the rank of up days minus down days in the last 3, times the share of the last 5 days in 20-day volume."),
]:
    _register(f"alpha{_idx:03d}", _func, _desc)


# WorldQuant Alpha101 31..101. Each entry is (number, short description).
# Alphas requiring IndClass / market cap are registered as placeholders that
# return NaN; their numbers live in _INDUSTRY_OR_CAP_ALPHAS so the dispatch
# above can short-circuit them.
_ALPHA_DESCRIPTIONS_31_101: dict[int, str] = {
    31: "Rank of the negative rank of the 10-day price change (weighted over 10 days), plus the rank of the negative 3-day price change, plus the sign of the 12-day correlation between 20-day mean volume and the low.",
    32: "7-day mean close minus the close, plus 20 times the 230-day correlation between VWAP and the close of 5 days before; each is first divided by the sum of absolute values over all stocks.",
    33: "Rank of open over close minus one: the more a stock fell during the day, the higher.",
    34: "One minus the rank of 2-day over 5-day volatility, plus one minus the rank of the day's price change, ranked again.",
    35: "Volume's position within 32 days, times one minus the 16-day position of the close plus the day's range, times one minus the 32-day position of the day's return.",
    36: "Weighted sum of five ranks: the 15-day correlation of the open-to-close move with the previous day's volume (largest weight); open minus close; the 5-day position of the loss of 6 days ago; the size of the 6-day correlation between VWAP and 20-day mean volume; and the 200-day mean close minus the open, times the open-to-close move.",
    37: "Rank of the 200-day correlation between the previous day's open minus close and the close, plus the rank of today's open minus close.",
    38: "Minus the rank of the close's position within 10 days, times the rank of close over open.",
    39: "Minus the rank of the 7-day price change (reduced where the last 9 days had high volume), times one plus the rank of the 250-day return.",
    40: "Minus the rank of the high's 10-day standard deviation, times the 10-day correlation between high and volume.",
    41: "Geometric mean of high and low minus VWAP.",
    42: "Rank of VWAP minus close, divided by the rank of VWAP plus close.",
    43: "Relative volume's position within 20 days, times the 8-day position of the negative 7-day price change.",
    44: "Minus the 5-day correlation between the high and the rank of volume.",
    45: "Minus the product of three terms: the rank of the 20-day mean close of 5 days ago, the 2-day correlation between close and volume, and the rank of the 2-day correlation between the 5-day and 20-day sums of the close.",
    46: "Average daily price change of the last 10 days minus that of the 10 days before: 1 when below zero, −1 when above CNY 0.25, otherwise minus the day's price change.",
    47: "Rank of one over the close × volume over its 20-day mean × rank of the fall from the high to the close × the high over its 5-day mean, minus the rank of the 5-day change in VWAP.",
    48: "[placeholder] IndClass/subindustry-neutralized momentum.",
    49: "1 when the average daily price change of the last 10 days is more than CNY 0.10 below that of the 10 days before, otherwise minus the day's price change.",
    50: "Minus the 5-day maximum of the rank of the 5-day correlation between the ranks of volume and VWAP.",
    51: "As alpha049 with a threshold of CNY 0.05.",
    52: "Minus the 5-day change of the 5-day low, times the rank of the return from 240 to 20 days ago, times volume's position within 5 days.",
    53: "Minus the 9-day change of where the close stands in the day's range: (close − low) − (high − close), over close − low.",
    54: "Minus the close's position in the day's range, times open over close to the fifth power.",
    55: "Minus the 6-day correlation between the ranks of the close's position in its 12-day range and of volume.",
    56: "[placeholder] cap-weighted return ratio.",
    57: "VWAP minus close, divided by the rank of how recent the 30-day highest close is (weighted over 2 days).",
    58: "[placeholder] IndClass-neutralized VWAP-volume relationship.",
    59: "[placeholder] IndClass-neutralized weighted VWAP.",
    60: "−2 times the rank of volume weighted by where the close stands in the day's range, plus the rank of how recent the 10-day highest close is; each is first divided by its sum over all stocks.",
    61: "1 when the rank of VWAP's height above its 16-day low is below the rank of the 18-day correlation between VWAP and 180-day mean volume, otherwise 0.",
    62: "−1 when the rank of the 10-day correlation between VWAP and 20-day mean volume (summed over 22 days) is below the rank of a yes/no term, otherwise 0. The term: the open's rank is below the average of the midpoint's and the high's.",
    63: "[placeholder] IndClass-neutralized close-decay term.",
    64: "−1 when the rank of the 17-day correlation between a weighted open/low price and 120-day mean volume (both summed over 13 days) is below the rank of the 4-day change of a weighted midpoint/VWAP price, otherwise 0.",
    65: "−1 when the rank of the 6-day correlation between VWAP (with about 1% of the open) and 60-day mean volume (summed over 9 days) is below the rank of the open's height above its 14-day low, otherwise 0.",
    66: "Minus the sum of two terms: the rank of VWAP's 4-day change (weighted over 7 days); and 0.96 times the low minus VWAP, divided by the open minus the day's midpoint (weighted over 11 days), as a position within 7 days.",
    67: "[placeholder] IndClass sector/subindustry-neutralized variant.",
    68: "−1 when the 9-day correlation between the ranks of high and 15-day mean volume, as a position within 14 days, is below the rank of the day's change of a weighted close/low price, otherwise 0.",
    69: "[placeholder] IndClass-neutralized VWAP delta time-rank.",
    70: "Minus the rank of the day's change in VWAP, raised to the power of the 18-day position of the 18-day correlation between close and 50-day mean volume.",
    71: "The larger of two positions: the 18-day correlation between the recent positions of close and 180-day mean volume (weighted over 4 days) within 16 days; and the squared rank of low plus open minus twice VWAP (weighted over 16 days) within 4 days.",
    72: "Rank of the 9-day correlation between the day's midpoint and 40-day mean volume (weighted over 10 days), divided by the rank of the 7-day correlation between the recent positions of VWAP and volume (weighted over 3 days).",
    73: "Minus the larger of two terms: the rank of VWAP's 5-day change (weighted over 3 days); and the 2-day fall of a weighted open/low price (weighted over 16 days), as a position within 17 days.",
    74: "−1 when the rank of the 15-day correlation between close and 30-day mean volume (summed over 37 days) is below the rank of the 11-day correlation between the ranks of VWAP (with about 3% of the high) and volume, otherwise 0.",
    75: "1 when the rank of the 4-day correlation between VWAP and volume is below the rank of the 12-day correlation between the ranks of the low and 50-day mean volume, otherwise 0.",
    76: "[placeholder] IndClass-neutralized vwap decay block.",
    77: "The smaller of two ranks: the day's midpoint minus VWAP (weighted over 20 days); and the 3-day correlation between the midpoint and 40-day mean volume (weighted over 6 days).",
    78: "Rank of the 7-day correlation between a weighted low/VWAP price and 40-day mean volume (both summed over 20 days). The power of the original formula has no effect in this code.",
    79: "[placeholder] IndClass-neutralized close delta.",
    80: "[placeholder] IndClass-neutralized close delta.",
    81: "−1 when the rank of the 8-day correlation between VWAP and 10-day mean volume (summed over 50 days), multiplied over 15 days and ranked again, is below the rank of the 5-day correlation between the ranks of VWAP and volume, otherwise 0.",
    82: "[placeholder] IndClass-neutralized open delta with decay.",
    83: "Rank of the range of 2 days ago × rank of volume × (VWAP minus close) ÷ the day's range; both ranges are over the 5-day mean close.",
    84: "The 21-day position of VWAP minus its 15-day high, raised to the power of the 5-day price change (limited to ±3).",
    85: "Rank of the 10-day correlation between a weighted high/close price and 30-day mean volume. The power of the original formula has no effect in this code.",
    86: "−1 when the 6-day correlation between close and 20-day mean volume (summed over 15 days), as a position within 20 days, is below the rank of close minus VWAP, otherwise 0.",
    87: "[placeholder] IndClass-neutralized close delta.",
    88: "The smaller of two terms: the ranks of open and low minus those of high and close (weighted over 8 days), ranked again; and the 8-day correlation between the recent positions of close and 60-day mean volume (weighted over 7 days), as a position within 3 days.",
    89: "[placeholder] IndClass-neutralized low-vwap decay block.",
    90: "[placeholder] IndClass-neutralized rank-close-volume block.",
    91: "[placeholder] IndClass-neutralized close-decay liquidity gating.",
    92: "The smaller of two positions: how often the fall from open to close exceeded half the day's range (weighted over 15 days) within 19 days; and the 8-day correlation between the ranks of the low and 30-day mean volume (weighted over 7 days) within 7 days.",
    93: "[placeholder] IndClass-neutralized vwap-close-decay block.",
    94: "Minus the rank of VWAP's height above its 12-day low. The power of the original formula has no effect in this code.",
    95: "1 when the rank of the open's height above its 12-day low is below the 12-day position of the rank of the 13-day correlation between the day's midpoint and 40-day mean volume (both summed over 19 days), otherwise 0.",
    96: "Minus the larger of two positions: the 4-day correlation between the ranks of VWAP and volume (weighted over 4 days) within 8 days; and how recently the 4-day correlation between the recent positions of close and 60-day mean volume was at its 13-day high (weighted over 14 days) within 13 days. That correlation is often undefined, so hardly any stock has a value.",
    97: "[placeholder] IndClass-neutralized low-vwap decay block.",
    98: "Rank of the 5-day correlation between VWAP and 5-day mean volume summed over 26 days (weighted over 7 days), minus the rank of how recently the 21-day correlation between the ranks of open and 15-day mean volume was at its 9-day low (as a position within 7 days, weighted over 8 days).",
    99: "−1 when the rank of the 9-day correlation between the day's midpoint and 60-day mean volume (both summed over 20 days) is below the rank of the 6-day correlation between low and volume, otherwise 0.",
    100: "[placeholder] IndClass-neutralized money-flow block.",
    101: "Close minus open, divided by the day's range.",
}

for _idx, _desc in _ALPHA_DESCRIPTIONS_31_101.items():
    _register(f"alpha{_idx:03d}", globals()[f"alpha{_idx:03d}"], _desc)
del _idx, _desc
