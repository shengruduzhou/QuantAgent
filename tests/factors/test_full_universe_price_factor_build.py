"""The certified panel's price-factor build must stay batch-free and aligned.

Round 23. The certified full-universe panel carried fifteen features and zero
Alpha101 / GTJA-191 columns, which is why the workstation read as a
technical-analysis system. `scripts/build_full_universe_price_factors.py`
closes the half of that gap which is not blocked by data.

Two computation rules are load-bearing, and both encode measured defects rather
than theory:

* **No symbol batching.** Alpha101 is full of cross-sectional `rank` operators,
  so a symbol subset makes every rank subset-local. That silently corrupted 22
  alpha columns across a whole sleeve when a `--batch-symbols 300` flag existed,
  and the columns looked normal afterwards.
* **No history truncation.** The longest lookback here is 250 sessions.
  Measured at 145d against 390d of warmup, 58 of 101 alphas differed by more
  than 1e-9 and alpha072 differed by 396.8 -- with no error raised.

The artifacts live under `runtime/` and are gitignored, so the artifact-level
assertions skip when they are absent rather than failing a clean checkout.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.factors.price_inputs import READS_VOLUME
from scripts import build_full_universe_price_factors as build

SCRIPT = Path("scripts/build_full_universe_price_factors.py")
GOLD = Path("runtime/data/gold/full_universe")
MANIFESTS = Path("runtime/data/gold/manifests")


def test_build_script_exists() -> None:
    assert SCRIPT.exists()


def test_script_refuses_to_offer_a_production_symbol_batch() -> None:
    """A symbol-batching flag is the exact shape of the v8.8 rank corruption."""
    source = SCRIPT.read_text(encoding="utf-8")
    # Look for a registered FLAG, not any mention: the module docstring cites
    # `--batch-symbols 300` by name when explaining the defect it must avoid,
    # and losing that explanation would be worse than the naive check is worth.
    assert 'add_argument("--batch-symbols"' not in source
    assert "add_argument('--batch-symbols'" not in source
    # The one subsetting option that exists is explicitly labelled a probe and
    # writes to a separate filename, so its output cannot be mistaken for the
    # production artifact.
    assert "--symbol-limit" in source
    assert "_probe" in source
    assert "SCALE PROBE ONLY" in source


def test_script_documents_both_computation_rules() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert "Never batch by symbol" in source
    assert "Never truncate per-symbol history" in source


@pytest.mark.parametrize("family,expected_total", [("alpha101", 101), ("gtja191", 64)])
def test_manifest_records_usable_count_and_lookahead_result(family, expected_total) -> None:
    path = MANIFESTS / f"full_universe_factors_{family}.json"
    if not path.exists():
        pytest.skip(f"{path} not built in this checkout")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    extra = manifest["extra"]

    assert manifest["row_count"] == 10_917_401
    assert manifest["column_count"] == expected_total + 2  # + symbol, trade_date
    assert extra["adjustment_basis"].startswith("hfq")
    assert extra["lookahead_check"].startswith("PASS")
    # Usable count must exclude the structurally-NaN placeholders rather than
    # advertising the raw column count as available signal.
    assert extra["usable_factor_count"] == expected_total - len(extra["all_nan_columns"])


def test_all_nan_columns_are_explained_not_merely_listed() -> None:
    """A column that is always NaN must say why, or it reads as a broken factor."""
    path = MANIFESTS / "full_universe_factors_alpha101.json"
    if not path.exists():
        pytest.skip("alpha101 manifest not built in this checkout")
    extra = json.loads(path.read_text(encoding="utf-8"))["extra"]

    assert extra["all_nan_columns"], "alpha101 ships IndClass/cap placeholders"
    assert extra["all_nan_reason"], "an always-NaN column without a reason is a bug report"
    assert "IndClass" in extra["all_nan_reason"]


def test_factor_artifacts_align_row_for_row_with_the_panel() -> None:
    panel = GOLD / "dataset.parquet"
    if not panel.exists():
        pytest.skip("certified panel not present in this checkout")
    pq = pytest.importorskip("pyarrow.parquet")

    expected = pq.ParquetFile(panel).metadata.num_rows
    for family in ("alpha101", "gtja191"):
        artifact = GOLD / f"factors_{family}.parquet"
        if not artifact.exists():
            pytest.skip(f"{artifact} not built in this checkout")
        assert pq.ParquetFile(artifact).metadata.num_rows == expected, (
            f"{family} row count diverged from the panel it must join to"
        )


# ---- the average price (ENG_PANEL33) ----------------------------------------
@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2023-01-02", periods=320)
    frames = []
    for i in range(12):
        close = (5 + i) * np.cumprod(1 + rng.normal(0, 0.02, len(days)))
        high, low = close * (1 + rng.uniform(0, 0.02, len(days))), close * (1 - rng.uniform(0, 0.02, len(days)))
        volume = rng.uniform(1e5, 1e6, len(days))
        factor = 1.0 + i + np.arange(len(days)) // 21  # one step a month
        if i == 0:  # as traded, its mean volume rises every day: alpha094 then has no value
            volume = 0.9e6 + volume / 5
        average = low + (high - low) * rng.uniform(0, 1, len(days))
        frames.append(pd.DataFrame({
            "symbol": f"60{i:04d}.SH", "trade_date": days, "open": low + (high - low) * rng.uniform(0, 1, len(days)),
            "high": high, "low": low, "close": close,
            # prices are adjusted, shares and amount are as traded
            "volume": volume * factor, "amount": average * volume,
            "adjusted_vwap": average, "adjusted_volume": volume}))
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("family", ["alpha101", "gtja191"])
@pytest.mark.parametrize("column,named", [("adjusted_vwap", build.READS_AVERAGE_PRICE), ("adjusted_volume", build.READS_VOLUME)])
def test_exactly_the_named_factors_read_average_price_and_volume(panel, family, column, named):
    compute, names = build.FAMILIES[family]
    right = compute(panel, names=list(names), wide=True)
    traded_scale = compute(panel.drop(columns=column), names=list(names), wide=True)
    changed = [n for n in names if not right[n].equals(traded_scale[n])]
    assert changed == list(named[family])


def _cicc(library, frame):
    """Every factor of the library under its name in the registry."""
    from quantagent.factors import cicc_ashare80, cicc_high_freq

    if library == "cicc_ashare80":
        rows = cicc_ashare80.compute_cicc_ashare80_factors(frame)
    else:
        rows = cicc_high_freq.compute_cicc_high_freq_factors(frame).factors.assign(factor_name=lambda f: "cicc_" + f["factor_name"])
    return {name: each.sort_values(["symbol", "trade_date"])["factor_value"].reset_index(drop=True) for name, each in rows.groupby("factor_name")}


CICC = ("cicc_ashare80", "cicc_high_freq")


def _changed(one, other):
    assert set(one) == set(other)
    return {name for name in one if not one[name].equals(other[name])}


@pytest.mark.parametrize("library", CICC)
@pytest.mark.parametrize("column,named", [("adjusted_vwap", build.READS_AVERAGE_PRICE), ("adjusted_volume", build.READS_VOLUME)])
def test_exactly_the_named_cicc_factors_read_average_price_and_volume(panel, library, column, named):
    from quantagent.factors.registry import default_registry

    right = _cicc(library, panel)
    assert set(right) == {name for name, meta in default_registry.metas().items() if meta.category == library}
    assert _changed(right, _cicc(library, panel.drop(columns=column))) == set(named[library])


@pytest.mark.parametrize("library", CICC)
@pytest.mark.parametrize("step", [2.0, 1.03], ids=["share_issue", "cash_dividend"])
def test_an_ex_day_on_which_nothing_happened_to_the_real_price_moves_no_cicc_factor(panel, library, step):
    """From the ex-day on the traded price is 1/step of the adjusted one and the same money buys ``step`` times the shares."""
    quiet = panel.assign(adjustment_method="hfq", adjust_factor=1.0, volume=panel["adjusted_volume"])
    factor = np.where(panel["trade_date"] >= panel["trade_date"].unique()[200], step, 1.0)
    event = quiet.assign(adjust_factor=factor, volume=quiet["volume"] * factor)
    assert _changed(_cicc(library, quiet), _cicc(library, event)) == set()


@pytest.mark.parametrize("library", CICC)
def test_on_traded_prices_the_cicc_libraries_read_amount_over_volume(panel, library):
    traded = panel.drop(columns=["adjusted_vwap", "adjusted_volume"]).head(320).copy()
    traded.loc[5, ["volume", "amount"]] = 0.0  # no trade: the close
    traded.loc[9, "amount"] = np.nan  # no turnover published: unknown
    traded.loc[11, "volume"] = np.nan  # no volume published: unknown, not "no trade"
    average = traded["amount"] / traded["volume"].replace(0.0, np.nan)
    average[5] = traded.loc[5, "close"]
    name = {"cicc_ashare80": "cicc_mmt_vwap_gap", "cicc_high_freq": "cicc_last_30min_return"}[library]
    got = _cicc(library, traded.assign(adjustment_method="none"))
    pd.testing.assert_series_equal(got[name], traded["close"] / average - 1.0, check_names=False)
    assert got[name][5] == 0.0 and np.isnan(got[name][9]) and np.isnan(got[name][11])
    assert _changed(got, _cicc(library, traded.assign(adjusted_vwap=average, adjusted_volume=traded["volume"]))) == set()


def test_the_volume_shares_of_up_down_high_and_low_days_have_values(panel):
    from quantagent.factors.cicc_ashare80 import compute_cicc_ashare80_factors

    one = panel.head(60).copy()  # one stock
    one.loc[50, "close"] = one.loc[49, "close"]  # a day that went neither up nor down
    ret = one["close"] / one["close"].shift(1) - 1.0
    against_mean = ret - ret.rolling(20).mean()
    cases = {  # name: (the days counted, the first row with a value)
        "cicc_crowd_up_volume_ratio_20d": (ret > 0, 20), "cicc_crowd_down_volume_ratio_20d": (ret < 0, 20),
        "cicc_trade_high_return_volume_20d": (against_mean > 0, 39), "cicc_trade_low_return_volume_20d": (against_mean < 0, 39),
    }
    got = compute_cicc_ashare80_factors(one, names=list(cases), wide=True)
    volume = one["adjusted_volume"].to_numpy()
    for name, (counted, first) in cases.items():
        expected = [np.nan if i < first else volume[i - 19:i + 1][counted[i - 19:i + 1]].sum() / volume[i - 19:i + 1].sum() for i in range(60)]
        np.testing.assert_allclose(got[name], expected, rtol=1e-12, err_msg=name)
    # A volume that is not known leaves every window that holds it unknown, whether its day counts or not.
    got = compute_cicc_ashare80_factors(one.assign(adjusted_volume=one["adjusted_volume"].where(one.index != 45)), names=list(cases), wide=True)
    for name in cases:
        assert got[name][45:].isna().all() and got[name][39:45].notna().all(), name


def test_the_spread_of_up_and_down_days_needs_five_of_them_among_twenty_known_days(panel):
    from quantagent.factors.cicc_ashare80 import compute_cicc_ashare80_factors

    one = panel.head(90).copy()  # one stock
    one.loc[30:54, "close"] = one.loc[29, "close"] * 0.99 ** np.arange(1, 26) * np.tile([1.0, 1.001], 13)[:25]  # no up day
    one.loc[70, "close"] = np.nan  # its return and the next one are unknown
    ret = one["close"] / one["close"].shift(1) - 1.0
    names = ["cicc_vol_upside_std_20d", "cicc_vol_downside_std_20d"]
    got = compute_cicc_ashare80_factors(one, names=names, wide=True)
    for name, side in zip(names, (1, -1)):
        expected = []
        for i in range(90):
            window = ret.to_numpy()[max(i - 19, 0):i + 1]
            days = window[window * side > 0]
            expected.append(np.std(days, ddof=1) if len(window) == 20 and not np.isnan(window).any() and len(days) >= 5 else np.nan)
        np.testing.assert_allclose(got[name], expected, rtol=1e-9, err_msg=name)
        assert got[name][70:90].isna().all() and got[name][20:30].notna().any(), name
    assert got[names[0]][49:55].isna().all() and got[names[1]][49:55].notna().all()


def test_minute_bars_of_adjusted_prices_are_refused(panel):
    from quantagent.factors.cicc_high_freq import compute_cicc_high_freq_factors

    days = panel.head(30).drop(columns=["adjusted_vwap", "adjusted_volume"])
    bars = pd.concat([days.assign(datetime=days["trade_date"] + pd.Timedelta(minutes=m)) for m in range(4)], ignore_index=True)
    first = bars["datetime"] == bars["datetime"].min()  # one bar of one day
    compute_cicc_high_freq_factors(bars)
    compute_cicc_high_freq_factors(bars.assign(adjustment_method="none", adjust_factor=np.where(first, 1.0, 3.0)))
    for says in ({"adjustment_method": "hfq"}, {"adjustment_method": np.where(first, "none", "hfq")},
                 {"adjust_factor": np.where(first, 1.0, 3.0)}, {"adjust_factor": np.where(first, 1.0, np.nan)},
                 {"hfq_factor": np.where(first, np.nan, 1.0)}, {"adjustment_method": np.where(first, "none", None)}):
        with pytest.raises(ValueError, match="minute bars of adjusted prices"):
            compute_cicc_high_freq_factors(bars.assign(**says))


def test_a_library_without_a_list_reads_neither():
    from quantagent.factors.registry import default_registry

    libraries = {meta.category: set() for meta in default_registry.metas().values()}
    for meta in default_registry.metas().values():
        libraries[meta.category].update(meta.required_columns)
    assert {name: columns for name, columns in libraries.items() if name not in READS_VOLUME} == {"technical_indicators": {"close"}}


def test_alpha042_is_its_formula_on_one_scale(panel):
    got = build.compute_alpha101(panel, names=["alpha042"], wide=True)["alpha042"]
    by_day = panel.assign(a=panel["adjusted_vwap"] - panel["close"], b=panel["adjusted_vwap"] + panel["close"])
    rank = by_day.groupby("trade_date")[["a", "b"]].rank(pct=True)
    pd.testing.assert_series_equal(got, rank["a"] / rank["b"], check_names=False)


def test_the_libraries_are_the_same_in_groups_and_in_one_piece(panel, tmp_path, monkeypatch):
    panel.to_parquet(tmp_path / "scoring_panel.parquet", index=False)
    monkeypatch.setattr(build, "ROW_GROUP", 1000)
    monkeypatch.setattr("sys.argv", ["x", "--panel", str(tmp_path / "scoring_panel.parquet")])
    assert build.main() == 0
    for family, (compute, names) in build.FAMILIES.items():
        written = pd.read_parquet(tmp_path / f"factors_{family}.parquet")
        pd.testing.assert_frame_equal(written, compute(panel, wide=True))
        assert list(written.columns) == ["trade_date", "symbol", *names]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "factors_alpha101.parquet", "factors_gtja191.parquet", "price_factor_build_report.json", "scoring_panel.parquet"]


@pytest.mark.parametrize("family", ["alpha101", "gtja191"])
def test_a_missing_turnover_is_never_replaced_by_the_close(panel, family):
    from quantagent.factors import alpha101, gtja191

    base = {"alpha101": alpha101._base, "gtja191": gtja191._base}[family]
    holes = panel.assign(amount=panel["amount"].where(panel.index % 7 != 0), adjusted_vwap=panel["adjusted_vwap"].where(panel.index % 7 != 0))
    for frame in (holes, holes.drop(columns=["adjusted_vwap", "adjusted_volume"])):
        assert (base(frame)["vwap"].isna() == (panel.index % 7 == 0)).all()


@pytest.mark.parametrize("column", ["adjusted_vwap", "adjusted_volume"])
def test_a_table_on_the_traded_scale_is_refused(panel, column, tmp_path, monkeypatch, capsys):
    panel.drop(columns=column).to_parquet(tmp_path / "dataset.parquet", index=False)
    monkeypatch.setattr("sys.argv", ["x", "--panel", str(tmp_path / "dataset.parquet")])
    assert build.main() == 2
    assert column in capsys.readouterr().err


def _run(monkeypatch, *arguments):
    monkeypatch.setattr("sys.argv", ["x", *map(str, arguments)])
    return build.main()


@pytest.fixture
def quick(panel, tmp_path, monkeypatch):
    """A folder with a scoring table, and families that take no time."""
    def compute(frame, names, wide):
        return frame[["trade_date", "symbol"]].assign(**dict.fromkeys(names, 1.0))

    monkeypatch.setattr(build, "FAMILIES", {f: (compute, names) for f, (_, names) in build.FAMILIES.items()})
    panel.to_parquet(tmp_path / "scoring_panel.parquet", index=False)
    return tmp_path


@pytest.mark.parametrize("there", ["factors_alpha101.parquet", "factors_gtja191.parquet", "price_factor_build_report.json"])
def test_no_file_is_ever_replaced(quick, there, monkeypatch, capsys):
    (quick / there).write_text("certified")
    assert _run(monkeypatch, "--panel", quick / "scoring_panel.parquet") == 2
    assert there in capsys.readouterr().err and (quick / there).read_text() == "certified"
    assert sorted(p.name for p in quick.iterdir()) == sorted([there, "scoring_panel.parquet"])


def test_a_build_that_breaks_off_leaves_no_file_behind(quick, panel, monkeypatch):
    whole, calls = build.FAMILIES["alpha101"][0], []

    def breaks_off(frame, names, wide):
        calls.append(names)
        if len(calls) == 3:
            raise MemoryError
        return whole(frame, names, wide)

    monkeypatch.setitem(build.FAMILIES, "alpha101", (breaks_off, build.FAMILIES["alpha101"][1]))
    with pytest.raises(MemoryError):
        _run(monkeypatch, "--panel", quick / "scoring_panel.parquet")
    monkeypatch.setattr(build.pa, "table", lambda *a, **k: 1 / 0)  # while the parts are joined
    calls[:] = [0] * 3
    with pytest.raises(ZeroDivisionError):
        build.write_family(panel, "alpha101", quick / "factors_alpha101.parquet")
    assert [p.name for p in quick.iterdir()] == ["scoring_panel.parquet"]


def test_a_probe_never_writes_a_production_file(quick, monkeypatch):
    assert _run(monkeypatch, "--panel", quick / "scoring_panel.parquet", "--symbol-limit", 3) == 0
    assert sorted(p.name for p in quick.iterdir()) == [
        "factors_alpha101_probe.parquet", "factors_gtja191_probe.parquet", "price_factor_build_report_probe.json", "scoring_panel.parquet"]


def test_rows_in_another_order_stop_the_build(quick, panel, monkeypatch):
    compute, names = build.FAMILIES["gtja191"]
    monkeypatch.setitem(build.FAMILIES, "gtja191", (lambda *a, **k: compute(*a, **k).iloc[::-1].reset_index(drop=True), names))
    with pytest.raises(RuntimeError, match="diverged"):
        build.write_family(panel, "gtja191", quick / "factors_gtja191.parquet")


@pytest.mark.parametrize("family", ["alpha101", "gtja191", *CICC])
def test_an_adjusted_frame_without_the_adjusted_columns_is_refused(panel, family):
    from quantagent.factors import alpha101, cicc_ashare80, cicc_high_freq, gtja191

    base, frame = {"alpha101": alpha101._base, "gtja191": gtja191._base, "cicc_ashare80": cicc_ashare80.compute_cicc_ashare80_factors,
                   "cicc_high_freq": cicc_high_freq.compute_cicc_high_freq_factors}[family], panel.head(320)
    for column in ("adjusted_vwap", "adjusted_volume"):
        less = frame.drop(columns=column)
        base(less)  # it does not say that its prices are adjusted
        for says_so in ({"adjustment_method": "hfq"}, {"adjust_factor": 2.0}, {"hfq_factor": 2.0}):
            with pytest.raises(ValueError, match=f"{column}.* is missing"):
                base(less.assign(**says_so))
        # Traded prices beside their factor, and prices whose factor is one, are on one scale.
        base(less.assign(adjustment_method="none", adjust_factor=2.0))
        base(less.assign(adjust_factor=1.0))
    base(frame.assign(adjustment_method="hfq"))


@pytest.mark.parametrize("library", ["alpha101", "cicc_ashare80"])
def test_the_average_price_of_a_day_without_trade_is_the_close(panel, library):
    from quantagent.factors import alpha101, cicc_ashare80

    _base = {"alpha101": alpha101._base, "cicc_ashare80": cicc_ashare80._base}[library]
    # Row 5 did not trade; of row 7 the adjusted values are missing beside a traded volume, which is not "no trade".
    halted = panel.head(320).assign(adjusted_volume=lambda f: f["adjusted_volume"].where(f.index != 5, 0.0).where(f.index != 7),
                                    adjusted_vwap=lambda f: f["adjusted_vwap"].where(~f.index.isin([5, 7])))
    got = _base(halted)
    assert got.loc[5, "vwap"] == got.loc[5, "close"] and np.isnan(got.loc[7, "vwap"])
    assert got["vwap"].drop(5).equals(halted["adjusted_vwap"].drop(5))
